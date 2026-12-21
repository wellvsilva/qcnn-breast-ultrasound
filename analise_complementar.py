# -*- coding: utf-8 -*-
"""Complementary statistics quoted in the article (Sections 3.6 and 4.4, 4.5): Friedman test over the 18 models with a classical module,
TOST equivalence (margin +-0.03) for the 13 contrasts that do not remove the classical module (with and without Holm), minimum detectable
difference (paired t, 80% power, 10 seeds), Clopper-Pearson interval for 1/360, and accuracy with TTA at a 0.5 threshold.
Output: printed table and tabelas/complementar_tost_friedman.csv. Only reads resultados/*.json and *_probas.npz."""
import json, numpy as np, pandas as pd
from scipy import stats
S = [42, 123, 2024, 7, 55, 11, 77, 314, 999, 1234]
M18 = ['classico', 'mlp', 'q_classico', 'hibrido', 'pl_qcnn', 'pl_qcnn_multi', 'pl_vqc_z1', 'pl_vqc_multi', 'c_z1', 'c_multi', 'pl_enc_rxrz_multi', 'pl_multi2',
       'c_multi2', 'c_fourier', 'pl_concat', 'c_concat', 'pl_sintese', 'c_sintese']
P = [("hibrido", "classico"), ("hibrido", "q_classico"), ("hibrido", "mlp"), ("pl_qcnn", "hibrido"), ("pl_qcnn", "c_z1"), ("pl_qcnn_multi", "c_multi"), ("pl_vqc_z1", "c_z1"),
     ("pl_vqc_multi", "c_multi"), ("pl_concat", "c_concat"), ("pl_multi2", "c_multi2"), ("pl_sintese", "c_sintese"), ("pl_enc_rxrz_multi", "pl_vqc_multi"), ("c_fourier", "pl_vqc_multi")]
V = lambda m, k: np.array([json.load(open(f"resultados/{m}_seed{s}.json"))["tta"][k] for s in S])
for k in ("acc", "auc"):
    st = stats.friedmanchisquare(*np.array([V(m, k) for m in M18]))
    print(f"Friedman ({k}) over {len(M18)} models: chi2={st.statistic:.3f}, p={st.pvalue:.3f}")
rows = []; MARG = 0.03
def holm(p):
    p = np.asarray(p); o = np.argsort(p); out = np.empty(len(p)); run = 0
    for r, i in enumerate(o): run = max(run, (len(p) - r) * p[i]); out[i] = min(1, run)
    return out
for k in ("acc", "auc", "sens", "f1"):
    ps = []; sds = []
    for a, b in P:
        d = V(a, k) - V(b, k); n = len(d); se = d.std(ddof=1) / np.sqrt(n)
        p = max(1 - stats.t.cdf((d.mean() + MARG) / se, n - 1), stats.t.cdf((d.mean() - MARG) / se, n - 1)); ps.append(p); sds.append(d.std(ddof=1))
        rows.append(dict(metrica=k, a=a, b=b, dif=d.mean(), p_tost=p))
    ph = holm(ps)
    for r, h in zip(rows[-len(P):], ph): r["p_tost_holm"] = h
    print(f"TOST +-{MARG} {k}: max p = {max(ps):.3f}; equivalent at 0.05 without correction: {sum(np.array(ps) < .05)}/13; with Holm: {sum(ph < .05)}/13")
    if k == "acc":
        # minimum detectable difference: paired t, alpha 0.05 two-sided, power 0.80, n = 10 -> d_z ~ 1.0
        from scipy.optimize import brentq
        n = 10; tc = stats.t.ppf(0.975, n - 1)
        power = lambda dz: 1 - stats.nct.cdf(tc, n - 1, dz * np.sqrt(n)) + stats.nct.cdf(-tc, n - 1, dz * np.sqrt(n))
        dz = brentq(lambda x: power(x) - 0.80, 0.3, 3); print(f"d_z for 80% power = {dz:.3f}; MDE accuracy range = {dz*min(sds):.3f} to {dz*max(sds):.3f} (median {dz*np.median(sds):.3f})")
pd.DataFrame(rows).to_csv("tabelas/complementar_tost_friedman.csv", index=False)
lo, hi = stats.beta.ppf(0.025, 1, 360), stats.beta.ppf(0.975, 2, 359)
print(f"Clopper-Pearson 95% for 1/360: [{100*lo:.4f}%; {100*hi:.3f}%]")
for m in ["classico", "mlp", "q_classico", "hibrido"]:
    a = np.mean([((np.load(f"resultados/{m}_seed{s}_probas.npz")["tta"] >= 0.5).astype(int) == np.load(f"resultados/{m}_seed{s}_probas.npz")["y"]).mean() for s in S])
    print(f"accuracy with TTA and threshold 0.5, {m}: {a:.3f}")
