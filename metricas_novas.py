# -*- coding: utf-8 -*-
"""Additional metrics computed from the per-sample probabilities already saved (no new training).
 - balanced accuracy, MCC, average precision (AP), Brier score and ECE (calibration), net benefit (decision curve)
 - predictive multiplicity across seeds (churn): fraction of test images on which the seeds disagree
 - branch influence index (from the controls already saved)
Positive class = malignant (label 0). Saved proba = P(normal); P(malignant) = 1 - proba."""
import json, glob, collections, itertools, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

D = collections.defaultdict(dict)
for f in sorted(glob.glob("resultados/*_seed*.json")):
    r = json.load(open(f)); s = r["seed"]; v = r["variante"]
    z = np.load(f.replace(".json", "_probas.npz"))
    D[v][s] = dict(r=r, tta=z["tta"], det=z["det"], y=z["y"])

def ece(pm, ym, bins=10):
    b = np.minimum((pm * bins).astype(int), bins - 1); e = 0.0
    for k in range(bins):
        m = b == k
        if m.any(): e += m.mean() * abs(pm[m].mean() - ym[m].mean())
    return e

def nb(pm, ym, pt):  # net benefit of treating as malignant whoever has P(malignant) >= pt
    pred = pm >= pt; n = len(ym)
    return (np.sum(pred & (ym == 1)) - np.sum(pred & (ym == 0)) * pt / (1 - pt)) / n

LIMIARES = np.arange(0.05, 0.61, 0.05)
linhas, dc, churn = [], [], []
for v, por_seed in D.items():
    for s, d in por_seed.items():
        y = d["y"]; ym = (y == 0).astype(int); lim = d["r"]["tta"]["limiar"]
        pm_t = 1 - d["tta"]; pm_d = 1 - d["det"]; pred = (d["tta"] < lim).astype(int)
        tp = np.sum((pred == 1) & (ym == 1)); fn = np.sum((pred == 0) & (ym == 1)); fp = np.sum((pred == 1) & (ym == 0)); tn = np.sum((pred == 0) & (ym == 0))
        sens, spec = tp / (tp + fn), tn / (tn + fp)
        inf = (d["r"].get("controles") or {}).get("influencia", {})
        linhas.append(dict(modelo=v, seed=s, acc_bal=(sens + spec) / 2, mcc=matthews_corrcoef(ym, pred), ap=average_precision_score(ym, pm_t),
                           brier=np.mean((pm_d - ym) ** 2), ece=ece(pm_d, ym), mud_const=inf.get("mudanca_classe_const", np.nan),
                           mud_emb=inf.get("mudanca_classe_embaralhado", np.nan), acc_majoritaria=1 - ym.mean()))
        for pt in LIMIARES: dc.append(dict(modelo=v, seed=s, pt=pt, nb=nb(pm_d, ym, pt)))
    if len(por_seed) >= 5:
        P = np.array([(por_seed[s]["tta"] < por_seed[s]["r"]["tta"]["limiar"]).astype(int) for s in por_seed])
        churn.append(dict(modelo=v, n_seeds=len(P), discordam=float(np.mean(P.min(0) != P.max(0))),
                          par_a_par=float(np.mean([np.mean(a != b) for a, b in itertools.combinations(P, 2)]))))
A = pd.DataFrame(linhas); A.to_csv("tabelas/metricas_extra_por_seed.csv", index=False)
R = A.groupby("modelo").agg(n=("seed", "count"), acc_bal=("acc_bal", "mean"), acc_bal_dp=("acc_bal", "std"), mcc=("mcc", "mean"), mcc_dp=("mcc", "std"),
        ap=("ap", "mean"), ap_dp=("ap", "std"), brier=("brier", "mean"), ece=("ece", "mean"), mud_const=("mud_const", "mean"), mud_emb=("mud_emb", "mean")).reset_index()
R = R.merge(pd.DataFrame(churn), on="modelo", how="left"); R.to_csv("tabelas/metricas_extra_resumo.csv", index=False)
pd.DataFrame(dc).to_csv("tabelas/curva_decisao_por_seed.csv", index=False)
pd.set_option("display.width", 220); print(R.round(3).to_string(index=False))
print("\nmajority-class accuracy (always normal):", round(float(A.acc_majoritaria.iloc[0]), 3))
