# -*- coding: utf-8 -*-
"""Analysis of the 21 models (10 seeds, TTA with validation threshold and without TTA): summary and exact paired sign-flip permutation tests (valid with ties), Holm correction declared."""
import json, glob, itertools, numpy as np, pandas as pd
SEEDS = [42, 123, 2024, 7, 55, 11, 77, 314, 999, 1234]
MODELOS = ["classico", "mlp", "q_classico", "hibrido", "q_only", "pl_qcnn", "pl_qcnn_multi", "pl_vqc_z1", "pl_vqc_multi", "c_z1", "c_multi", "pl_concat", "c_concat",
           "pl_serial", "c_serial", "pl_enc_rxrz_multi", "pl_multi2", "c_multi2", "pl_sintese", "c_sintese", "c_fourier"]
R = {m: {s: json.load(open(f"resultados/{m}_seed{s}.json")) for s in SEEDS} for m in MODELOS}
def v(m, p, k): return np.array([R[m][s][p][k] for s in SEEDS])
linhas = []
for m in MODELOS:
    linhas.append(dict(modelo=m, acc=v(m, "tta", "acc").mean(), acc_dp=v(m, "tta", "acc").std(ddof=1), auc=v(m, "tta", "auc").mean(), auc_dp=v(m, "tta", "auc").std(ddof=1),
                       sens=v(m, "tta", "sens").mean(), sens_dp=v(m, "tta", "sens").std(ddof=1), f1=v(m, "tta", "f1").mean(), f1_dp=v(m, "tta", "f1").std(ddof=1),
                       acc_sem_tta=v(m, "det", "acc").mean(), auc_sem_tta=v(m, "det", "auc").mean(),
                       epoca_melhor=np.mean([R[m][s]["epoca_melhor"] for s in SEEDS])))
pd.DataFrame(linhas).to_csv("tabelas/resumo_todos.csv", index=False)
def perm_exato(d):
    d = np.asarray(d, float); nz = d[d != 0]; n = len(nz)
    if n == 0: return 1.0, 0
    sinais = np.array(list(itertools.product([-1, 1], repeat=n))); obs = abs(nz.sum()); dist = np.abs((sinais * np.abs(nz)).sum(1))
    return float((dist >= obs - 1e-12).mean()), n
PARES = [("hibrido", "classico"), ("hibrido", "q_classico"), ("hibrido", "mlp"), ("pl_qcnn", "hibrido"), ("pl_qcnn", "c_z1"), ("pl_qcnn_multi", "c_multi"), ("pl_vqc_z1", "c_z1"), ("pl_vqc_multi", "c_multi"),
         ("pl_concat", "c_concat"), ("pl_serial", "c_serial"), ("pl_multi2", "c_multi2"), ("pl_sintese", "c_sintese"), ("pl_enc_rxrz_multi", "pl_vqc_multi"), ("c_fourier", "pl_vqc_multi")]
out = []
for a, b in PARES:
    for met in ("acc", "auc"):
        d = v(a, "tta", met) - v(b, "tta", met); p, nz = perm_exato(d); t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std(ddof=1) > 0 else np.nan
        from scipy import stats
        ic = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
        out.append(dict(a=a, b=b, metrica=met, dif=d.mean(), ic_inf=ic[0], ic_sup=ic[1], p_perm=p, n_nao_nulas=nz))
T = pd.DataFrame(out); m_ = len(T); ordem = np.argsort(T.p_perm.values); holm = np.empty(m_); run = 0
for rank, i in enumerate(ordem): run = max(run, (m_ - rank) * T.p_perm.values[i]); holm[i] = min(1.0, run)
T["p_holm"] = holm; T.to_csv("tabelas/pareados_todos.csv", index=False)
pd.set_option("display.width", 200); print(pd.DataFrame(linhas).round(3).to_string(index=False)); print(); print(T.round(4).to_string(index=False)); print("\nHolm family:", m_, "tests (14 pairs x 2 metrics)")
