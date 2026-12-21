# -*- coding: utf-8 -*-
"""Exploratory analysis of the non-saturated-input variants (pl_qcnn_ns, pl_vqc_multi_ns, c_multi_ns; 5 seeds) against their saturated
counterparts on the same seeds. Output: tabelas/ns_resumo.csv and tabelas/ns_pareados.csv (t intervals; with 5 seeds the exact permutation
test cannot go below p = 0.0625, so only intervals are reported)."""
import json, numpy as np, pandas as pd
from scipy import stats
S5 = [42, 123, 2024, 7, 55]
L = lambda m, s: json.load(open(f"resultados/{m}_seed{s}.json"))
vals = lambda m, k: np.array([L(m, s)["tta"][k] for s in S5])
inf = lambda m, k: np.array([L(m, s)["controles"]["influencia"][k] for s in S5])
rows = []
for m in ["pl_qcnn_ns", "pl_qcnn", "pl_vqc_multi_ns", "pl_vqc_multi", "c_multi_ns", "c_multi"]:
    r = dict(modelo=m)
    for k in ("acc", "auc", "sens", "f1"): r[k] = vals(m, k).mean(); r[k + "_dp"] = vals(m, k).std(ddof=1)
    r["saida_dp"] = inf(m, "raw_std").mean(); r["muda_const"] = inf(m, "mudanca_classe_const").mean(); r["muda_emb"] = inf(m, "mudanca_classe_embaralhado").mean(); r["alpha"] = inf(m, "alpha").mean()
    rows.append(r)
pd.DataFrame(rows).to_csv("tabelas/ns_resumo.csv", index=False)
out = []
for a, b in [("pl_vqc_multi_ns", "c_multi_ns"), ("pl_qcnn_ns", "pl_qcnn"), ("pl_vqc_multi_ns", "pl_vqc_multi"), ("c_multi_ns", "c_multi"), ("pl_qcnn_ns", "c_multi_ns")]:
    for k in ("acc", "auc"):
        d = vals(a, k) - vals(b, k); h = stats.t.ppf(.975, 4) * d.std(ddof=1) / np.sqrt(5)
        out.append(dict(a=a, b=b, metrica=k, dif=d.mean(), ic_inf=d.mean() - h, ic_sup=d.mean() + h))
pd.DataFrame(out).to_csv("tabelas/ns_pareados.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
