# -*- coding: utf-8 -*-
"""Paired bootstrap over TEST IMAGES for the model contrasts of the article (accounts for the sampling of the 156 test images).
For each replicate: resample the test images (stratified by class), compute the metric of each model in each seed on the same resampled images,
average over the 10 seeds and take the difference between the two models. 95% percentile interval over replicates.
Two intervals per contrast: (i) images only (seeds fixed) and (ii) COMBINED (images and seeds resampled together, the full uncertainty).
Metric: accuracy with TTA and validation threshold (as in the article) and AUC with TTA. Output: tabelas/pareados_bootstrap_imagens.csv"""
import json, numpy as np, pandas as pd
from scipy.stats import rankdata
SEEDS = [42, 123, 2024, 7, 55, 11, 77, 314, 999, 1234]
PARES = [("hibrido", "classico"), ("hibrido", "q_classico"), ("hibrido", "mlp"), ("pl_qcnn", "hibrido"), ("pl_qcnn", "c_z1"), ("pl_qcnn_multi", "c_multi"),
         ("pl_vqc_z1", "c_z1"), ("pl_vqc_multi", "c_multi"), ("pl_concat", "c_concat"), ("pl_serial", "c_serial"), ("pl_multi2", "c_multi2"),
         ("pl_sintese", "c_sintese"), ("pl_enc_rxrz_multi", "pl_vqc_multi"), ("c_fourier", "pl_vqc_multi")]
MOD = sorted({m for p in PARES for m in p})
P, LIM = {}, {}
for m in MOD:
    for s in SEEDS:
        z = np.load(f"resultados/{m}_seed{s}_probas.npz"); P[(m, s)] = z["tta"]; LIM[(m, s)] = json.load(open(f"resultados/{m}_seed{s}.json"))["tta"]["limiar"]; Y = z["y"]
i0, i1 = np.where(Y == 0)[0], np.where(Y == 1)[0]
def auc_rows(Pm, y):
    """AUC of 'malignant' (y==0) scored by 1-p, vectorised over rows of Pm (seeds x n)."""
    pos = (y == 0); npos, nneg = pos.sum(), (~pos).sum(); out = []
    for p in Pm:
        r = rankdata(1 - p); out.append((r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return np.array(out)
rng = np.random.RandomState(20261221); B_ACC, B_AUC = 5000, 1500
rows = []
for a, b in PARES:
    Pa = np.array([P[(a, s)] for s in SEEDS]); Pb = np.array([P[(b, s)] for s in SEEDS]); la = np.array([LIM[(a, s)] for s in SEEDS])[:, None]; lb = np.array([LIM[(b, s)] for s in SEEDS])[:, None]
    ca = (Pa >= la).astype(int) == Y; cb = (Pb >= lb).astype(int) == Y   # seeds x images (correct or not)
    obs_acc = ca.mean() - cb.mean(); d_acc = []; d_auc = []; c_acc = []; c_auc = []
    obs_auc = auc_rows(Pa, Y).mean() - auc_rows(Pb, Y).mean()
    for k in range(B_ACC):
        idx = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        sd = rng.choice(len(SEEDS), len(SEEDS))
        d_acc.append(ca[:, idx].mean() - cb[:, idx].mean()); c_acc.append(ca[sd][:, idx].mean() - cb[sd][:, idx].mean())
        if k < B_AUC: d_auc.append(auc_rows(Pa[:, idx], Y[idx]).mean() - auc_rows(Pb[:, idx], Y[idx]).mean()); c_auc.append(auc_rows(Pa[sd][:, idx], Y[idx]).mean() - auc_rows(Pb[sd][:, idx], Y[idx]).mean())
    lo, hi = np.percentile(d_acc, [2.5, 97.5]); lo2, hi2 = np.percentile(d_auc, [2.5, 97.5]); clo, chi = np.percentile(c_acc, [2.5, 97.5]); clo2, chi2 = np.percentile(c_auc, [2.5, 97.5])
    rows.append(dict(a=a, b=b, dif_acc=obs_acc, acc_inf=lo, acc_sup=hi, dif_auc=obs_auc, auc_inf=lo2, auc_sup=hi2, acc_comb_inf=clo, acc_comb_sup=chi, auc_comb_inf=clo2, auc_comb_sup=chi2))
    print(a, b, f"acc {obs_acc:+.4f} img[{lo:+.4f};{hi:+.4f}] comb[{clo:+.4f};{chi:+.4f}] | auc {obs_auc:+.4f} img[{lo2:+.4f};{hi2:+.4f}] comb[{clo2:+.4f};{chi2:+.4f}]", flush=True)
pd.DataFrame(rows).to_csv("tabelas/pareados_bootstrap_imagens.csv", index=False)
