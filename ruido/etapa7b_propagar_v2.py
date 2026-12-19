# -*- coding: utf-8 -*-
"""Step 7 (main venv): propagates the <Z> of each scenario (ideal, sampling only, full noise, readout only, gates only, real hardware)
through the rest of the ViT+QCNN (SPSA) model and measures the effect on the predictions of the 36 images per seed. No TTA, threshold 0.5, frozen test features."""
import json, numpy as np, torch
from sklearn.metrics import roc_auc_score
S = np.load("ruido/sim_mesmos_pontos_v2.npz"); H = np.load("ruido/hw_resultado.npz"); plano = json.load(open("ruido/hw_plano_enviado.json"))
rot = S["rotulos"]; seeds = plano["seeds"]; idx = np.array(plano["indices_imagens"])
cen = {"ideal": S["ideal"], "só amostragem": S["so_amostragem"], "ruído completo": S["ruido_completo"], "só leitura": S["so_leitura"], "só portas": S["so_portas"], "hardware real": H["z_hw"]}
def proba(sd, feat, z):
    f = torch.tensor(feat); zz = torch.tensor(z, dtype=torch.float32).unsqueeze(1)
    hc = torch.relu(f @ sd["classical_branch.0.weight"].T + sd["classical_branch.0.bias"])
    hq = zz @ sd["quantum_proj.weight"].T + sd["quantum_proj.bias"]
    a = torch.sigmoid(sd["gamma"]); lg = (a * hc + (1 - a) * hq) @ sd["head.weight"].T + sd["head.bias"]
    return torch.softmax(lg, 1)[:, 1].numpy()      # P(normal or benign)
res = {k: [] for k in cen}; valid = []
for s in seeds:
    e = np.load(f"ruido/ext_hibrido_seed{s}.npz"); sd = torch.load(f"resultados/hibrido_seed{s}.pt", map_location="cpu")
    m = rot[:, 0] == s; y = e["y"][idx]; feat = e["feat"][idx]
    base = proba(sd, feat, cen["ideal"][m])
    ref = np.load(f"resultados/hibrido_seed{s}_probas.npz")["det"][idx]; valid.append(float(np.abs(base - ref).max()))
    for k, z in cen.items():
        p = proba(sd, feat, z[m]); pred = (p < 0.5).astype(int); pred0 = (base < 0.5).astype(int); ym = (y == 0).astype(int)
        res[k].append(dict(seed=s, muda=float(np.mean(pred != pred0)), dp=float(np.mean(np.abs(p - base))), acc=float(np.mean(pred == ym)),
                           sens=float(np.mean(pred[ym == 1] == 1)), auc=float(roc_auc_score(ym, 1 - p)), n_muda=int(np.sum(pred != pred0))))
print("pipeline validation (max error against the saved proba, without TTA):", f"{max(valid):.1e}")
print(f"{'scenario':16}{'classes that change':>20}{'mean |Δ prob|':>16}{'accuracy':>10}{'sens.':>9}{'AUC':>8}")
for k, v in res.items():
    f = lambda c: np.mean([x[c] for x in v])
    print(f"{k:16}{100*f('muda'):>17.2f} %{f('dp'):>16.4f}{f('acc'):>10.3f}{f('sens'):>9.3f}{f('auc'):>8.3f}   (total changes: {sum(x['n_muda'] for x in v)} of {36*len(seeds)})")
json.dump(res, open("ruido/propagacao_resultados_v2.json", "w"), indent=1)
