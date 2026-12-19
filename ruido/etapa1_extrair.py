# -*- coding: utf-8 -*-
"""Step 1 (main venv): for each checkpoint, stores the circuit input angles (x), weights (w), ideal <Z>,
backbone features (feat) and ideal logits, on the 156-image test set WITHOUT augmentation (deterministic).
Usage: python ruido/etapa1_extrair.py hibrido 42 [n_imagens]"""
import sys, numpy as np, torch
sys.path.insert(0, ".")
import qcnn_lib as L, qcnn_var as V

variante, seed = sys.argv[1], int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else None
torch.set_num_threads(2)
d = L.carregar_dados()
m = (V.construtor(variante, seed + 1000) if variante.startswith("pl_") else L.Modelo(variante, seed + 1000))
m.load_state_dict(torch.load(f"resultados/{variante}_seed{seed}.pt", map_location="cpu")); m.eval()
X = d["Xte"][:N] if N else d["Xte"]; y = d["yte"][:N] if N else d["yte"]
with torch.no_grad():
    feat = torch.cat([m.backbone(L.preprocess(X[i:i + 32])) for i in range(0, len(X), 32)])
    x_in = torch.tanh(m.reduce(feat)) * np.pi
    z = m._raw(feat)
    logits = m(L.preprocess(X[:min(len(X), 32)]))[:0]  # unused; avoids a dimension error
    pesos = (m.qlayer.weight if hasattr(m.qlayer, "weight") else m.qlayer.w).detach().double().numpy().ravel()
np.savez(f"ruido/ext_{variante}_seed{seed}.npz", x=x_in.double().numpy(), w=pesos, z_ideal=z.double().numpy().ravel(),
         feat=feat.numpy(), y=y, alpha=float(torch.sigmoid(m.gamma)))
print(variante, seed, "x", tuple(x_in.shape), "w", pesos.shape, "<Z> range", float(z.min()), float(z.max()))
