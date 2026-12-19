# -*- coding: utf-8 -*-
"""Sensitivity controls for the variants that "did not learn" under the main protocol (q_only and pl_serial).
Each configuration changes ONE factor relative to the previous one, on 3 seeds, and records ALL hyperparameters in the JSON.
Results go to resultados_sensibilidade/ (the main results are not touched). Resumable.
  c1: 60 fixed epochs, no early stopping (rules out premature stopping)
  c2: c1 + weight decay 0 (rules out L2 pulling the circuit toward the identity)
  c3: c2 + 4x larger learning rate for the quantum parameters (2e-2) (rules out a learning rate that is too small)
Usage: python run_sens.py --configs c1 --modelos q_only pl_serial --seeds 42 123 2024 --threads 4"""
import argparse, json, os, time, numpy as np, torch
import qcnn_lib as L, qcnn_var2 as W
CONFIGS = {
    "c1": dict(lr_q=5e-3, wd=1e-3, paciencia=10 ** 6, n_epochs=60),
    "c2": dict(lr_q=5e-3, wd=0.0, paciencia=10 ** 6, n_epochs=60),
    "c3": dict(lr_q=2e-2, wd=0.0, paciencia=10 ** 6, n_epochs=60),
}
ap = argparse.ArgumentParser()
ap.add_argument("--configs", nargs="+", default=list(CONFIGS)); ap.add_argument("--modelos", nargs="+", default=["q_only", "pl_serial"])
ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024]); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--pasta", default="resultados_sensibilidade")
a = ap.parse_args(); torch.set_num_threads(a.threads); os.makedirs(a.pasta, exist_ok=True)
d = L.carregar_dados()
for seed in a.seeds:
    for cfg in a.configs:
        for mod in a.modelos:
            jp = f"{a.pasta}/{mod}__{cfg}_seed{seed}.json"
            if os.path.exists(jp): continue
            hp = CONFIGS[cfg]
            try:
                m, info = L.treinar(mod, d, seed, seed + 1000, lr_q=hp["lr_q"], wd=hp["wd"], paciencia=hp["paciencia"], n_epochs=hp["n_epochs"],
                                    log=lambda s: print(s, flush=True), construtor=(W.construtor if mod.startswith("pl_") else None))
                res, p_tta, p_det = L.avaliar(m, d, seed + 2000)
                res.update(variante=mod, config=cfg, hiperparametros=dict(hp, lr_head=1e-3, lr_backbone=1e-4, dropout=0.3, batch=32, steplr=(22, 0.5)),
                           seed=seed, spsa_seed=seed + 1000, tta_seed=seed + 2000, **info)
                np.savez_compressed(f"{a.pasta}/{mod}__{cfg}_seed{seed}_probas.npz", tta=p_tta, det=p_det, y=d["yte"])
                json.dump(res, open(jp, "w"), indent=1)
                print(f"{mod:10s} {cfg} seed={seed} acc={res['tta']['acc']:.3f} auc={res['tta']['auc']:.3f} sens={res['tta']['sens']:.3f} | det acc={res['det']['acc']:.3f} auc_det={res['det']['auc']:.3f}", flush=True)
            except Exception as e:
                print(f"ERROR {mod} {cfg} seed={seed}: {type(e).__name__}: {e}", flush=True)
print("END", time.strftime("%H:%M:%S"), flush=True)
