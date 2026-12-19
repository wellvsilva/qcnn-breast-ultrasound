# Runs the main battery (resumable: skips what already has a JSON). Usage: run_all.py --modelos hibrido q_only --threads 4
import argparse, sys, time, torch, qcnn_lib as L
ap = argparse.ArgumentParser()
ap.add_argument("--modelos", nargs="+", default=L.MODELOS)
ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024, 7, 55, 11, 77, 314, 999, 1234])
ap.add_argument("--pasta", default="resultados"); ap.add_argument("--epocas", type=int, default=150)
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)
d = L.carregar_dados()
for seed in a.seeds:
    for v in a.modelos:
        try:
            L.rodar(v, seed, d, a.pasta, n_epochs=a.epocas, log=lambda s: print(s, flush=True))
        except Exception as e:
            print(f"ERROR {v} seed={seed}: {type(e).__name__}: {e}", flush=True)
print("END", time.strftime("%H:%M:%S"), flush=True)
