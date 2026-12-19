# Battery of the PennyLane variations and classical surrogates (same frozen protocol). Resumable.
import argparse, time, torch, qcnn_lib as L, qcnn_var as V, qcnn_var2 as W
ap = argparse.ArgumentParser()
ap.add_argument("--modelos", nargs="+", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024, 7, 55, 11, 77, 314, 999, 1234])
ap.add_argument("--pasta", default="resultados"); ap.add_argument("--epocas", type=int, default=150)
ap.add_argument("--threads", type=int, default=3)
a = ap.parse_args(); torch.set_num_threads(a.threads)
d = L.carregar_dados()
for seed in a.seeds:
    for v in a.modelos:
        try:
            L.rodar(v, seed, d, a.pasta, n_epochs=a.epocas, log=lambda s: print(s, flush=True), construtor=(W.construtor if v in W.NOVAS else V.construtor))
        except Exception as e:
            print(f"ERROR {v} seed={seed}: {type(e).__name__}: {e}", flush=True)
print("END", time.strftime("%H:%M:%S"), flush=True)
