# Shows the battery progress: table per model and seed (TTA and deterministic metrics) + influence of the quantum branch.
import json, glob, os, subprocess
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # works from any folder
MOD = ["classico", "mlp", "q_classico", "hibrido", "q_only"]
SEEDS = [42, 123, 2024, 7, 55, 11, 77, 314, 999, 1234]
print(f"{'model':11s}" + "".join(f"{s:>9d}" for s in SEEDS) + "   (TTA acc; '.' = pending)")
for m in MOD:
    row = ""
    for s in SEEDS:
        p = f"resultados/{m}_seed{s}.json"
        row += f"{json.load(open(p))['tta']['acc']:9.3f}" if os.path.exists(p) else f"{'.':>9s}"
    print(f"{m:11s}{row}")
print("\nDetail per completed run:")
for p in sorted(glob.glob("resultados/*_seed*.json")):
    r = json.load(open(p)); t, d = r["tta"], r["det"]
    print(f"{r['variante']:10s} seed={r['seed']:5d} | TTA acc={t['acc']:.3f} auc={t['auc']:.3f} sens={t['sens']:.3f} f1={t['f1']:.3f}"
          f" | no-TTA acc={d['acc']:.3f} auc={d['auc']:.3f} | {r['tempo_s']:.0f}s, best epoch {r['epoca_melhor']}/{r['epocas_rodadas']-1}")
    if "controles" in r:
        i = r["controles"]["influencia"]
        print(f"{'':10s} branch: <Z> in [{i['raw_min']:.3f},{i['raw_max']:.3f}] dp={i['raw_std']:.4f} | alpha={i['alpha']:.3f} "
              f"| class changes if <Z> is constant: {i['mudanca_classe_const']:.1%}, shuffled: {i['mudanca_classe_embaralhado']:.1%}")
print("\nActive processes:", subprocess.run("pgrep -f run_all.py | wc -l", shell=True, capture_output=True, text=True).stdout.strip())
