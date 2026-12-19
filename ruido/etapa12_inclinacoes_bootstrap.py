# -*- coding: utf-8 -*-
"""Step 12 (reads local files only): slope a of the regression of measured/simulated <Z> on the ideal one, with a 95% CI by seed
bootstrap (10 seeds; resamples seeds with replacement, 4000 replicates), mean deviation and RMS. Uses sim_mesmos_pontos_v2
(distinct simulator seeds per point) and abril_mitigado_corrigido (April mitigation with the April readout errors)."""
import json, numpy as np
H = np.load("ruido/hw_resultado.npz"); S = np.load("ruido/sim_mesmos_pontos_v2.npz"); D = np.load("ruido/sim_calibracao_dia.npz")
A = np.load("ruido/abril_mitigado_corrigido.npz"); C = np.load("ruido/hw_controle_resultado.npz")
zi = H["z_ideal"]; seed = H["rotulos"][:, 0]; ref = C["ref"]; rng = np.random.RandomState(20261219)
def reg(x, y): a, b = np.polyfit(x, y, 1); return a, b
def boot(idx, x, y, s, B=4000):
    seeds = np.unique(s[idx]); out = []
    grupos = {k: idx[s[idx] == k] for k in seeds}
    for _ in range(B):
        ii = np.concatenate([grupos[k] for k in rng.choice(seeds, len(seeds))]); out.append(reg(x[ii], y[ii])[0])
    return np.percentile(out, [2.5, 97.5])
def linha(nome, y, idx):
    a, b = reg(zi[idx], y[idx]); lo, hi = boot(idx, zi, y, seed); d = y[idx] - zi[idx]
    return dict(nome=nome, a=a, lo=lo, hi=hi, b=b, desvio=d.mean(), rms=float(np.sqrt((d ** 2).mean())))
todos = np.arange(360)
c360 = [("hardware", H["z_hw"]), ("fake completo", S["ruido_completo"]), ("so leitura", S["so_leitura"]), ("so portas", S["so_portas"]), ("so amostragem", S["so_amostragem"]),
        ("dia bruta", D["dia_bruto"]), ("dia mitigada", D["dia_mitigado"]), ("abril bruta", D["abril_bruto"]), ("abril mitigada (erros de abril)", A["abril_mitigado"])]
R = {"360": [linha(n, y, todos) for n, y in c360]}
# 100 points
z_ctrl = np.full(360, np.nan); z_ctrl[ref] = C["z_controle"]
c100 = [("controle sem mitigação", z_ctrl), ("principal com mitigação", H["z_hw"]), ("dia bruta", D["dia_bruto"]), ("dia mitigada", D["dia_mitigado"]), ("abril bruta", D["abril_bruto"]), ("abril mitigada (erros de abril)", A["abril_mitigado"])]
R["100"] = [linha(n, y, ref) for n, y in c100]
# mitigation gain (main minus control) and the simulated one
def ganho(y1, y0, B=4000):
    g = reg(zi[ref], y1[ref])[0] - reg(zi[ref], y0[ref])[0]; seeds = np.unique(seed[ref]); grupos = {k: ref[seed[ref] == k] for k in seeds}; out = []
    for _ in range(B):
        ii = np.concatenate([grupos[k] for k in rng.choice(seeds, len(seeds))]); out.append(reg(zi[ii], y1[ii])[0] - reg(zi[ii], y0[ii])[0])
    return g, np.percentile(out, [2.5, 97.5])
R["ganho"] = {"hardware": ganho(H["z_hw"], z_ctrl), "dia": ganho(D["dia_mitigado"], D["dia_bruto"]), "abril": ganho(A["abril_mitigado"], A["abril_bruto"])}
for k in ("360", "100"):
    print(k)
    for r in R[k]: print(f"  {r['nome']:34} a={r['a']:.4f} [{r['lo']:.4f};{r['hi']:.4f}] b={r['b']:+.4f} deviation={r['desvio']:+.4f} rms={r['rms']:.4f}")
for k, (g, ci) in R["ganho"].items(): print("ganho", k, f"{g:.4f} [{ci[0]:.4f};{ci[1]:.4f}]")
print("April: e1(P(1|0))=%.4f e0(P(0|1))=%.4f | same-day e1=%.4f e0=%.4f" % (A["e1_abril"], A["e0_abril"], D["e1"], D["e0"]))
print("fraction zi<0:", (zi < 0).mean(), "| mean theoretical standard error:", np.sqrt((1 - zi ** 2) / 4096).mean(), "| mean Runtime SE:", H["std"].mean())
json.dump({k: ([{kk: (float(vv) if not isinstance(vv, str) else vv) for kk, vv in r.items()} for r in v] if k in ("360", "100") else {a: [float(g), [float(c) for c in ci]] for a, (g, ci) in v.items()}) for k, v in R.items()}, open("ruido/inclinacoes_bootstrap.json", "w"), indent=1, ensure_ascii=False)
