# -*- coding: utf-8 -*-
"""Step 6 (venv_hw): simulates the SAME 360 points of the real job, with the same circuit, the same physical qubits of the job (57, 65 to 69)
and 4096 shots per point, in scenarios: ideal (exact), sampling only (noiseless), full ibm_kingston noise (FakeKingston snapshot),
readout only and gates only. Without twirling, dynamical decoupling or readout mitigation (the real job used all three)."""
import json, itertools, time, numpy as np, sys
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeKingston
plano = json.load(open("ruido/hw_plano_enviado.json")); SEEDS = plano["seeds"]; idx = np.array(plano["indices_imagens"])
SHOTS, SEED_SIM = 4096, 4321; REAL = [57, 65, 66, 67, 68, 69]
exec(open("ruido/etapa4_hardware.py").read().split("# ---- fixed subset")[0].split("ENVIAR = ")[0].split("def circuito")[0])
src = open("ruido/etapa4_hardware.py").read(); exec(src[src.index("def circuito"):src.index("# ---- fixed subset")])
ext = {s: np.load(f"ruido/ext_hibrido_seed{s}.npz") for s in SEEDS}
qc, inp, w = circuito(); nomes = [p.name for p in inp] + [p.name for p in w]
pontos = []; z_ideal = []; rot = []
for s in SEEDS:
    e = ext[s]; wv = {p.name: v for p, v in zip(w, e["w"])}
    for i in idx:
        v = dict(wv); v.update({f"x{k}": float(e["x"][i, k]) for k in range(6)}); pontos.append(v); z_ideal.append(float(e["z_ideal"][i])); rot.append((s, int(i)))
z_ideal = np.array(z_ideal); n = len(pontos); print("points:", n, flush=True)
backend = FakeKingston(); qm = QuantumCircuit(6, 1); qm.compose(qc, inplace=True); qm.measure(0, 0)
# searches for a logical->physical mapping over the qubits of the real job that reproduces the transpilation (depth 87, 20 CZ)
melhor = None; t0 = time.time()
for perm in itertools.permutations(REAL):
    try:
        t = transpile(qm, backend=backend, initial_layout=list(perm), optimization_level=1, seed_transpiler=1234)
    except Exception: continue
    ops = t.count_ops(); d = t.depth(); cz = ops.get("cz", 0)
    cand = (abs(cz - 20) * 1000 + abs(d - 87), perm, d, cz)
    if melhor is None or cand < melhor: melhor = cand
    if cand[0] == 0 or time.time() - t0 > 90: break
_, perm, d, cz = melhor; print("physical layout:", perm, "depth", d, "CZ", cz, flush=True)
qt = transpile(qm, backend=backend, initial_layout=list(perm), optimization_level=1, seed_transpiler=1234)
def zmedio(sim, circ):
    z = []
    for v in pontos:
        cb = circ.assign_parameters({p: v[p.name] for p in circ.parameters})
        c = sim.run(cb, shots=SHOTS).result().get_counts(); n0, n1 = c.get("0", 0), c.get("1", 0); z.append((n0 - n1) / (n0 + n1))
    return np.array(z)
res = {"ideal": z_ideal, "rotulos": np.array(rot)}
res["so_amostragem"] = zmedio(AerSimulator(seed_simulator=SEED_SIM), qm); print("so_amostragem ok", flush=True)
for nome, kw in {"ruido_completo": dict(), "so_leitura": dict(gate_error=False, thermal_relaxation=False), "so_portas": dict(readout_error=False)}.items():
    nm = NoiseModel.from_backend(backend, **kw)
    res[nome] = zmedio(AerSimulator(noise_model=nm, method="density_matrix", seed_simulator=SEED_SIM), qt); print(nome, "ok", flush=True)
np.savez("ruido/sim_mesmos_pontos.npz", **res, layout=np.array(perm), profundidade=qt.depth(), cz=qt.count_ops().get("cz", 0))
for k in ("so_amostragem", "ruido_completo", "so_leitura", "so_portas"):
    d = res[k] - z_ideal; print(f"{k:15} mean deviation {d.mean():+.4f}  RMS {np.sqrt((d**2).mean()):.4f}")
