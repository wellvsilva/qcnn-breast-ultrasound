# -*- coding: utf-8 -*-
"""Step 2 (venv_hw: qiskit 2.x + Aer + FakeKingston): <Z_0> of the QCNN circuit on several executors, frozen weights.
Executors: ideal (exact), finite shots without noise (128, 1024, 4096), full FakeKingston, readout only, gates+relaxation only.
Same transpiled circuit (fixed transpiler seed, layout of the 6 qubits of the real job) and same simulator seed in all.
No twirling, dynamical decoupling or readout mitigation (the real job used them; stated in the text).
Usage: python ruido/etapa2_simular.py hibrido 42"""
import sys, json, numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector, SparsePauliOp
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeKingston

variante, seed = sys.argv[1], int(sys.argv[2]); SEED_TRANSP, SEED_SIM = 1234, 4321
LAYOUT = [107, 108, 109, 110, 118, 129]; SHOTS = 4096
e = np.load(f"ruido/ext_{variante}_seed{seed}.npz"); X, W = e["x"], e["w"]; N = len(X)

def circuito(n=6):
    inp = [Parameter(f"x{k}") for k in range(n)]; w = []; qc = QuantumCircuit(n)
    for k in range(n): qc.ry(inp[k], k)
    ativos, est = list(range(n)), 0
    while len(ativos) > 1:
        half, prox = len(ativos) // 2, []
        for i in range(half):
            a, b = ativos[i], ativos[half + i]
            p = [Parameter(f"wc{est}_{i}_{k}") for k in range(4)]; q = Parameter(f"wp{est}_{i}"); w += p + [q]
            qc.ry(p[0], a); qc.ry(p[1], b); qc.cx(a, b); qc.ry(p[2], a); qc.ry(p[3], b); qc.cx(b, a); qc.cry(q, b, a)
            prox.append(a)
        if len(ativos) % 2: prox.append(ativos[-1])
        ativos, est = prox, est + 1
    return qc, inp, w, ativos[0]

qc, inp, w, leitura = circuito()
assert len(w) == len(W) == 25 and leitura == 0
def ligar(x): return qc.assign_parameters({**dict(zip(inp, x)), **dict(zip(w, W))})

# exact ideal (also checked against the model <Z>)
z_ideal = np.array([Statevector(ligar(x)).expectation_value(SparsePauliOp("IIIIIZ")).real for x in X])
print("agrees with step 1: max error =", float(np.abs(z_ideal - e["z_ideal"]).max()))

backend = FakeKingston()
qm = QuantumCircuit(6, 1); qm.compose(qc, inplace=True); qm.measure(leitura, 0)
qt = transpile(qm, backend=backend, initial_layout=LAYOUT, optimization_level=1, seed_transpiler=SEED_TRANSP)
ops = qt.count_ops(); print("transpiled: depth", qt.depth(), "CZ", ops.get("cz", 0), "RZ", ops.get("rz", 0), "SX", ops.get("sx", 0))
val_w = {p.name: v for p, v in zip(w, W)}

def zmedio(sim, circ, shots):
    z = []
    for x in X:
        vals = {**{f"x{k}": x[k] for k in range(6)}, **val_w}
        cb = circ.assign_parameters({p: vals[p.name] for p in circ.parameters})
        c = sim.run(cb, shots=shots).result().get_counts()
        n0, n1 = c.get("0", 0), c.get("1", 0); z.append((n0 - n1) / (n0 + n1))
    return np.array(z)

res = {"ideal": z_ideal}
sim_sr = AerSimulator(seed_simulator=SEED_SIM)
for s in (128, 1024, 4096):
    res[f"shots{s}"] = zmedio(sim_sr, qm, s)
for nome, kw in {"fake_completo": dict(), "so_leitura": dict(gate_error=False, thermal_relaxation=False),
                 "so_portas": dict(readout_error=False)}.items():
    nm = NoiseModel.from_backend(backend, **kw)
    res[nome] = zmedio(AerSimulator(noise_model=nm, method="density_matrix", seed_simulator=SEED_SIM), qt, SHOTS)
for k, v in res.items():
    d = v - z_ideal; print(f"{k:14} mean deviation {d.mean():+.4f}  RMS {np.sqrt((d**2).mean()):.4f}")
np.savez(f"ruido/sim_{variante}_seed{seed}.npz", **res, profundidade=qt.depth(), cz=ops.get("cz", 0))
