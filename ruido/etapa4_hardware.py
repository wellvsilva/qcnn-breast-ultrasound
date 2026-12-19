# -*- coding: utf-8 -*-
"""
Step 4 (venv_hw): single job on IBM hardware, ONE PUB, only the points that actually run on the quantum device.
10 seeds (hibrido checkpoints) x 36 test images (FIXED stratified subset, the same for all seeds).
The classical part (ViT, angles, weights, ideal <Z>) is already in ruido/ext_hibrido_seed*.npz.
Options identical to the previous job: XY4 dynamical decoupling, gate twirling, precision 0.015625 (4096 shots).
Default = LOCAL TEST (nothing is sent): checks shapes, parameter order and observable with the exact simulator.
Only submits with --enviar (requires IBM Quantum credentials and explicit authorization). Usage:
    python ruido/etapa4_hardware.py            # local test
    python ruido/etapa4_hardware.py --enviar   # submits ONE job (consumes quota)
"""
import sys, json, numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

SEEDS = [42, 123, 2024, 7, 55, 11, 77, 314, 999, 1234]
N_MALIGNO, N_NORMAL, SEED_SUBCONJUNTO, SEED_TRANSP = 10, 26, 20261219, 1234
PRECISAO = 0.015625                     # = 4096 shots per circuit, same as the previous job
S_POR_PONTO_REAL, S_POR_PONTO_TETO = 189 / 156, 241.3136 / 156   # billed time and Runtime estimate of the previous job
COTA_S, TETO_EXEC_S = 600, 585
ENVIAR = "--enviar" in sys.argv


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
    return qc, inp, w


# ---- fixed subset, stratified, chosen before any hardware result
ext = {s: np.load(f"ruido/ext_hibrido_seed{s}.npz") for s in SEEDS}
y = ext[SEEDS[0]]["y"]; rs = np.random.RandomState(SEED_SUBCONJUNTO)
idx = np.sort(np.concatenate([rs.choice(np.where(y == 0)[0], N_MALIGNO, replace=False),
                              rs.choice(np.where(y == 1)[0], N_NORMAL, replace=False)]))
qc, inp, w = circuito(); nomes = [p.name for p in inp] + [p.name for p in w]
pontos, rotulos, z_ideal = [], [], []
for s in SEEDS:
    e = ext[s]; val = {**{f"x{k}": None for k in range(6)}, **{p.name: v for p, v in zip(w, e["w"])}}
    for i in idx:
        v = dict(val); v.update({f"x{k}": float(e["x"][i, k]) for k in range(6)})
        pontos.append([v[n] for n in nomes]); rotulos.append((s, int(i))); z_ideal.append(float(e["z_ideal"][i]))
pontos = np.array(pontos); z_ideal = np.array(z_ideal)
n = len(pontos)
print(f"PUB: {n} points x {pontos.shape[1]} parameters | {len(SEEDS)} seeds x {len(idx)} images ({N_MALIGNO} malignant, {N_NORMAL} normal)")
print(f"expected cost ≈ {n*S_POR_PONTO_REAL:.0f} s | Runtime estimate ceiling ≈ {n*S_POR_PONTO_TETO:.0f} s | quota {COTA_S} s")
assert n * S_POR_PONTO_TETO < COTA_S, "estimate above the quota"

if ENVIAR:
    from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2
    svc = QiskitRuntimeService(); rest = svc.usage()["usage_remaining_seconds"]
    print("remaining quota:", rest, "s"); assert rest >= n * S_POR_PONTO_TETO, "insufficient remaining quota"
    backend = svc.backend("ibm_kingston")
else:
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    backend = FakeKingston()

pm = generate_preset_pass_manager(backend=backend, optimization_level=1, seed_transpiler=SEED_TRANSP)
isa = pm.run(qc)
ops = isa.count_ops()
print(f"transpiled ({backend.name}): depth {isa.depth()}, CZ {ops.get('cz',0)}, RZ {ops.get('rz',0)}, SX {ops.get('sx',0)}")
obs = SparsePauliOp("IIIIIZ").apply_layout(isa.layout)
ordem = [p.name for p in isa.parameters]
pontos_isa = pontos[:, [nomes.index(nm) for nm in ordem]]

plano = dict(backend=backend.name, n_pontos=n, seeds=SEEDS, indices_imagens=idx.tolist(), precisao=PRECISAO,
             profundidade=isa.depth(), cz=ops.get("cz", 0), custo_esperado_s=n * S_POR_PONTO_REAL,
             teto_estimativa_s=n * S_POR_PONTO_TETO, seed_transpilador=SEED_TRANSP, ordem_parametros=ordem)

if not ENVIAR:
    # local test: the same PUB, 6 points, exact simulator; must reproduce the ideal <Z> of the model
    amostra = list(range(0, n, n // 6))[:6]
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator   # Aer discards the idle qubits of the 156-qubit circuit
    r = AerEstimator().run([(isa, obs, pontos_isa[amostra])]).result()[0].data.evs
    erro = float(np.abs(r - z_ideal[amostra]).max())
    print(f"LOCAL TEST: maximum error against the model ideal <Z> on {len(amostra)} points = {erro:.2e}")
    assert erro < 1e-6
    json.dump(plano, open("ruido/hw_plano_teste.json", "w"), indent=1); print("NOTHING WAS SENT. Plan saved to ruido/hw_plano_teste.json")
else:
    est = EstimatorV2(mode=backend)
    est.options.dynamical_decoupling.enable = True; est.options.dynamical_decoupling.sequence_type = "XY4"
    est.options.twirling.enable_gates = True
    est.options.default_precision = PRECISAO; est.options.max_execution_time = TETO_EXEC_S
    job = est.run([(isa, obs, pontos_isa)], precision=PRECISAO)
    plano.update(job_id=job.job_id(), rotulos=rotulos, z_ideal=z_ideal.tolist())
    json.dump(plano, open("ruido/hw_plano_enviado.json", "w"), indent=1)
    print("JOB SUBMITTED:", job.job_id(), "| Runtime estimate:", getattr(job, "usage_estimation", None))
