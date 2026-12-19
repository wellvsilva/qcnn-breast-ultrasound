# -*- coding: utf-8 -*-
"""Step 10 (venv_hw): CONTROL job on the hardware, 100 points chosen among the 360 of the main job (10 seeds x 10 images),
with the same circuit, XY4 and gate twirling, but WITHOUT readout mitigation (resilience_level = 0). Isolates the effect of
mitigation on the attenuation of <Z>.
Default = local test (nothing is sent). Submission only with --enviar (requires IBM Quantum credentials and explicit authorization)."""
import sys, json, numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
ENVIAR = "--enviar" in sys.argv
plano = json.load(open("ruido/hw_plano_enviado.json")); SEEDS = plano["seeds"]; idx = np.array(plano["indices_imagens"])
src = open("ruido/etapa4_hardware.py").read(); exec(src[src.index("def circuito"):src.index("# ---- fixed subset")])
ext = {s: np.load(f"ruido/ext_hibrido_seed{s}.npz") for s in SEEDS}; y = ext[SEEDS[0]]["y"]
rs = np.random.RandomState(20261220)
mal = [i for i in idx if y[i] == 0]; nor = [i for i in idx if y[i] == 1]
sel = np.array(sorted(list(rs.choice(mal, 3, replace=False)) + list(rs.choice(nor, 7, replace=False))))      # 10 images, the same in all seeds
qc, inp, w = circuito(); nomes = [p.name for p in inp] + [p.name for p in w]
rot = [tuple(r) for r in plano["rotulos"]]; pos = {r: k for k, r in enumerate(rot)}
pontos, ref = [], []
for s in SEEDS:
    e = ext[s]; wv = {p.name: v for p, v in zip(w, e["w"])}
    for i in sel:
        v = dict(wv); v.update({f"x{k}": float(e["x"][i, k]) for k in range(6)}); pontos.append([v[n] for n in nomes]); ref.append(pos[(s, int(i))])
pontos = np.array(pontos); ref = np.array(ref); n = len(pontos)
S_REAL, S_TETO, COTA = 414 / 360, 241.3136 / 156, 186
print(f"control: {n} points | expected cost ≈ {n*S_REAL:.0f} s | ceiling ≈ {n*S_TETO:.0f} s | remaining quota (queried) {COTA} s"); assert n * S_TETO < COTA
if ENVIAR:
    from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2
    svc = QiskitRuntimeService(); rest = svc.usage()["usage_remaining_seconds"]; print("remaining quota:", rest); assert rest >= n * S_TETO
    backend = svc.backend("ibm_kingston")
else:
    from qiskit_ibm_runtime.fake_provider import FakeKingston; backend = FakeKingston()
isa = generate_preset_pass_manager(backend=backend, optimization_level=1, seed_transpiler=1234).run(qc)
obs = SparsePauliOp("IIIIIZ").apply_layout(isa.layout); ordem = [p.name for p in isa.parameters]
pontos_isa = pontos[:, [nomes.index(nm) for nm in ordem]]
print(f"transpiled ({backend.name}): depth {isa.depth()}, CZ {isa.count_ops().get('cz', 0)}")
if not ENVIAR:
    from qiskit_ibm_runtime import EstimatorV2
    est = EstimatorV2(mode=backend)
    est.options.dynamical_decoupling.enable = True; est.options.dynamical_decoupling.sequence_type = "XY4"; est.options.twirling.enable_gates = True
    est.options.resilience_level = 0; est.options.default_precision = 0.015625; est.options.max_execution_time = 170
    print("valid options:", {"resilience_level": est.options.resilience_level, "twirling.enable_gates": est.options.twirling.enable_gates,
          "twirling.enable_measure": est.options.twirling.enable_measure, "DD": est.options.dynamical_decoupling.sequence_type,
          "measure_mitigation": est.options.resilience.measure_mitigation})
    from qiskit_aer.primitives import EstimatorV2 as AerEst
    r = AerEst().run([(isa, obs, pontos_isa[::10])]).result()[0].data.evs; zi = np.load("ruido/hw_resultado.npz")["z_ideal"][ref[::10]]
    print(f"LOCAL TEST: maximum error against the ideal <Z> on {len(r)} points = {np.abs(r - zi).max():.1e}"); assert np.abs(r - zi).max() < 1e-6
    json.dump(dict(n=n, indices_ref=ref.tolist(), imagens=sel.tolist()), open("ruido/hw_controle_plano_teste.json", "w")); print("NOTHING WAS SENT.")
else:
    est = EstimatorV2(mode=backend)
    est.options.dynamical_decoupling.enable = True; est.options.dynamical_decoupling.sequence_type = "XY4"; est.options.twirling.enable_gates = True
    est.options.resilience_level = 0; est.options.default_precision = 0.015625; est.options.max_execution_time = 170
    job = est.run([(isa, obs, pontos_isa)], precision=0.015625)
    json.dump(dict(job_id=job.job_id(), n=n, indices_ref=ref.tolist(), imagens=sel.tolist(), backend=backend.name), open("ruido/hw_controle_enviado.json", "w"), indent=1)
    print("CONTROL JOB SUBMITTED:", job.job_id())
