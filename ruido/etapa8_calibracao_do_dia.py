# -*- coding: utf-8 -*-
"""Step 8 (venv_hw): simulates the SAME 360 points of the real job with the job's SAME-DAY CALIBRATION (ibm_kingston properties on 2026-12-19 at 11:19, 6 min before the job),
with the same transpiled circuit (physical qubits 57, 65 to 69), 4096 shots per point and a DISTINCT seed per point (independent errors).
Scenarios: same-day calibration, raw; same-day calibration with emulated readout mitigation (correction of the readout bias of the measured qubit, as TREX does for a Z observable);
FakeKingston snapshot (April), raw and mitigated. Does not emulate twirling (it does not change already stochastic noise) nor dynamical decoupling (there is no idle-time noise model)."""
import json, itertools, time, numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime.fake_provider import FakeKingston
plano = json.load(open("ruido/hw_plano_enviado.json")); SEEDS = plano["seeds"]; idx = np.array(plano["indices_imagens"]); SHOTS = 4096
src = open("ruido/etapa4_hardware.py").read(); exec(src[src.index("def circuito"):src.index("# ---- fixed subset")])
ext = {s: np.load(f"ruido/ext_hibrido_seed{s}.npz") for s in SEEDS}
qc, inp, w = circuito(); pontos = []
for s in SEEDS:
    e = ext[s]; wv = {p.name: v for p, v in zip(w, e["w"])}
    for i in idx:
        v = dict(wv); v.update({f"x{k}": float(e["x"][i, k]) for k in range(6)}); pontos.append(v)
svc = QiskitRuntimeService(); job = svc.job(plano["job_id"]); props = svc.backend("ibm_kingston").properties(datetime=job.creation_date)
print("same-day calibration:", props.last_update_date, flush=True)
fake = FakeKingston(); qm = QuantumCircuit(6, 1); qm.compose(qc, inplace=True); qm.measure(0, 0)
perm = tuple(int(x) for x in np.load("ruido/sim_mesmos_pontos.npz")["layout"]); qt = transpile(qm, backend=fake, initial_layout=list(perm), optimization_level=1, seed_transpiler=1234)
qmed = perm[0]; e1 = props.qubit_property(qmed, "prob_meas1_prep0")[0]; e0 = props.qubit_property(qmed, "prob_meas0_prep1")[0]
print(f"measured qubit {qmed}: p(1|0)={e1:.4f} p(0|1)={e0:.4f} | depth {qt.depth()} CZ {qt.count_ops().get('cz', 0)}", flush=True)

from qiskit_aer.noise import thermal_relaxation_error, depolarizing_error, ReadoutError
from qiskit.quantum_info import average_gate_fidelity
def tr_err(q, t):
    t1, t2 = props.t1(q), props.t2(q); t2 = min(t2, 2 * t1)
    return thermal_relaxation_error(t1, t2, t)
def infid(err, n):
    from qiskit.quantum_info import Choi
    return 1 - average_gate_fidelity(err.to_quantumchannel())
def modelo_do_dia(qubits, pares):
    """Model built from the same-day properties: gate error (average infidelity) = thermal relaxation during the gate + remaining depolarization;
    asymmetric readout error per qubit. No idle-time noise."""
    nm = NoiseModel(basis_gates=["rz", "sx", "x", "cz", "id", "delay"])
    for q in qubits:
        for g in ("sx", "x"):
            eps = props.gate_error(g, [q]); t = props.gate_length(g, [q]); tr = tr_err(q, t)
            lam = max(0.0, (eps - infid(tr, 1)) * 2 / 1); err = tr.compose(depolarizing_error(min(lam, 1.0), 1)) if lam > 0 else tr
            nm.add_quantum_error(err, g, [q])
        e1_, e0_ = props.qubit_property(q, "prob_meas1_prep0")[0], props.qubit_property(q, "prob_meas0_prep1")[0]
        nm.add_readout_error(ReadoutError([[1 - e1_, e1_], [e0_, 1 - e0_]]), [q])
    for a, b in pares:
        eps = props.gate_error("cz", [a, b]); t = props.gate_length("cz", [a, b]); tr = tr_err(b, t).tensor(tr_err(a, t))
        lam = max(0.0, (eps - infid(tr, 2)) * 4 / 3); err = tr.compose(depolarizing_error(min(lam, 1.0), 2)) if lam > 0 else tr
        nm.add_quantum_error(err, "cz", [a, b])
    return nm
pares = sorted({tuple(qt.find_bit(q).index for q in i.qubits) for i in qt.data if i.operation.name == "cz"})
nm_dia = modelo_do_dia(sorted(set(perm)), pares)
print("same-day model: qubits", sorted(set(perm)), "| CZ pairs", pares, flush=True)

nm_abr = NoiseModel.from_backend(fake)
def corrida(nm, nome):
    sim = AerSimulator(noise_model=nm, method="density_matrix"); z = []
    for k, v in enumerate(pontos):
        cb = qt.assign_parameters({p: v[p.name] for p in qt.parameters})
        c = sim.run(cb, shots=SHOTS, seed_simulator=100000 + k).result().get_counts(); n0, n1 = c.get("0", 0), c.get("1", 0); z.append((n0 - n1) / (n0 + n1))
    print(nome, "ok", time.strftime("%H:%M:%S"), flush=True); return np.array(z)
z_dia = corrida(nm_dia, "same-day calibration")
z_abr = corrida(nm_abr, "April snapshot")
mit = lambda z: (z - (e0 - e1)) / (1 - e0 - e1)
np.savez("ruido/sim_calibracao_dia.npz", dia_bruto=z_dia, dia_mitigado=mit(z_dia), abril_bruto=z_abr, abril_mitigado=mit(z_abr), e0=e0, e1=e1)
zi = np.load("ruido/sim_mesmos_pontos.npz")["ideal"]; zh = np.load("ruido/hw_resultado.npz")["z_hw"]
for nome, z in [("real hardware", zh), ("same day, raw", z_dia), ("same day, readout mitigated", mit(z_dia)), ("April, raw", z_abr), ("April, readout mitigated", mit(z_abr))]:
    a = np.polyfit(zi, z, 1)[0]; d = z - zi; print(f"{nome:24} attenuation a = {a:.4f} | mean deviation {d.mean():+.4f} | RMS {np.sqrt((d**2).mean()):.4f}")
