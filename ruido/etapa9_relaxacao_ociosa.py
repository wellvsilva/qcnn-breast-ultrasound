# -*- coding: utf-8 -*-
"""Step 9 (venv_hw): adds to the same-day calibration model the RELAXATION OF IDLE QUBITS (idle time), which the previous model lacked.
The circuit is scheduled (ALAP) with the real gate durations of the day; each delay becomes a thermal-relaxation channel with the T1 and T2 of the day.
Two variants: (i) without dynamical decoupling (T1 and T2 of the day); (ii) with ideal dynamical decoupling (T2 = 2 T1, i.e. no extra pure dephasing).
Same 360 points, same circuit, 4096 shots, distinct seed per point, emulated readout mitigation at the end.
Usage: python ruido/etapa9_relaxacao_ociosa.py [n_pontos_para_teste]"""
import json, sys, time, numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.transpiler import PassManager, InstructionDurations
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, thermal_relaxation_error, depolarizing_error, ReadoutError
from qiskit.quantum_info import average_gate_fidelity
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime.fake_provider import FakeKingston
NT = int(sys.argv[1]) if len(sys.argv) > 1 else None
plano = json.load(open("ruido/hw_plano_enviado.json")); SEEDS = plano["seeds"]; idx = np.array(plano["indices_imagens"]); SHOTS = 4096
src = open("ruido/etapa4_hardware.py").read(); exec(src[src.index("def circuito"):src.index("# ---- fixed subset")])
ext = {s: np.load(f"ruido/ext_hibrido_seed{s}.npz") for s in SEEDS}; qc, inp, w = circuito(); pontos = []
for s in SEEDS:
    e = ext[s]; wv = {p.name: v for p, v in zip(w, e["w"])}
    for i in idx:
        v = dict(wv); v.update({f"x{k}": float(e["x"][i, k]) for k in range(6)}); pontos.append(v)
if NT: pontos = pontos[:NT]
svc = QiskitRuntimeService(); job = svc.job(plano["job_id"]); props = svc.backend("ibm_kingston").properties(datetime=job.creation_date)
fake = FakeKingston(); qm = QuantumCircuit(6, 1); qm.compose(qc, inplace=True); qm.measure(0, 0)
perm = tuple(int(x) for x in np.load("ruido/sim_mesmos_pontos.npz")["layout"]); qt = transpile(qm, backend=fake, initial_layout=list(perm), optimization_level=1, seed_transpiler=1234)
ativos = sorted(set(perm)); pares = sorted({tuple(qt.find_bit(q).index for q in i.qubits) for i in qt.data if i.operation.name == "cz"})
# durations of the day (seconds)
dur = [("rz", None, 0.0, "s")]
for q in ativos:
    dur += [("sx", [q], props.gate_length("sx", [q]), "s"), ("x", [q], props.gate_length("x", [q]), "s"), ("measure", [q], props.readout_length(q), "s")]
for a, b in pares: dur.append(("cz", [a, b], props.gate_length("cz", [a, b]), "s"))
DT = 1e-9; durations = InstructionDurations(dur, dt=DT)
esc = PassManager([ALAPScheduleAnalysis(durations), PadDelay()]).run(qt)
tempo_total = max(esc.qubit_duration(esc.qubits[q]) for q in ativos) * DT if hasattr(esc, "qubit_duration") else float("nan")
print(f"scheduled: circuit duration ≈ {tempo_total*1e6:.2f} us | delays on active qubits: {sum(1 for i in esc.data if i.operation.name=='delay' and esc.find_bit(i.qubits[0]).index in ativos)}", flush=True)
def tr(q, t, dd):
    t1 = props.t1(q); t2 = min(2 * t1, 2 * t1 if dd else props.t2(q)); return thermal_relaxation_error(t1, t2, t)
def com_ociosa(dd):
    c = QuantumCircuit(*esc.qregs, *esc.cregs); mapa = {q: esc.find_bit(q).index for q in esc.qubits}
    for i in esc.data:
        q0 = mapa[i.qubits[0]]
        if i.operation.name == "delay":
            if q0 in ativos and i.operation.duration > 0:
                c.append(tr(q0, i.operation.duration * DT, dd).to_instruction(), [i.qubits[0]])
            continue
        c.append(i.operation, i.qubits, i.clbits)
    return c
def infid(err): return 1 - average_gate_fidelity(err.to_quantumchannel())
nm = NoiseModel(basis_gates=["rz", "sx", "x", "cz", "id", "delay"])
for q in ativos:
    for g in ("sx", "x"):
        eps = props.gate_error(g, [q]); t = props.gate_length(g, [q]); trg = thermal_relaxation_error(props.t1(q), min(props.t2(q), 2 * props.t1(q)), t)
        lam = max(0.0, (eps - infid(trg)) * 2); nm.add_quantum_error(trg.compose(depolarizing_error(min(lam, 1.0), 1)) if lam > 0 else trg, g, [q])
    e1, e0 = props.qubit_property(q, "prob_meas1_prep0")[0], props.qubit_property(q, "prob_meas0_prep1")[0]
    nm.add_readout_error(ReadoutError([[1 - e1, e1], [e0, 1 - e0]]), [q])
for a, b in pares:
    eps = props.gate_error("cz", [a, b]); t = props.gate_length("cz", [a, b])
    trg = thermal_relaxation_error(props.t1(b), min(props.t2(b), 2 * props.t1(b)), t).tensor(thermal_relaxation_error(props.t1(a), min(props.t2(a), 2 * props.t1(a)), t))
    lam = max(0.0, (eps - infid(trg)) * 4 / 3); nm.add_quantum_error(trg.compose(depolarizing_error(min(lam, 1.0), 2)) if lam > 0 else trg, "cz", [a, b])
qmed = perm[0]; e1 = props.qubit_property(qmed, "prob_meas1_prep0")[0]; e0 = props.qubit_property(qmed, "prob_meas0_prep1")[0]
mit = lambda z: (z - (e0 - e1)) / (1 - e0 - e1)
def corrida(circ, nome):
    sim = AerSimulator(noise_model=nm, method="density_matrix"); z = []
    for k, v in enumerate(pontos):
        cb = circ.assign_parameters({p: v[p.name] for p in circ.parameters})
        c = sim.run(cb, shots=SHOTS, seed_simulator=200000 + k).result().get_counts(); n0, n1 = c.get("0", 0), c.get("1", 0); z.append((n0 - n1) / (n0 + n1))
    print(nome, "ok", time.strftime("%H:%M:%S"), flush=True); return np.array(z)
res = {}
for nome, dd in (("ociosa_sem_DD", False), ("ociosa_com_DD_ideal", True)):
    res[nome] = corrida(com_ociosa(dd), nome); res[nome + "_mitigado"] = mit(res[nome])
zi = np.load("ruido/sim_mesmos_pontos.npz")["ideal"][:len(pontos)]; zh = np.load("ruido/hw_resultado.npz")["z_hw"][:len(pontos)]
if not NT: np.savez("ruido/sim_relaxacao_ociosa.npz", **res)
for nome, z in [("real hardware", zh)] + [(k, v) for k, v in res.items()]:
    a = np.polyfit(zi, z, 1)[0]; print(f"{nome:28} attenuation a = {a:.4f} | mean deviation {np.mean(z-zi):+.4f} | RMS {np.sqrt(np.mean((z-zi)**2)):.4f}")
