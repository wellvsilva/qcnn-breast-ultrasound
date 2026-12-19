# READ-ONLY: queries an existing IBM Quantum job and saves its metadata and calibration. Submits nothing.
# Requires IBM Quantum credentials saved locally via QiskitRuntimeService.save_account (never stored in this repository).
import json, sys, traceback
from qiskit_ibm_runtime import QiskitRuntimeService
JOB = "d9l3lp2br2fc73e85lh0"
out = {"job_id": JOB}
svc = QiskitRuntimeService()
job = svc.job(JOB)
def g(f, nome):
    try: out[nome] = f()
    except Exception as e: out[nome] = f"ERROR {type(e).__name__}: {str(e)[:160]}"
g(lambda: str(job.status()), "status")
g(lambda: job.backend().name, "backend")
g(lambda: job.creation_date.isoformat(), "criado_em")
g(lambda: job.metrics(), "metricas")
g(lambda: job.usage_estimation, "uso_estimado")
try:
    insp = job.inputs
    out["inputs_chaves"] = list(insp.keys())
    out["opcoes"] = {k: v for k, v in insp.items() if k in ("options", "version", "resilience_level", "support_qiskit")}
    pub = insp["pubs"][0]
    circ = pub[0]
    out["circuito_transpilado"] = dict(depth=circ.depth(), n_qubits_fisicos_usados=len([q for q in circ.qubits if any(q in i.qubits for i in circ.data)]),
                                       contagem_portas=dict(circ.count_ops()), portas_2q=sum(v for k, v in circ.count_ops().items() if k in ("cz", "ecr", "cx")))
    try:
        layout = circ.layout
        out["layout_qubits_fisicos"] = [int(circ.find_bit(q).index) for q in circ.qubits if any(q in i.qubits for i in circ.data)][:20]
    except Exception as e: out["layout_qubits_fisicos"] = f"ERROR {type(e).__name__}"
    out["shots_pub"] = pub[3] if len(pub) > 3 else None
    out["n_pontos_parametros"] = int(getattr(pub[2], "shape", [0])[0]) if len(pub) > 2 else None
except Exception as e:
    out["inputs_erro"] = f"{type(e).__name__}: {str(e)[:200]}"
try:
    import numpy as np
    be = svc.backend("ibm_kingston"); dt = job.creation_date
    props = be.properties(datetime=dt)
    out["calibracao_data"] = str(props.last_update_date)
    def q(f, i):
        try: return f(i)
        except Exception: return None
    n = be.num_qubits
    t1 = [q(props.t1, i) for i in range(n)]; t2 = [q(props.t2, i) for i in range(n)]; ro = [q(props.readout_error, i) for i in range(n)]
    arr = lambda x: np.array([v for v in x if v is not None], float)
    out["calibracao_resumo"] = dict(n_qubits=n, qubits_sem_T1=[i for i, v in enumerate(t1) if v is None],
        t1_us_mediana=float(np.median(arr(t1))) * 1e6, t2_us_mediana=float(np.median(arr(t2))) * 1e6, erro_leitura_mediano=float(np.median(arr(ro))))
    usados = out.get("layout_qubits_fisicos")
    if isinstance(usados, list):
        out["calibracao_qubits_usados"] = {int(i): dict(t1_us=(t1[i] or 0) * 1e6, t2_us=(t2[i] or 0) * 1e6, erro_leitura=ro[i]) for i in usados}
        try:
            out["erro_cz_por_par_usado"] = {}
            for g in props.gates:
                if g.gate in ("cz", "ecr", "cx") and all(x in usados for x in g.qubits):
                    out["erro_cz_por_par_usado"][str(g.qubits)] = next((p.value for p in g.parameters if p.name == "gate_error"), None)
        except Exception as e: out["erro_cz_por_par_usado"] = f"ERROR {type(e).__name__}"
except Exception as e:
    out["calibracao_erro"] = f"{type(e).__name__}: {str(e)[:200]}"
json.dump(out, open("resultados_hardware/job_info.json", "w"), indent=1, default=str)
mostrar = {k: v for k, v in out.items() if not k.startswith("_")}
print(json.dumps(mostrar, indent=1, default=str)[:3500])
