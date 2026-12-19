# -*- coding: utf-8 -*-
"""Step 5 (venv_hw): READ-ONLY. Retrieves the job submitted by step 4 and saves <Z> per point, standard error and usage metrics.
Usage: python ruido/etapa5_hw_resultado.py"""
import json, numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService
plano = json.load(open("ruido/hw_plano_enviado.json"))
job = QiskitRuntimeService().job(plano["job_id"])
print("status:", job.status())
if str(job.status()) in ("DONE", "JobStatus.DONE"):
    d = job.result()[0].data
    z_hw, std = np.array(d.evs), np.array(d.stds); z_id = np.array(plano["z_ideal"])
    uso = job.metrics().get("usage", {})
    np.savez("ruido/hw_resultado.npz", z_hw=z_hw, std=std, z_ideal=z_id, rotulos=np.array(plano["rotulos"]))
    desv = z_hw - z_id
    print(f"points {len(z_hw)} | mean deviation {desv.mean():+.4f} | RMS {np.sqrt((desv**2).mean()):.4f} | mean standard error {std.mean():.4f}")
    print("billed time (s):", uso.get("qpu_charge_time_seconds"), "| units:", uso.get("value"))
    for s in plano["seeds"]:
        m = np.array(plano["rotulos"])[:, 0] == s
        print(f"  seed {s:>4}: mean deviation {desv[m].mean():+.4f}  RMS {np.sqrt((desv[m]**2).mean()):.4f}")
