# READ-ONLY: retrieves the control job (without readout mitigation) and compares it with the main job and with the simulations on the SAME 100 points.
import json, numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService
c = json.load(open("ruido/hw_controle_enviado.json")); job = QiskitRuntimeService().job(c["job_id"]); ref = np.array(c["indices_ref"])
print("status:", job.status()); d = job.result()[0].data; zc, sc = np.array(d.evs), np.array(d.stds)
m = job.metrics(); print("billed time (s):", m["usage"]["qpu_charge_time_seconds"], "| RUs:", round(m["usage"]["value"], 2))
H = np.load("ruido/hw_resultado.npz"); S = np.load("ruido/sim_mesmos_pontos.npz"); D = np.load("ruido/sim_calibracao_dia.npz")
zi = H["z_ideal"][ref]; zp = H["z_hw"][ref]
def reg(z):
    a, b = np.polyfit(zi, z, 1); r = z - (a * zi + b); se = np.sqrt((r**2).sum() / (len(z) - 2) / ((zi - zi.mean())**2).sum()); return a, 1.96 * se, b
linhas = [("hardware WITHOUT readout mitigation (control)", zc), ("hardware WITH readout mitigation (main job)", zp),
          ("simulation: same-day calibration, raw", D["dia_bruto"][ref]), ("simulation: same-day calibration, readout mitigated", D["dia_mitigado"][ref]),
          ("simulation: fixed snapshot, raw", D["abril_bruto"][ref]), ("simulation: fixed snapshot, readout mitigated", D["abril_mitigado"][ref])]
print(f"\n100 points (10 seeds x 10 images); ideal <Z> range {zi.min():.2f} to {zi.max():.2f}; mean standard error of the control {sc.mean():.4f}")
for nome, z in linhas:
    a, m_, b = reg(z); dd = z - zi; print(f"{nome:50} a = {a:.3f} ± {m_:.3f} | mean deviation {dd.mean():+.4f} | RMS {np.sqrt((dd**2).mean()):.4f}")
dif = zc - zp; print(f"\ncontrol minus main: mean {dif.mean():+.4f} | RMS {np.sqrt((dif**2).mean()):.4f}")
rot = np.array(c["indices_ref"]); seeds = H["rotulos"][ref][:, 0]
print("attenuation per seed (control | main):", {int(s): (round(reg_s[0], 3), round(reg_p[0], 3)) for s in np.unique(seeds) for reg_s, reg_p in [(np.polyfit(zi[seeds == s], zc[seeds == s], 1), np.polyfit(zi[seeds == s], zp[seeds == s], 1))]})
np.savez("ruido/hw_controle_resultado.npz", z_controle=zc, std=sc, z_ideal=zi, z_principal=zp, ref=ref)
