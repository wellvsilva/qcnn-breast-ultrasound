# -*- coding: utf-8 -*-
"""Step 8b (venv_hw): corrects the emulated readout mitigation of the April snapshot, which in step 8 used the SAME-DAY readout errors.
Here it uses the errors of FakeKingston itself (April) for the measured qubit. Reads local files only."""
import numpy as np
from qiskit_ibm_runtime.fake_provider import FakeKingston
D = np.load("ruido/sim_calibracao_dia.npz"); S = np.load("ruido/sim_mesmos_pontos.npz"); qmed = int(S["layout"][0])
p = FakeKingston().properties()
a = p.qubit_property(qmed, "prob_meas1_prep0")[0]; b = p.qubit_property(qmed, "prob_meas0_prep1")[0]   # a = P(ler 1|0), b = P(ler 0|1)
mit = lambda z: (z - (b - a)) / (1 - a - b)
print(f"qubit {qmed}, April: P(1|0)={a:.4f} P(0|1)={b:.4f} | same day: e1={float(D['e1']):.4f} e0={float(D['e0']):.4f}")
np.savez("ruido/abril_mitigado_corrigido.npz", abril_bruto=D["abril_bruto"], abril_mitigado=mit(D["abril_bruto"]), e1_abril=a, e0_abril=b)
