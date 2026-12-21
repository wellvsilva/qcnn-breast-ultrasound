# -*- coding: utf-8 -*-
"""Measures the standard deviation that the EstimatorQNN of qiskit-machine-learning 0.8.x adds to each expectation value when
default_precision is NOT set (default 1/64) and shows that default_precision=0.0 removes it. Repeats the forward pass for the same input.
Run from the project root with the main environment: venv/bin/python ruido/medir_ruido_estimador.py"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import qcnn_lib as L
from qiskit.primitives import StatevectorEstimator
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit.quantum_info import SparsePauliOp
qc, inp, w, _read = L.build_qcnn_circuit(6)
obs = [SparsePauliOp("IIIIIZ")]
rng = np.random.RandomState(0); x = rng.uniform(-np.pi, np.pi, 6); wt = rng.uniform(-1, 1, len(w))
for nome, prec in [("default (1/64)", None), ("default_precision=0.0", 0.0)]:
    kw = {} if prec is None else {"default_precision": prec}
    qnn = EstimatorQNN(circuit=qc, input_params=inp, weight_params=w, observables=obs, estimator=StatevectorEstimator(), **kw)
    v = np.array([float(qnn.forward(x, wt)[0, 0]) for _ in range(1000)])
    print(f"{nome:24s} mean = {v.mean():+.5f}  std over 1000 calls = {v.std(ddof=1):.5f}")
