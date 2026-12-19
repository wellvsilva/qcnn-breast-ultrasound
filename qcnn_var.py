# -*- coding: utf-8 -*-
"""
Variations of the quantum head (design-sensitivity study, NOT a search for quantum advantage).
Exact simulation in PennyLane (backprop, no estimator noise, no SPSA). Each factor varies in isolation:
  optimizer/gradient : noisy SPSA (qcnn_lib, qiskit) vs exact (here)
  circuit            : QCNN (real-valued gates, pooling) vs VQC with re-uploading (complex gates)
  readout            : 1 observable (Z of qubit 0) vs multi-observable (Z_i and Z_i Z_{i+1} on a ring, 12 outputs)
  depth              : number of re-uploading layers L
  qubits             : 2 to 8
Each quantum variant has a classical surrogate with a similar number of parameters and the same fusion.
Variants (names used in resultados/): see VARIANTES.
"""
import numpy as np
import torch
import torch.nn as nn
import pennylane as qml
import qcnn_lib as L

# name -> dict(arq (architecture), n (qubits), L (layers), leitura (readout))
VARIANTES = {
    "pl_qcnn":        dict(arq="qcnn", n=6, L=1, leitura="z1"),     # faithful port of the original circuit, exact gradient
    "pl_qcnn_multi":  dict(arq="qcnn", n=6, L=1, leitura="multi"),  # + multi-observable readout
    "pl_vqc_z1":      dict(arq="vqc",  n=6, L=2, leitura="z1"),     # re-uploading + complex gates, 1 observable
    "pl_vqc_multi":   dict(arq="vqc",  n=6, L=2, leitura="multi"),  # re-uploading + complex gates + multi readout
    "pl_vqc_multi_L1": dict(arq="vqc", n=6, L=1, leitura="multi"),
    "pl_vqc_multi_L3": dict(arq="vqc", n=6, L=3, leitura="multi"),
}
for nq in (1, 2, 3, 4, 5, 7, 8):
    VARIANTES[f"pl_vqc_multi_q{nq}"] = dict(arq="vqc", n=nq, L=2, leitura="multi")
# classical surrogates (same output and fusion): n_out outputs, oculta (hidden) units
CLASSICOS = {"c_multi": dict(n_out=12, oculta=2), "c_z1": dict(n_out=1, oculta=3)}


def pares_zz(n):
    """Pairs (k, k+1) on a ring. n=1: none (no entanglement); n=2: one pair; n>=3: n pairs."""
    return [] if n == 1 else ([(0, 1)] if n == 2 else [(k, (k + 1) % n) for k in range(n)])


def observaveis(n, leitura):
    if leitura == "z1":
        return [qml.PauliZ(0)]
    return [qml.PauliZ(i) for i in range(n)] + [qml.PauliZ(a) @ qml.PauliZ(b) for a, b in pares_zz(n)]


def n_saidas(cfg):
    return len(observaveis(cfg["n"], cfg["leitura"]))


def n_pesos(cfg):
    n = cfg["n"]
    if cfg["arq"] == "qcnn":
        w, ativos = 0, n
        while ativos > 1:
            half = ativos // 2; w += half * 5; ativos = half + (ativos % 2)
        return w
    return cfg["L"] * (3 * n + len(pares_zz(n)))  # per layer: RZ,RY,RZ per qubit + one RZZ per pair


def _qcnn(x, w, n):
    """Faithful copy of qcnn_lib.build_qcnn_circuit; w follows the SAME order as the qiskit weight_params."""
    for k in range(n):
        qml.RY(x[:, k], wires=k)
    ativos, i_w = list(range(n)), 0
    while len(ativos) > 1:
        half, prox = len(ativos) // 2, []
        for i in range(half):
            a, b = ativos[i], ativos[half + i]
            p = w[i_w:i_w + 4]; i_w += 4
            qml.RY(p[0], wires=a); qml.RY(p[1], wires=b); qml.CNOT(wires=[a, b])
            qml.RY(p[2], wires=a); qml.RY(p[3], wires=b); qml.CNOT(wires=[b, a])
            qml.CRY(w[i_w], wires=[b, a]); i_w += 1
            prox.append(a)
        if len(ativos) % 2 == 1:
            prox.append(ativos[-1])
        ativos = prox


def _vqc(x, w, n, camadas):
    """Re-uploading: at each layer re-sends x (RY) and applies trainable RZ-RY-RZ per qubit + RZZ on a ring."""
    i_w = 0
    for _ in range(camadas):
        for k in range(n):
            qml.RY(x[:, k], wires=k)
        for k in range(n):
            qml.RZ(w[i_w], wires=k); qml.RY(w[i_w + 1], wires=k); qml.RZ(w[i_w + 2], wires=k); i_w += 3
        for a, b in pares_zz(n):
            qml.IsingZZ(w[i_w], wires=[a, b]); i_w += 1


class CabecaPL(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg; n = cfg["n"]
        self.dev = qml.device("default.qubit", wires=n)
        self.obs = observaveis(n, cfg["leitura"])
        self.w = nn.Parameter(0.1 * torch.randn(n_pesos(cfg), dtype=torch.float64))  # seeded by fixar_sementes
        arq, camadas = cfg["arq"], cfg["L"]

        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def circuito(x, w):
            (_qcnn(x, w, n) if arq == "qcnn" else _vqc(x, w, n, camadas))
            return [qml.expval(o) for o in self.obs]
        self.circuito = circuito
        self.n_out = len(self.obs)

    def forward(self, x):  # x: (B, n) in [-pi, pi]
        out = self.circuito(x.double(), self.w)
        out = torch.stack(list(out), dim=-1) if isinstance(out, (list, tuple)) else out.unsqueeze(-1)
        return out.float()


class CabecaClassica(nn.Module):
    def __init__(self, n_in, n_out, oculta):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n_in, oculta), nn.Tanh(), nn.Linear(oculta, n_out)); self.n_out = n_out
    def forward(self, x): return self.f(x)


class ModeloVar(L.Modelo):
    """Same fusion as the original hybrid (alpha = sigmoid(gamma)), changing only the head and the n_saidas -> 32 projection."""
    def __init__(self, variante, spsa_seed=None, blocos_descongelados=3, dropout=0.3, fused_dim=32):
        nn.Module.__init__(self)
        self.variante = variante
        import timm
        self.backbone = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=0, drop_rate=dropout)
        nomes = [f"blocks.{11 - k}." for k in range(blocos_descongelados)]
        for nm, p in self.backbone.named_parameters():
            p.requires_grad = any(b in nm for b in nomes) or ("norm." in nm)
        fd = self.backbone.num_features
        if variante in VARIANTES:
            cfg = VARIANTES[variante]; n = cfg["n"]
            self.qlayer = CabecaPL(cfg)
        else:
            nome = variante.split("__")[0]
            if nome in CLASSICOS:
                cc = CLASSICOS[nome]; n = 6
            else:  # c_q{n}: same bottleneck n and same outputs as variant pl_vqc_multi_q{n}, similar parameter count
                n = int(nome.split("_q")[1]); cfg = VARIANTES[f"pl_vqc_multi_q{n}"]; n_out = n_saidas(cfg); P = n_pesos(cfg)
                cc = dict(n_out=n_out, oculta=max(1, round((P - n_out) / (n + 1 + n_out))))
            self.qlayer = CabecaClassica(n, cc["n_out"], cc["oculta"])
        self.n_params_q = sum(p.numel() for p in self.qlayer.parameters())
        self.reduce = nn.Linear(fd, n)
        self.quantum_proj = nn.Linear(self.qlayer.n_out, fused_dim)
        self.classical_branch = nn.Sequential(nn.Linear(fd, fused_dim), nn.ReLU(), nn.Dropout(dropout))
        self.gamma = nn.Parameter(torch.tensor(0.0))
        self.head = nn.Linear(fused_dim, 2)

    def _raw(self, feat):
        return self.qlayer(torch.tanh(self.reduce(feat)) * np.pi)

    def forward(self, x, modo="real", gerador=None):
        feat = self.backbone(x); raw = self._raw(feat)
        if modo == "const":
            raw = raw.mean(0, keepdim=True).detach().expand_as(raw)
        elif modo == "ruido":
            mu, sd = raw.mean(0, keepdim=True).detach(), raw.std(0, keepdim=True).detach()
            raw = torch.randn(raw.shape, generator=gerador) * sd + mu
        elif modo == "embaralhado":
            raw = raw[torch.randperm(raw.shape[0], generator=gerador)]
        a = torch.sigmoid(self.gamma)
        return self.head(a * self.classical_branch(feat) + (1 - a) * self.quantum_proj(raw))


def construtor(variante, spsa_seed, dropout=0.3):
    return ModeloVar(variante, spsa_seed, dropout=dropout)
