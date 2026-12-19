# -*- coding: utf-8 -*-
"""
Block 2 of HYBRID ARCHITECTURE variations (sensitivity study; not a search for quantum advantage).
Same backbone, same protocol, same seeds. Each quantum variant has an equivalent classical surrogate.
  serial  : no classical shortcut branch (alpha frozen at ~0): f -> 6 -> head -> proj -> class
  concat  : fusion by concatenation [h_c ; h_q] -> Linear(64, 2), instead of a weighted sum
  enc     : RY encoding followed by RZ (complex state) with the multi-readout vqc circuit
Names (resultados/): pl_serial, c_serial, pl_concat, c_concat, pl_enc_rxrz_multi
Base quantum head: pl_vqc_multi (6 qubits, L=2, 12 observables). Base surrogate: c_multi.
"""
import numpy as np, torch, torch.nn as nn, pennylane as qml
import qcnn_lib as L, qcnn_var as V

NOVAS = {"pl_serial": "pl_vqc_multi", "c_serial": "c_multi", "pl_concat": "pl_vqc_multi",
         "c_concat": "c_multi", "pl_enc_rxrz_multi": "pl_vqc_multi",
         # block 3 (ideas from the literature, fixed before seeing results)
         "pl_multi2": "pl_vqc_multi", "c_multi2": "c_multi", "pl_sintese": "pl_vqc_multi",
         "c_sintese": "c_multi", "c_fourier": "c_multi",
         # block 4: non-saturated input (BatchNorm before the tanh), to test whether the module starts to influence the decision
         "pl_qcnn_ns": "pl_qcnn", "pl_vqc_multi_ns": "pl_vqc_multi", "c_multi_ns": "c_multi"}


class RamoZero(nn.Module):
    def forward(self, x): return x.new_zeros(x.shape[0], 32)


def _vqc_enc(x, w, n, camadas):
    i_w = 0
    for _ in range(camadas):
        for k in range(n):
            qml.RY(x[:, k], wires=k); qml.RZ(x[:, k], wires=k)
        for k in range(n):
            qml.RZ(w[i_w], wires=k); qml.RY(w[i_w + 1], wires=k); qml.RZ(w[i_w + 2], wires=k); i_w += 3
        for a, b in V.pares_zz(n):
            qml.IsingZZ(w[i_w], wires=[a, b]); i_w += 1


class CabecaEnc(V.CabecaPL):
    def __init__(self, cfg):
        super().__init__(cfg)
        n, camadas, obs = cfg["n"], cfg["L"], self.obs
        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def circuito(x, w):
            _vqc_enc(x, w, n, camadas)
            return [qml.expval(o) for o in obs]
        self.circuito = circuito


class CabecaDupla(nn.Module):
    """Two circuits in parallel on the same 6 inputs (RY and RY+RZ), outputs concatenated (24)."""
    def __init__(self):
        super().__init__()
        self.a = V.CabecaPL(V.VARIANTES["pl_vqc_multi"]); self.b = CabecaEnc(V.VARIANTES["pl_vqc_multi"])
        self.n_out = self.a.n_out + self.b.n_out
    def forward(self, x): return torch.cat([self.a(x), self.b(x)], dim=-1)


class CabecaFourier(nn.Module):
    """Classical Fourier surrogate: cos(kx), sin(kx), k=1..K per input, linear layer (Schreiber et al.)."""
    def __init__(self, n=6, K=2, n_out=12):
        super().__init__()
        self.K, self.n_out = K, n_out; self.lin = nn.Linear(2 * K * n, n_out)
    def forward(self, x):
        f = [g(k * x) for k in range(1, self.K + 1) for g in (torch.cos, torch.sin)]
        return self.lin(torch.cat(f, dim=-1))


class ModeloNovo(V.ModeloVar):
    def __init__(self, nome, spsa_seed=None, dropout=0.3):
        super().__init__(NOVAS[nome], spsa_seed, dropout=dropout)
        self.variante = nome
        self.tipo = nome.split("_")[1] if nome.split("_")[1] in ("serial", "concat") else "peso"
        if nome == "pl_enc_rxrz_multi":
            self.qlayer = CabecaEnc(V.VARIANTES["pl_vqc_multi"])
        if nome in ("pl_multi2", "pl_sintese"):
            self.qlayer = CabecaDupla()
        elif nome in ("c_multi2", "c_sintese"):
            self.qlayer = V.CabecaClassica(6, 24, 2)
        elif nome == "c_fourier":
            self.qlayer = CabecaFourier()
        if nome in ("pl_multi2", "pl_sintese", "c_multi2", "c_sintese", "c_fourier"):
            self.quantum_proj = nn.Linear(self.qlayer.n_out, 32)
        if nome.endswith("sintese"):
            self.tipo = "concat"
        if nome.endswith("_ns"):
            self.norm = nn.BatchNorm1d(6, affine=False)   # per-feature statistics; at test time uses the running averages
        if self.tipo == "serial":
            self.classical_branch = RamoZero()
            self.gamma = nn.Parameter(torch.tensor(-30.0), requires_grad=False)  # alpha = sigmoid(-30) ~ 1e-13
        if self.tipo == "concat":
            self.head = nn.Linear(64, 2)
            self.gamma = nn.Parameter(torch.tensor(0.0), requires_grad=False)  # only for the influence report
        self.n_params_q = sum(p.numel() for p in self.qlayer.parameters())

    def _raw(self, feat):
        z = self.reduce(feat)
        if hasattr(self, "norm"):      # non-saturated input: normalized z (unit std) and a soft tanh
            return self.qlayer(torch.pi * torch.tanh(self.norm(z) / 1.5))
        return self.qlayer(torch.tanh(z) * np.pi)

    def forward(self, x, modo="real", gerador=None):
        if self.tipo != "concat":
            return super().forward(x, modo=modo, gerador=gerador)
        feat = self.backbone(x); raw = self._raw(feat)
        if modo == "const":
            raw = raw.mean(0, keepdim=True).detach().expand_as(raw)
        elif modo == "ruido":
            mu, sd = raw.mean(0, keepdim=True).detach(), raw.std(0, keepdim=True).detach()
            raw = torch.randn(raw.shape, generator=gerador) * sd + mu
        elif modo == "embaralhado":
            raw = raw[torch.randperm(raw.shape[0], generator=gerador)]
        return self.head(torch.cat([self.classical_branch(feat), self.quantum_proj(raw)], dim=1))


def construtor(variante, spsa_seed, dropout=0.3):
    return ModeloNovo(variante, spsa_seed, dropout=dropout)
