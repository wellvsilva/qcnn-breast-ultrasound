# -*- coding: utf-8 -*-
"""
Library for the QCNN v2 experiment (controlled evaluation of hybrid classical-quantum
classifiers on breast ultrasound images, BreastMNIST).

Changes with respect to the originally submitted protocol:
  1. Baseline with an EQUIVALENT ARCHITECTURE: ViT-tiny + 192->32->2 without QCNN ("mlp").
  2. Classical control in place of the circuit: 192->6 -> MLP 6->3->1 (25 parameters, like the QCNN)
     -> same fusion ("q_classico").
  3. Quantum branch trained ALONE, without the classical branch ("q_only"), instead of post-training removal.
  4. Three separate, fixed sources of randomness: initialization seed (weights, batch order,
     data augmentation), SPSA seed and TTA seed.
  5. Per-sample probabilities saved (npz) for bootstrap, McNemar and auditing.
  6. Metrics with TTA + validation threshold (original protocol) AND without TTA with threshold 0.5
     (deterministic).
Positive class = malignant (label 0 in BreastMNIST), as in the original article.
"""
import json, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import timm
from medmnist import BreastMNIST
from sklearn.metrics import (accuracy_score, roc_auc_score, recall_score, precision_score,
                             f1_score, confusion_matrix)
from qiskit.circuit import QuantumCircuit, Parameter
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms.gradients import SPSAEstimatorGradient
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector

DEVICE = "cpu"  # MPS hung during long training runs on this machine (decision already recorded in the project)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
MODELOS = ["classico", "mlp", "hibrido", "q_classico", "q_only"]


# ----------------------------------------------------------------------------- data
def preprocess(images):
    x = torch.from_numpy(images).float().unsqueeze(1) / 255.0
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    x = x.repeat(1, 3, 1, 1)
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def augment(x, rng):
    """Horizontal flip (50%) + rotation in [-15, 15] degrees. `rng` is a np.random.RandomState."""
    out = x.clone()
    for i in range(out.shape[0]):
        if rng.rand() < 0.5:
            out[i] = torch.flip(out[i], dims=[-1])
        angle = float(rng.uniform(-15, 15))
        out[i] = TF.rotate(out[i].unsqueeze(0), angle).squeeze(0)
    return out


def carregar_dados():
    tr = BreastMNIST(split="train", download=True, size=224)
    va = BreastMNIST(split="val", download=True, size=224)
    te = BreastMNIST(split="test", download=True, size=224)
    d = dict(Xtr=tr.imgs, ytr=tr.labels.ravel(), Xval=va.imgs, yval=va.labels.ravel(),
             Xte=te.imgs, yte=te.labels.ravel())
    return d


def contagem_classes(d):
    """Exact counts per split (requested by a reviewer). Label 0 = malignant, 1 = normal/benign."""
    out = {}
    for nome, y in [("treino", d["ytr"]), ("validacao", d["yval"]), ("teste", d["yte"])]:
        out[nome] = dict(n=int(len(y)), maligno=int((y == 0).sum()), normal_benigno=int((y == 1).sum()),
                         prop_maligno=float((y == 0).mean()))
    return out


# ----------------------------------------------------------------------------- circuit
def conv_block(qc, p, i, j):
    qc.ry(p[0], i); qc.ry(p[1], j); qc.cx(i, j); qc.ry(p[2], i); qc.ry(p[3], j); qc.cx(j, i)


def pool_block(qc, theta, source, sink):
    qc.cry(theta, source, sink)


def build_qcnn_circuit(n_qubits=6):
    inp = [Parameter(f"x{k}") for k in range(n_qubits)]
    w = []
    qc = QuantumCircuit(n_qubits)
    for k in range(n_qubits):
        qc.ry(inp[k], k)
    active, stage = list(range(n_qubits)), 0
    while len(active) > 1:
        half, nxt = len(active) // 2, []
        for i in range(half):
            a, b = active[i], active[half + i]
            wc = [Parameter(f"wc{stage}_{i}_{k}") for k in range(4)]
            w.extend(wc); conv_block(qc, wc, a, b)
            wp = Parameter(f"wp{stage}_{i}"); w.append(wp); pool_block(qc, wp, b, a)
            nxt.append(a)
        if len(active) % 2 == 1:
            nxt.append(active[-1])
        active, stage = nxt, stage + 1
    return qc, inp, w, active[0]


def make_qcnn_layer(n_qubits, spsa_seed):
    qc, inp, w, leitura = build_qcnn_circuit(n_qubits)
    obs = SparsePauliOp(("I" * (n_qubits - 1 - leitura)) + "Z" + ("I" * leitura))
    est = StatevectorEstimator()
    grad = SPSAEstimatorGradient(est, epsilon=0.01, seed=spsa_seed)  # FIXED seed (raised in peer review)
    qnn = EstimatorQNN(circuit=qc, input_params=inp, weight_params=w, observables=obs,
                       input_gradients=True, estimator=est, gradient=grad,
                       default_precision=0.0)  # exact: the default 1/64 injects Gaussian noise into each <Z>
    return TorchConnector(qnn), len(w)


# ----------------------------------------------------------------------------- model
class Modelo(nn.Module):
    """variante (variant): classico | mlp | hibrido | q_classico | q_only (see the module docstring)."""

    def __init__(self, variante, spsa_seed, blocos_descongelados=3, n_qubits=6, dropout=0.3, fused_dim=32):
        super().__init__()
        self.variante = variante
        self.backbone = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=0, drop_rate=dropout)
        nomes = [f"blocks.{11 - k}." for k in range(blocos_descongelados)]
        for n, p in self.backbone.named_parameters():
            p.requires_grad = any(b in n for b in nomes) or ("norm." in n)
        fd = self.backbone.num_features  # 192
        if variante == "classico":
            self.head = nn.Linear(fd, 2)
        elif variante == "mlp":
            self.classical_branch = nn.Sequential(nn.Linear(fd, fused_dim), nn.ReLU(), nn.Dropout(dropout))
            self.head = nn.Linear(fused_dim, 2)
        else:
            if variante in ("hibrido", "q_only"):
                self.reduce = nn.Linear(fd, n_qubits)
                self.qlayer, self.n_params_q = make_qcnn_layer(n_qubits, spsa_seed)
            elif variante == "q_classico":
                self.reduce = nn.Linear(fd, n_qubits)
                self.qlayer = nn.Sequential(nn.Linear(n_qubits, 3), nn.Tanh(), nn.Linear(3, 1))  # 25 parameters
                self.n_params_q = sum(p.numel() for p in self.qlayer.parameters())
            self.quantum_proj = nn.Linear(1, fused_dim)
            if variante != "q_only":
                self.classical_branch = nn.Sequential(nn.Linear(fd, fused_dim), nn.ReLU(), nn.Dropout(dropout))
                self.gamma = nn.Parameter(torch.tensor(0.0))
            self.head = nn.Linear(fused_dim, 2)

    def _raw(self, feat):
        q_in = torch.tanh(self.reduce(feat)) * np.pi
        raw = self.qlayer(q_in)
        return raw.unsqueeze(-1) if raw.dim() == 1 else raw

    def forward(self, x, modo="real", gerador=None):
        """modo (mode; only for hibrido/q_classico, post-training controls): real | const | ruido (noise) | embaralhado (shuffled)."""
        feat = self.backbone(x)
        v = self.variante
        if v == "classico":
            return self.head(feat)
        if v == "mlp":
            return self.head(self.classical_branch(feat))
        raw = self._raw(feat)
        if modo == "const":
            raw = torch.full_like(raw, float(raw.mean().detach()))
        elif modo == "ruido":
            raw = torch.randn(raw.shape, generator=gerador) * raw.std().detach() + raw.mean().detach()
        elif modo == "embaralhado":
            perm = torch.randperm(raw.shape[0], generator=gerador)
            raw = raw[perm]
        qout = self.quantum_proj(raw)
        if v == "q_only":
            return self.head(qout)
        alpha = torch.sigmoid(self.gamma)
        return self.head(alpha * self.classical_branch(feat) + (1 - alpha) * qout)


# ----------------------------------------------------------------------------- seeds
def fixar_sementes(seed):
    from qiskit_algorithms.utils import algorithm_globals  # initializes the circuit weights (TorchConnector)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    algorithm_globals.random_seed = seed


# ----------------------------------------------------------------------------- training
def treinar(variante, d, init_seed, spsa_seed, n_epochs=150, lr_head=1e-3, lr_backbone=1e-4, lr_q=5e-3,
            wd=1e-3, dropout=0.3, paciencia=10, batch=32, log=print, construtor=None):
    fixar_sementes(init_seed)
    Xtr, Xval = preprocess(d["Xtr"]), preprocess(d["Xval"])
    ytr = torch.tensor(d["ytr"], dtype=torch.long)
    n_mal, n_norm = (d["ytr"] == 0).sum(), (d["ytr"] == 1).sum()
    peso = torch.tensor([len(ytr) / (2 * n_mal), len(ytr) / (2 * n_norm)], dtype=torch.float32)
    m = (construtor or Modelo)(variante, spsa_seed, dropout=dropout).to(DEVICE)
    p_bb = [p for n, p in m.named_parameters() if "backbone" in n and p.requires_grad]
    p_q = list(m.qlayer.parameters()) if hasattr(m, "qlayer") else []
    ids = {id(p) for p in p_bb} | {id(p) for p in p_q}
    p_out = [p for p in m.parameters() if p.requires_grad and id(p) not in ids]
    grupos = [{"params": p_bb, "lr": lr_backbone}, {"params": p_out, "lr": lr_head}]
    if p_q:
        grupos.append({"params": p_q, "lr": lr_q})
    opt = torch.optim.Adam(grupos, weight_decay=wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=22, gamma=0.5)  # fixed: does not depend on the epoch cap
    loss_fn = nn.CrossEntropyLoss(weight=peso)
    rng_aug = np.random.RandomState(init_seed)  # batch order via torch.manual_seed, augmentation via rng_aug
    hist, hist_loss, melhor, estado, ep_melhor, t0 = [], [], -1.0, None, -1, time.time()
    for ep in range(n_epochs):
        m.train()
        perm = torch.randperm(len(ytr)); soma = 0.0
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            opt.zero_grad()
            loss = loss_fn(m(augment(Xtr[idx], rng_aug)), ytr[idx])
            loss.backward(); opt.step(); soma += float(loss) * len(idx)
        hist_loss.append(soma / len(ytr))
        sched.step()
        m.eval()
        with torch.no_grad():
            pv = torch.softmax(m(Xval), 1)[:, 1].numpy()
        hist.append(roc_auc_score(d["yval"], pv))
        suav = float(np.mean(hist[-3:]))
        if suav > melhor + 1e-4:
            melhor, ep_melhor = suav, ep
            estado = {k: v.clone() for k, v in m.state_dict().items()}
        log(f"  [{variante} seed={init_seed}] ep {ep:3d} | train loss {hist_loss[-1]:.4f} | val AUC {hist[-1]:.3f} "
            f"(smoothed {suav:.3f}) | best ep {ep_melhor} | {time.time() - t0:.0f}s")
        if ep - ep_melhor >= paciencia:
            break
    m.load_state_dict(estado)
    return m, dict(tempo_s=time.time() - t0, epoca_melhor=ep_melhor, epocas_rodadas=ep + 1, auc_val_suav=melhor,
                   parou_por_early_stopping=bool(ep - ep_melhor >= paciencia), hist_auc_val=hist, hist_perda_treino=hist_loss)


# ----------------------------------------------------------------------------- evaluation
def metricas(y, proba, limiar):
    pred = (proba >= limiar).astype(int)  # proba = P(normal); class 0 (malignant) is the positive class
    tn = np.sum((y != 0) & (pred != 0)); fp = np.sum((y != 0) & (pred == 0))
    return dict(acc=float(accuracy_score(y, pred)), auc=float(roc_auc_score(y, proba)),
                sens=float(recall_score(y, pred, pos_label=0)), spec=float(tn / (tn + fp)),
                prec=float(precision_score(y, pred, pos_label=0, zero_division=0)),
                f1=float(f1_score(y, pred, pos_label=0, zero_division=0)),
                matriz=confusion_matrix(y, pred, labels=[0, 1]).tolist(), limiar=float(limiar))


@torch.no_grad()
def proba_tta(m, X_raw, tta_seed, n_views=8, modo="real"):
    m.eval()
    rng = np.random.RandomState(tta_seed)
    gen = torch.Generator().manual_seed(tta_seed)
    x0 = preprocess(X_raw)
    ps = [torch.softmax(m(x0, modo=modo, gerador=gen), 1)[:, 1].numpy()]
    for _ in range(n_views - 1):
        ps.append(torch.softmax(m(augment(x0, rng), modo=modo, gerador=gen), 1)[:, 1].numpy())
    return np.mean(ps, 0)


def limiar_val(m, d, tta_seed):
    p = proba_tta(m, d["Xval"], tta_seed)
    cands = np.arange(0.15, 0.85, 0.02)
    f1s = [f1_score(d["yval"], (p >= c).astype(int), pos_label=0, zero_division=0) for c in cands]
    return float(cands[int(np.argmax(f1s))])


def avaliar(m, d, tta_seed):
    """Returns metrics (a) with TTA + validation threshold and (b) without TTA, threshold 0.5, and the probabilities."""
    lim = limiar_val(m, d, tta_seed)
    p_tta = proba_tta(m, d["Xte"], tta_seed)
    p_det = proba_tta(m, d["Xte"], tta_seed, n_views=1)
    return dict(tta=metricas(d["yte"], p_tta, lim), det=metricas(d["yte"], p_det, 0.5)), p_tta, p_det


@torch.no_grad()
def controles_ramo_quantico(m, d, seed):
    """Only hibrido/q_classico (and pl_*/c_* variants). Replaces the branch output by: a constant, noise,
    or values shuffled across samples. Returns metrics without TTA (threshold 0.5) and statistics
    on the influence of the branch."""
    m.eval()
    x = preprocess(d["Xte"])
    gen = lambda: torch.Generator().manual_seed(seed)
    out = {}
    for modo in ["real", "const", "ruido", "embaralhado"]:
        p = torch.softmax(m(x, modo=modo, gerador=gen()), 1)[:, 1].numpy()
        out[modo] = metricas(d["yte"], p, 0.5)
        out[modo]["proba"] = p.tolist()
    feat = m.backbone(x)
    raw = m._raw(feat)
    alpha = float(torch.sigmoid(m.gamma))
    cl = alpha * m.classical_branch(feat)
    q = (1 - alpha) * m.quantum_proj(raw)
    out["influencia"] = dict(
        alpha=alpha, gamma=float(m.gamma), raw_min=float(raw.min()), raw_max=float(raw.max()),
        raw_std=float(raw.std()), razao_norma_q_sobre_c=float(q.norm(dim=1).mean() / cl.norm(dim=1).mean()),
        dif_proba_real_const=float(np.abs(np.array(out["real"]["proba"]) - np.array(out["const"]["proba"])).mean()),
        dif_proba_real_embaralhado=float(np.abs(np.array(out["real"]["proba"]) - np.array(out["embaralhado"]["proba"])).mean()),
        mudanca_classe_const=float(np.mean((np.array(out["real"]["proba"]) >= .5) != (np.array(out["const"]["proba"]) >= .5))),
        mudanca_classe_embaralhado=float(np.mean((np.array(out["real"]["proba"]) >= .5) != (np.array(out["embaralhado"]["proba"]) >= .5))))
    for k in ["real", "const", "ruido", "embaralhado"]:
        out[k].pop("proba")
    return out


# ----------------------------------------------------------------------------- running one round
def rodar(variante, seed, d, pasta, n_epochs=150, log=print, construtor=None):
    """Trains + evaluates one (variante, seed). Resumable: skips if the JSON already exists.
    init_seed = seed; spsa_seed = seed+1000; tta_seed = seed+2000 (separate, fixed sources)."""
    os.makedirs(pasta, exist_ok=True)
    jpath = os.path.join(pasta, f"{variante}_seed{seed}.json")
    if os.path.exists(jpath):
        return json.load(open(jpath))
    m, info = treinar(variante, d, seed, seed + 1000, n_epochs=n_epochs, log=log, construtor=construtor)
    res, p_tta, p_det = avaliar(m, d, seed + 2000)
    res.update(variante=variante, seed=seed, spsa_seed=seed + 1000, tta_seed=seed + 2000, **info)
    if variante in ("hibrido", "q_classico") or variante.startswith(("pl_", "c_")):
        res["controles"] = controles_ramo_quantico(m, d, seed + 3000)
    np.savez_compressed(os.path.join(pasta, f"{variante}_seed{seed}_probas.npz"), tta=p_tta, det=p_det, y=d["yte"])
    torch.save(m.state_dict(), os.path.join(pasta, f"{variante}_seed{seed}.pt"))
    json.dump(res, open(jpath, "w"), indent=1)
    log(f"{variante:10s} seed={seed:5d} acc={res['tta']['acc']:.3f} auc={res['tta']['auc']:.3f} "
        f"sens={res['tta']['sens']:.3f} f1={res['tta']['f1']:.3f} | det acc={res['det']['acc']:.3f} "
        f"({info['tempo_s']:.0f}s, ep.{info['epoca_melhor']})")
    return res
