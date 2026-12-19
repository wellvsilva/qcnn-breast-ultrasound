# -*- coding: utf-8 -*-
"""
Secondary study: quantum kernel and quantum reservoir AGAINST classical equivalents.
Frozen ViT-tiny backbone (no fine-tuning, no augmentation, no TTA): its own protocol, stated in the text,
NOT directly comparable with the main battery. Same features (192 -> PCA 6 -> pi*tanh) for all models.
  quantum kernel (fidelity, exact simulation) x classical RBF kernel, both in an SVM (C and width chosen on validation)
  quantum reservoir (fixed random circuit, <Z_i>, <Z_iZ_j>) x classical reservoir (random tanh), logistic readout
Hyperparameter selection on validation only (AUC); decision threshold on validation only (F1 of the malignant class,
grid 0.15 to 0.83).
Models: k_quantico, k_rbf, r_quantico, r_classico. Seeds {42,123,2024,7,55,11,77,314,999,1234}.
"""
import json, os, sys, itertools, numpy as np, torch, pennylane as qml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
import qcnn_lib as L

SEEDS = [42, 123, 2024, 7, 55, 11, 77, 314, 999, 1234]
N = 6
CACHE = "features_vit_congelado.npz"


def extrair_features(d):
    """192-d features of the pretrained, frozen ViT-tiny (deterministic). Computed once and cached."""
    if os.path.exists(CACHE):
        z = np.load(CACHE); return {k: z[k] for k in z.files}
    import timm
    torch.set_num_threads(2)
    m = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=0).eval()
    out = {}
    with torch.no_grad():
        for k in ("tr", "val", "te"):
            X = d["X" + k]
            out["F" + k] = np.concatenate([m(L.preprocess(X[i:i + 32])).numpy() for i in range(0, len(X), 32)])
    np.savez(CACHE, **out); return out


def reduzir(Ftr, Fval, Fte):
    """Standardizes and applies PCA to 6 components using the training set only; maps to [-pi, pi] by pi*tanh(z/std)."""
    sc = StandardScaler().fit(Ftr); pca = PCA(N, random_state=0).fit(sc.transform(Ftr))
    zt = pca.transform(sc.transform(Ftr)); dp = zt.std(0)
    f = lambda F: np.pi * np.tanh(pca.transform(sc.transform(F)) / dp)
    return f(Ftr), f(Fval), f(Fte)


# ------------------------------------------------------------------ quantum models
def _mapa(x, s, camadas=2):
    for _ in range(camadas):
        for k in range(N):
            qml.RY(s * x[:, k], wires=k); qml.RZ(s * x[:, k], wires=k)
        for k in range(N):
            a, b = k, (k + 1) % N
            qml.IsingZZ(s * s * x[:, a] * x[:, b], wires=[a, b])

_dev = qml.device("default.qubit", wires=N)

@qml.qnode(_dev, interface="torch")
def _estado(x, s):
    _mapa(x, s); return qml.state()


def estados(X, s):
    out = []
    for i in range(0, len(X), 128):
        out.append(_estado(torch.tensor(X[i:i + 128], dtype=torch.float64), s).detach().numpy())
    return np.concatenate(out)


def kernel_fidelidade(Pa, Pb):
    return np.abs(Pa @ Pb.conj().T) ** 2


def _angulos(seed, camadas=3):
    return np.random.RandomState(seed).uniform(-np.pi, np.pi, size=(camadas, N, 3))

@qml.qnode(_dev, interface="torch")
def _reserv(x, ang):
    for k in range(N):
        qml.RY(x[:, k], wires=k)
    for c in range(ang.shape[0]):
        for k in range(N):
            qml.RX(ang[c, k, 0], wires=k); qml.RY(ang[c, k, 1], wires=k); qml.RZ(ang[c, k, 2], wires=k)
        for k in range(N):
            qml.CZ(wires=[k, (k + 1) % N])
    return ([qml.expval(qml.PauliZ(i)) for i in range(N)] +
            [qml.expval(qml.PauliZ(a) @ qml.PauliZ(b)) for a, b in itertools.combinations(range(N), 2)])


def feat_reservatorio_quantico(X, seed):
    ang = torch.tensor(_angulos(seed), dtype=torch.float64); out = []
    for i in range(0, len(X), 128):
        r = _reserv(torch.tensor(X[i:i + 128], dtype=torch.float64), ang)
        out.append(torch.stack(list(r), dim=-1).detach().numpy())
    return np.concatenate(out)


def feat_reservatorio_classico(X, seed, n_feat=21):
    rs = np.random.RandomState(seed); W = rs.randn(N, n_feat); b = rs.uniform(-np.pi, np.pi, n_feat)
    return np.tanh(X @ W + b)


# ------------------------------------------------------------------ selection and evaluation
def _escolher_limiar(yval, pval):
    cands = np.arange(0.15, 0.85, 0.02)
    f1s = [f1_score(yval, (pval >= c).astype(int), pos_label=0, zero_division=0) for c in cands]
    return float(cands[int(np.argmax(f1s))])


def _relatorio(d, pval, pte):
    lim = _escolher_limiar(d["yval"], pval)
    return dict(val_lim=L.metricas(d["yte"], pte, lim), det=L.metricas(d["yte"], pte, 0.5),
                auc_val=float(roc_auc_score(d["yval"], pval)), proba_te=pte.tolist())


def rodar_kernel(nome, seed, d, Z):
    ztr, zval, zte = Z; melhor = None
    if nome == "k_quantico":
        grade = [(s, C) for s in (0.25, 0.5, 1.0) for C in (0.1, 1.0, 10.0)]
        P = {s: (estados(ztr, s), estados(zval, s), estados(zte, s)) for s in (0.25, 0.5, 1.0)}
        K = lambda s, a, b: kernel_fidelidade(P[s][a], P[s][b])
    else:
        grade = [(g, C) for g in (0.02, 0.1, 0.5) for C in (0.1, 1.0, 10.0)]
        zs = {0: ztr, 1: zval, 2: zte}
        K = lambda g, a, b: np.exp(-g * ((zs[a][:, None, :] - zs[b][None, :, :]) ** 2).sum(-1))
    for h, C in grade:
        svm = SVC(kernel="precomputed", C=C, class_weight="balanced", probability=True, random_state=seed)
        svm.fit(K(h, 0, 0), d["ytr"]); pval = svm.predict_proba(K(h, 1, 0))[:, 1]
        a = roc_auc_score(d["yval"], pval)
        if melhor is None or a > melhor[0]:
            melhor = (a, h, C, svm, pval)
    a, h, C, svm, pval = melhor
    r = _relatorio(d, pval, svm.predict_proba(K(h, 2, 0))[:, 1]); r.update(hiper=dict(largura=h, C=C)); return r


def rodar_reservatorio(nome, seed, d, Z):
    ztr, zval, zte = Z
    f = feat_reservatorio_quantico if nome == "r_quantico" else feat_reservatorio_classico
    Ftr, Fval, Fte = f(ztr, seed), f(zval, seed), f(zte, seed)
    sc = StandardScaler().fit(Ftr); melhor = None
    for C in (0.01, 0.1, 1.0, 10.0):
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(sc.transform(Ftr), d["ytr"])
        pval = lr.predict_proba(sc.transform(Fval))[:, 1]; a = roc_auc_score(d["yval"], pval)
        if melhor is None or a > melhor[0]:
            melhor = (a, C, lr, pval)
    a, C, lr, pval = melhor
    r = _relatorio(d, pval, lr.predict_proba(sc.transform(Fte))[:, 1]); r.update(hiper=dict(C=C)); return r


def main(modelos=("k_quantico", "k_rbf", "r_quantico", "r_classico"), seeds=SEEDS, pasta="resultados_kernel"):
    os.makedirs(pasta, exist_ok=True); d = L.carregar_dados(); F = extrair_features(d)
    Z = reduzir(F["Ftr"], F["Fval"], F["Fte"])
    for seed in seeds:
        for nome in modelos:
            arq = f"{pasta}/{nome}_seed{seed}.json"
            if os.path.exists(arq): continue
            r = (rodar_kernel if nome.startswith("k_") else rodar_reservatorio)(nome, seed, d, Z)
            json.dump(r, open(arq, "w"))
            m = r["val_lim"]; print(f"{nome} seed={seed} acc={m['acc']:.3f} auc={m['auc']:.3f} sens={m['sens']:.3f} f1={m['f1']:.3f} | det acc={r['det']['acc']:.3f} | {r['hiper']}", flush=True)


if __name__ == "__main__":
    main()
