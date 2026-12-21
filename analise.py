# -*- coding: utf-8 -*-
"""
Analysis and figures for the QCNN v2 paper. Reads resultados/ (partial or complete) and writes, to figuras_<lang>/ and tabelas/:
  fig01 training and validation curves | fig02 convergence (early stopping) | fig03 per-seed test results (TTA)
  fig04 per-seed test results (no TTA, deterministic) | fig05 test error rates with bootstrap CIs
  fig06 paired differences between models | fig07 influence of the quantum branch | fig08 ROC curves
  fig09 confusion matrices | fig10 train x validation x test (generalization)
  tables: summary, per seed, paired tests (exact Wilcoxon, t and bootstrap CIs, Holm), per-seed McNemar.
Usage: python3 analise.py [--lang pt|en]. Graphical standard: Springer (no in-figure title, Arial/Helvetica 8 pt,
84 mm or 174 mm width, vector PDF + 300 dpi PNG). Validated colors (dataviz skill), with marker and
line style as secondary encoding (the colorblind separation falls in the warning band).
"""
import argparse, glob, itertools, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy import stats
from sklearn.metrics import roc_curve

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--lang", default="pt", choices=["pt", "en"]); ap.add_argument("--pasta", default="resultados")
A = ap.parse_args(); LANG = A.lang

MODELOS = ["classico", "mlp", "q_classico", "hibrido", "q_only"]  # core models; the pl_*/c_* variants are handled in analise_variacoes.py
COR = dict(classico="#2a78d6", mlp="#eb6834", q_classico="#1baf7a", hibrido="#e87ba4", q_only="#6250d6")
MARC = dict(classico="o", mlp="s", q_classico="^", hibrido="D", q_only="v")
ESTILO = dict(classico="-", mlp="--", q_classico="-.", hibrido=":", q_only=(0, (5, 1, 1, 1)))
T = {
 "classico": ("ViT+linear", "ViT+linear"),
 "mlp": ("ViT+MLP", "ViT+MLP"),
 "q_classico": ("ViT+mini-rede", "ViT+mini-network"),
 "hibrido": ("ViT+QCNN (SPSA)", "ViT+QCNN (SPSA)"),
 "q_only": ("ViT+QCNN isolada", "ViT+QCNN alone"),
 "curto": {"classico": ("ViT+linear", "ViT+linear"), "mlp": ("ViT+MLP", "ViT+MLP"), "q_classico": ("ViT+mini-rede", "ViT+mini-network"),
           "hibrido": ("ViT+QCNN (SPSA)", "ViT+QCNN (SPSA)"), "q_only": ("ViT+QCNN isolada", "ViT+QCNN alone")},
 "epoca": ("Época", "Epoch"), "perda": ("Perda de treino (ponderada)", "Training loss (weighted)"),
 "aucval": ("AUC de validação (suavizada)", "Validation AUC (smoothed)"), "melhor": ("Melhor época", "Best epoch"),
 "acc": ("Acurácia", "Accuracy"), "auc": ("AUC", "AUC"), "sens": ("Sensibilidade (maligno)", "Sensitivity (malignant)"),
 "f1": ("F1 (maligno)", "F1 (malignant)"), "erro": ("Taxa de erro", "Error rate"),
 "fnr": ("Falso negativo", "False negative"), "fpr": ("Falso positivo", "False positive"),
 "dif": ("Diferença pareada por seed (primeiro − segundo)", "Paired per-seed difference (first − second)"),
 "std_z": ("Desvio-padrão de ⟨Z⟩ no teste", "Std. dev. of ⟨Z⟩ on test set"),
 "mud_c": ("Mudança de classe, ⟨Z⟩ constante", "Class change, constant ⟨Z⟩"),
 "mud_e": ("Mudança de classe, ⟨Z⟩ embaralhado", "Class change, shuffled ⟨Z⟩"),
 "alpha": ("Peso de fusão α (clássico)", "Fusion weight α (classical)"),
 "fpr_ax": ("Taxa de falso positivo", "False positive rate"), "tpr_ax": ("Sensibilidade", "Sensitivity"),
 "prev": ("Previsto", "Predicted"), "real": ("Real", "True"), "mal": ("Maligno", "Malignant"), "nor": ("Normal/benigno", "Normal/benign"),
 "val": ("Validação", "Validation"), "teste": ("Teste", "Test"), "tta": ("com TTA", "with TTA"), "det": ("sem TTA", "without TTA"),
 "gap": ("AUC de validação − AUC de teste", "Validation AUC − test AUC"), "n": ("seeds", "seeds"),
}
def t(k, sub=None):
    v = T[k] if sub is None else T[k][sub]
    return v[0 if LANG == "pt" else 1]
def nome(m, curto=False):
    return T["curto"][m][0 if LANG == "pt" else 1] if curto else T[m][0 if LANG == "pt" else 1]

import locale
if LANG == "pt":
    try: locale.setlocale(locale.LC_NUMERIC, "pt_BR.UTF-8"); matplotlib.rcParams["axes.formatter.use_locale"] = True
    except locale.Error: pass
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.2, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.5, "axes.axisbelow": True})
W1, W2 = 84 / 25.4, 119 / 25.4
OUTF, OUTT = f"figuras_{LANG}", "tabelas"
os.makedirs(OUTF, exist_ok=True); os.makedirs(OUTT, exist_ok=True)

# ------------------------------------------------------------------ data
R, P = {}, {}
for m in MODELOS:
    for p in sorted(glob.glob(f"{A.pasta}/{m}_seed*.json")):
        r = json.load(open(p)); R[(m, r["seed"])] = r
        z = np.load(p.replace(".json", "_probas.npz")); P[(m, r["seed"])] = z
MOD = [m for m in MODELOS if any(k[0] == m for k in R)]
SEEDS = {m: sorted(s for (mm, s) in R if mm == m) for m in MOD}
if not R:
    raise SystemExit("no results yet")
Y = next(iter(P.values()))["y"]
# RIGOR: all models are compared on the SAME seeds (intersection). Models with missing seeds limit the analysis.
ESPERADAS = [42, 123, 2024, 7, 55, 11, 77, 314, 999, 1234]
comuns = sorted(set.intersection(*[set(SEEDS[m]) for m in MOD]))
with open("tabelas/STATUS.txt", "w") as _f:
    _f.write("Expected seeds: %s\n" % ESPERADAS)
    for m in MOD: _f.write(f"{m}: {len(SEEDS[m])}/{len(ESPERADAS)} seeds {SEEDS[m]}\n")
    _f.write(f"\nSeeds used in the comparisons (common to all): {comuns}\n")
    _f.write("COMPLETE ANALYSIS\n" if len(comuns) == len(ESPERADAS) else "PARTIAL ANALYSIS: do not use in the paper text\n")
for m in MOD: SEEDS[m] = comuns
if not comuns:
    raise SystemExit("no seed is complete for all models yet; see tabelas/STATUS.txt")
print(open("tabelas/STATUS.txt").read())

def vals(m, met, prot="tta"):
    return np.array([R[(m, s)][prot][met] for s in SEEDS[m]])
def ic_t(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return (np.nan, np.nan)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return (x.mean() - h, x.mean() + h)
def salvar(fig, nome_):
    fig.savefig(f"{OUTF}/{nome_}.pdf", bbox_inches="tight"); fig.savefig(f"{OUTF}/{nome_}.png", dpi=300, bbox_inches="tight"); plt.close(fig)
def legenda(fig, ms, y=1.02, ncol=None):
    hs = [plt.Line2D([], [], color=COR[m], marker=MARC[m], ls=ESTILO[m], ms=4) for m in ms]
    fig.legend(hs, [nome(m) for m in ms], loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol or min(3, len(ms)), frameon=False)
def painel(ax, letra): ax.text(-0.02, 1.04, f"({letra})", transform=ax.transAxes, fontweight="bold", fontsize=8, va="bottom", ha="right")

# ------------------------------------------------------------------ fig01 curves
def fig_curvas():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5))
    for ax, chave, yl, letra in [(axs[0], "hist_perda_treino", t("perda"), "a"), (axs[1], "hist_auc_val", t("aucval"), "b")]:
        for m in MOD:
            H = [R[(m, s)][chave] for s in SEEDS[m]]; L = max(len(h) for h in H)
            M = np.full((len(H), L), np.nan)
            for i, h in enumerate(H): M[i, :len(h)] = h
            mu, n_ = np.nanmean(M, 0), (~np.isnan(M)).sum(0); sd = np.nanstd(M, 0)
            ok = n_ >= max(1, len(H) // 2); x = np.arange(L)
            ax.plot(x[ok], mu[ok], color=COR[m], ls=ESTILO[m], marker=MARC[m], markevery=max(1, L // 8), ms=3)
            ax.fill_between(x[ok], (mu - sd)[ok], (mu + sd)[ok], color=COR[m], alpha=0.12, lw=0)
        ax.set_xlabel(t("epoca")); ax.set_ylabel(yl); painel(ax, letra)
    legenda(fig, MOD, y=1.0, ncol=3); fig.tight_layout(rect=(0, 0, 1, 0.9)); salvar(fig, "fig01_curvas_treino_validacao")

# ------------------------------------------------------------------ fig02 convergence
def fig_convergencia():
    fig, ax = plt.subplots(figsize=(W2 * 0.8, 2.6)); rng = np.random.RandomState(0)
    for i, m in enumerate(MOD):
        e = np.array([R[(m, s)]["epoca_melhor"] for s in SEEDS[m]]); par = [R[(m, s)]["parou_por_early_stopping"] for s in SEEDS[m]]
        x = i + rng.uniform(-0.12, 0.12, len(e))
        ax.scatter(x, e, color=COR[m], marker=MARC[m], s=14, zorder=3, edgecolor="#fcfcfb", linewidth=0.5)
        ax.hlines(np.median(e), i - 0.25, i + 0.25, color="#0b0b0b", lw=1)
    ax.set_xticks(range(len(MOD))); ax.set_xticklabels([nome(m, True) for m in MOD], rotation=20, ha="right")
    ax.set_ylabel(t("melhor"))
    fig.tight_layout(); salvar(fig, "fig02_convergencia_early_stopping")

# ------------------------------------------------------------------ fig03/04 per-seed test results
def fig_teste(prot, nome_):
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.4)); rng = np.random.RandomState(1)
    for ax, met, letra in zip(axs.flat, ["acc", "auc", "sens", "f1"], "abcd"):
        ref = np.concatenate([vals(m, met, prot) for m in MOD if m != "q_only"] or [vals(MOD[0], met, prot)])
        ylo, yhi = max(0.0, ref.min() - 0.07), min(1.0, ref.max() + 0.05)
        ax.set_ylim(ylo, yhi)
        for i, m in enumerate(MOD):
            v = vals(m, met, prot); x = i + rng.uniform(-0.14, 0.14, len(v))
            fora = (v < ylo) | (v > yhi)
            ax.scatter(x[~fora], v[~fora], color=COR[m], marker=MARC[m], s=12, zorder=3, edgecolor="#fcfcfb", linewidth=0.4)
            if fora.any():  # outside the axis range: mark at the edge with an arrow and the value
                borda = ylo + 0.012 * (yhi - ylo) if v[fora].mean() < ylo else yhi - 0.012 * (yhi - ylo)
                ax.scatter([i], [borda], color=COR[m], marker=MARC[m], s=14, zorder=3, clip_on=False)
                ax.annotate(("↓ " if borda < (ylo + yhi) / 2 else "↑ ") + (f"{v[fora].mean():.2f}".replace(".", ",") if LANG == "pt" else f"{v[fora].mean():.2f}"), (i, borda), textcoords="offset points",
                            xytext=(0, 7 if borda < (ylo + yhi) / 2 else -11), ha="center", fontsize=8, color="#52514e")
            lo, hi = ic_t(v)
            if ylo <= v.mean() <= yhi:
                ax.errorbar([i + 0.28], [v.mean()], yerr=None if np.isnan(lo) else [[v.mean() - lo], [hi - v.mean()]], color="#0b0b0b", marker="_", ms=7, lw=1, capsize=2, zorder=4)
        ax.set_xticks(range(len(MOD))); ax.set_xticklabels([nome(m, True) for m in MOD], rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(t(met)); painel(ax, letra)
    fig.tight_layout(); salvar(fig, nome_)

# ------------------------------------------------------------------ test-set bootstrap
def correto(m, prot):
    C = []
    for s in SEEDS[m]:
        pr = P[(m, s)][prot]; lim = R[(m, s)][prot]["limiar"]; C.append(((pr >= lim).astype(int)))
    return np.array(C)  # 0/1 predictions (0 = malignant), seeds x samples
def boot_taxas(m, prot, B=5000, seed=0):
    pred = correto(m, prot); rng = np.random.RandomState(seed); i0, i1 = np.where(Y == 0)[0], np.where(Y == 1)[0]
    res = {"erro": [], "fnr": [], "fpr": []}
    for _ in range(B):
        a, b = rng.choice(i0, len(i0)), rng.choice(i1, len(i1)); idx = np.r_[a, b]
        res["fnr"].append((pred[:, a] != 0).mean()); res["fpr"].append((pred[:, b] != 1).mean())
        res["erro"].append((pred[:, idx] != Y[idx]).mean())
    pont = {"erro": (pred != Y).mean(), "fnr": (pred[:, i0] != 0).mean(), "fpr": (pred[:, i1] != 1).mean()}
    return pont, {k: np.percentile(v, [2.5, 97.5]) for k, v in res.items()}

def fig_erros(prot="tta", nome_="fig05_taxas_de_erro"):
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.9)); tab = []
    for ax, k, letra in zip(axs, ["erro", "fnr", "fpr"], "abc"):
        for i, m in enumerate(MOD):
            pont, ic = boot_taxas(m, prot)
            ax.errorbar([i], [pont[k]], yerr=[[pont[k] - ic[k][0]], [ic[k][1] - pont[k]]], color=COR[m], marker=MARC[m], ms=5, lw=1.2, capsize=2)
            tab.append((m, prot, k, pont[k], ic[k][0], ic[k][1]))
        ax.set_xticks(range(len(MOD))); ax.set_xticklabels([nome(m, True) for m in MOD], rotation=60, ha="right", fontsize=8)
        ax.set_ylabel(t(k)); painel(ax, letra); ax.set_ylim(bottom=0)
    fig.tight_layout(); salvar(fig, nome_)
    with open(f"{OUTT}/taxas_erro_bootstrap_{prot}.csv", "w") as f:
        f.write("modelo,protocolo,taxa,valor,ic95_inf,ic95_sup\n"); [f.write(",".join(map(str, r)) + "\n") for r in tab]

# ------------------------------------------------------------------ paired comparisons
PARES = [("hibrido", "mlp"), ("hibrido", "classico"), ("hibrido", "q_classico"), ("mlp", "classico"), ("q_classico", "mlp")]
def perm_exato(d):
    d = np.asarray(d, float); nz = d[d != 0]; n = len(nz)
    if n == 0: return 1.0
    sinais = np.array(list(itertools.product([-1, 1], repeat=n))); obs = abs(nz.sum()); dist = np.abs((sinais * np.abs(nz)).sum(1))
    return float((dist >= obs - 1e-12).mean())
def pareados(prot):
    linhas = []
    for a, b in PARES:
        if a not in MOD or b not in MOD: continue
        ss = sorted(set(SEEDS[a]) & set(SEEDS[b]))
        for met in ["acc", "auc", "sens", "f1"]:
            d = np.array([R[(a, s)][prot][met] - R[(b, s)][prot][met] for s in ss]); n = len(d)
            p_w = perm_exato(d) if n >= 2 and np.any(d != 0) else np.nan
            lo, hi = ic_t(d)
            rng = np.random.RandomState(2); bs = [rng.choice(d, n).mean() for _ in range(10000)] if n >= 2 else [np.nan, np.nan]
            linhas.append(dict(a=a, b=b, metrica=met, protocolo=prot, n=n, dif_media=d.mean() if n else np.nan, ic_t_inf=lo, ic_t_sup=hi,
                               boot_inf=np.percentile(bs, 2.5), boot_sup=np.percentile(bs, 97.5), p_wilcoxon=p_w, p_min_possivel=2 / 2 ** n if n else np.nan))
    ps = np.array([l["p_wilcoxon"] for l in linhas]); ok = ~np.isnan(ps); adj = np.full(len(ps), np.nan)
    if ok.any():  # Holm
        ord_ = np.argsort(ps[ok]); m_ = ok.sum(); a_ = np.empty(m_); run = 0
        for r_, i_ in enumerate(ord_): run = max(run, (m_ - r_) * ps[ok][i_]); a_[i_] = min(1, run)
        adj[ok] = a_
    for l, a_ in zip(linhas, adj): l["p_holm"] = a_
    return linhas

def fig_pareadas(prot="tta", nome_="fig06_diferencas_pareadas"):
    L = [l for l in pareados(prot)]
    if not L: return
    pares = [p for p in PARES if p[0] in MOD and p[1] in MOD]
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.4), sharey=True)
    for ax, met, letra in zip(axs.flat, ["acc", "auc", "sens", "f1"], "abcd"):
        for j, (a, b) in enumerate(pares):
            l = next(x for x in L if x["a"] == a and x["b"] == b and x["metrica"] == met)
            ss = sorted(set(SEEDS[a]) & set(SEEDS[b])); d = np.array([R[(a, s)][prot][met] - R[(b, s)][prot][met] for s in ss])
            ax.scatter(d, np.full(len(d), j) + np.random.RandomState(3).uniform(-.12, .12, len(d)), s=9, color=COR[a], alpha=.55, zorder=2)
            if not np.isnan(l["ic_t_inf"]):
                ax.errorbar([l["dif_media"]], [j], xerr=[[l["dif_media"] - l["ic_t_inf"]], [l["ic_t_sup"] - l["dif_media"]]], color="#0b0b0b", marker="|", ms=7, lw=1.1, capsize=2, zorder=3)
        ax.axvline(0, color="#52514e", lw=0.8); ax.set_xlabel(t(met)); painel(ax, letra); ax.tick_params(axis="x", labelsize=8)
    for ax in axs[:, 0]: ax.set_yticks(range(len(pares))); ax.set_yticklabels([f"{nome(a, True)} − {nome(b, True)}" for a, b in pares], fontsize=8)
    axs[0, 0].invert_yaxis()
    fig.tight_layout(); salvar(fig, nome_)

# ------------------------------------------------------------------ fig07 quantum branch
def fig_ramo():
    ms = [m for m in ["hibrido", "q_classico"] if m in MOD]
    if not ms: return
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.4)); rng = np.random.RandomState(4)
    for ax, (k, yl, esc), letra in zip(axs.flat, [("raw_std", t("std_z"), "log"), ("mudanca_classe_const", t("mud_c"), "lin"),
                                              ("mudanca_classe_embaralhado", t("mud_e"), "lin"), ("alpha", t("alpha"), "lin")], "abcd"):
        for i, m in enumerate(ms):
            v = np.array([R[(m, s)]["controles"]["influencia"][k] for s in SEEDS[m]])
            ax.scatter(i + rng.uniform(-.12, .12, len(v)), np.maximum(v, 1e-5) if esc == "log" else v, color=COR[m], marker=MARC[m], s=14, zorder=3, edgecolor="#fcfcfb", linewidth=.4)
            ax.hlines(np.median(v), i - .25, i + .25, color="#0b0b0b", lw=1)
        ax.set_yscale("log" if esc == "log" else "linear"); ax.set_xticks(range(len(ms))); ax.set_xticklabels([nome(m, True).replace("ViT+", "ViT+\n", 1) for m in ms], fontsize=8, rotation=0, ha="center")
        ax.set_ylabel(yl, fontsize=8); painel(ax, letra); ax.set_xlim(-.6, len(ms) - .4)
        todos = np.concatenate([[R[(m2, s2)]["controles"]["influencia"][k] for s2 in SEEDS[m2]] for m2 in ms])
        if k == "alpha":
            ax.set_ylim(0, 1); ax.axhline(.5, color="#9a9890", lw=.8, ls=(0, (2, 2)))
        elif k.startswith("mudanca"):
            ax.set_ylim(-0.005, max(0.05, 1.25 * todos.max())); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        else:
            ax.set_ylim(1e-4, 1.5)
    fig.tight_layout(); salvar(fig, "fig07_influencia_ramo_quantico")

# ------------------------------------------------------------------ fig08 ROC
def fig_roc(prot="tta"):
    fig, ax = plt.subplots(figsize=(W1 * 1.3, 2.9)); g = np.linspace(0, 1, 101)
    for m in MOD:
        T_ = []
        for s in SEEDS[m]:
            f, tp, _ = roc_curve(Y == 0, 1 - P[(m, s)][prot]); T_.append(np.interp(g, f, tp))
        T_ = np.array(T_); mu = T_.mean(0)
        ax.plot(g, mu, color=COR[m], ls=ESTILO[m], marker=MARC[m], markevery=15, ms=3, label=nome(m))
        if len(T_) > 1: ax.fill_between(g, mu - T_.std(0), mu + T_.std(0), color=COR[m], alpha=.1, lw=0)
    ax.plot([0, 1], [0, 1], color="#9a9890", lw=.8, ls=(0, (2, 2))); ax.set_xlabel(t("fpr_ax")); ax.set_ylabel(t("tpr_ax"))
    ax.legend(loc="lower right", frameon=False, fontsize=6); ax.set_aspect("equal"); fig.tight_layout(); salvar(fig, "fig08_curvas_roc")

# ------------------------------------------------------------------ fig09 confusion
def fig_confusao(prot="tta"):
    n = len(MOD); fig, axs = plt.subplots(1, n, figsize=(W2, 1.9)); axs = np.atleast_1d(axs)
    for ax, m in zip(axs, MOD):
        M = np.mean([R[(m, s)][prot]["matriz"] for s in SEEDS[m]], 0)
        ax.imshow(M, cmap="Blues", vmin=0, vmax=114); ax.grid(False)
        for i_, j_ in itertools.product(range(2), range(2)):
            ax.text(j_, i_, f"{M[i_, j_]:.1f}", ha="center", va="center", fontsize=7, color="#fff" if M[i_, j_] > 60 else "#0b0b0b")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels([t("mal")[:3] + ".", "N/B"], fontsize=6.5); ax.set_yticklabels([t("mal")[:3] + ".", "N/B"], fontsize=6.5)
        ax.set_xlabel(t("prev"), fontsize=7); ax.set_title(nome(m, True), fontsize=7, pad=3)
        if ax is axs[0]: ax.set_ylabel(t("real"), fontsize=7)
        ax.spines[:].set_visible(False)
    fig.tight_layout(); salvar(fig, "fig09_matrizes_confusao")

# ------------------------------------------------------------------ fig10 train x validation x test
def fig_generalizacao():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5)); rng = np.random.RandomState(5)
    for i, m in enumerate(MOD):
        v = np.array([R[(m, s)]["auc_val_suav"] for s in SEEDS[m]]); te = vals(m, "auc", "det")
        for ax_, y_, off in [(axs[0], v, -.15), (axs[0], te, .15)]:
            ax_.scatter(i + off + rng.uniform(-.05, .05, len(y_)), y_, color=COR[m], marker=MARC[m] if off > 0 else "o", s=12, alpha=1 if off > 0 else .55, zorder=3, edgecolor="#fcfcfb", linewidth=.4)
        axs[1].scatter(i + rng.uniform(-.12, .12, len(v)), v - te, color=COR[m], marker=MARC[m], s=14, zorder=3, edgecolor="#fcfcfb", linewidth=.4)
        axs[1].hlines(np.median(v - te), i - .25, i + .25, color="#0b0b0b", lw=1)
    for ax, letra in zip(axs, "ab"):
        ax.set_xticks(range(len(MOD))); ax.set_xticklabels([nome(m, True) for m in MOD], rotation=30, ha="right", fontsize=6.5); painel(ax, letra)
    axs[0].set_ylabel("AUC"); axs[1].set_ylabel(t("gap")); axs[1].axhline(0, color="#52514e", lw=.8)
    axs[0].text(0.02, 0.04, ("esq.: validação (círculo) · dir.: teste (marcador)" if LANG == "pt" else "left: validation (circle) · right: test (marker)"), transform=axs[0].transAxes, fontsize=6, color="#52514e")
    fig.tight_layout(); salvar(fig, "fig10_treino_validacao_teste")

# ------------------------------------------------------------------ tables
def tabelas():
    with open(f"{OUTT}/por_seed.csv", "w") as f:
        f.write("modelo,seed,protocolo,acc,auc,sens,spec,prec,f1,limiar,epoca_melhor,epocas,parou_es,tempo_s\n")
        for (m, s), r in sorted(R.items()):
            for prot in ["tta", "det"]:
                q = r[prot]; f.write(f"{m},{s},{prot},{q['acc']:.4f},{q['auc']:.4f},{q['sens']:.4f},{q['spec']:.4f},{q['prec']:.4f},{q['f1']:.4f},{q['limiar']:.2f},{r['epoca_melhor']},{r['epocas_rodadas']},{r['parou_por_early_stopping']},{r['tempo_s']:.0f}\n")
    with open(f"{OUTT}/resumo.csv", "w") as f:
        f.write("modelo,protocolo,n,metrica,media,dp,ic95_t_inf,ic95_t_sup,min,max\n")
        for m in MOD:
            for prot in ["tta", "det"]:
                for met in ["acc", "auc", "sens", "spec", "f1"]:
                    v = vals(m, met, prot); lo, hi = ic_t(v)
                    f.write(f"{m},{prot},{len(v)},{met},{v.mean():.4f},{v.std(ddof=1) if len(v) > 1 else float('nan'):.4f},{lo:.4f},{hi:.4f},{v.min():.4f},{v.max():.4f}\n")
    with open(f"{OUTT}/testes_pareados.csv", "w") as f:
        cols = ["a", "b", "metrica", "protocolo", "n", "dif_media", "ic_t_inf", "ic_t_sup", "boot_inf", "boot_sup", "p_wilcoxon", "p_holm", "p_min_possivel"]
        f.write(",".join(cols) + "\n")
        for prot in ["tta", "det"]:
            for l in pareados(prot): f.write(",".join(str(round(l[c], 4)) if isinstance(l[c], float) else str(l[c]) for c in cols) + "\n")
    # Exact McNemar per seed (hybrid vs MLP and hybrid vs classical), predictions without TTA, threshold 0.5
    with open(f"{OUTT}/mcnemar_por_seed.csv", "w") as f:
        f.write("a,b,seed,b01,b10,p_exato\n")
        for a, b in [("hibrido", "mlp"), ("hibrido", "classico")]:
            if a in MOD and b in MOD:
                for s in sorted(set(SEEDS[a]) & set(SEEDS[b])):
                    pa = (P[(a, s)]["det"] >= .5).astype(int) == Y; pb = (P[(b, s)]["det"] >= .5).astype(int) == Y
                    n01, n10 = int((pa & ~pb).sum()), int((~pa & pb).sum()); n = n01 + n10
                    p = 1.0 if n == 0 else min(1, 2 * stats.binom.cdf(min(n01, n10), n, .5)); f.write(f"{a},{b},{s},{n01},{n10},{p:.4f}\n")

if __name__ == "__main__":
    fig_curvas(); fig_convergencia(); fig_teste("tta", "fig03_teste_por_seed_tta"); fig_teste("det", "fig04_teste_por_seed_sem_tta")
    fig_erros("tta", "fig05_taxas_de_erro"); fig_erros("det", "fig05b_taxas_de_erro_sem_tta"); fig_pareadas("tta", "fig06_diferencas_pareadas")
    fig_ramo(); fig_roc(); fig_confusao(); fig_generalizacao(); tabelas()
    print("ok:", {m: len(SEEDS[m]) for m in MOD}, "->", OUTF, "and", OUTT)
