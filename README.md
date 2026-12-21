# Controlled evaluation of hybrid classical-quantum classifiers on breast ultrasound images

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25500237.svg)](https://doi.org/10.5281/zenodo.25500237)


Code, per-seed results and hardware-noise data for the article **"Controlled evaluation of hybrid classical-quantum classifiers on breast
ultrasound images: classical equivalents, seed variance, and sensitivity to quantum hardware noise"**
(authors and DOI: see `CITATION.cff`, to be filled in by the author).

The code is written to be run from this folder. Identifiers in Portuguese (model names such as `classico`, `hibrido`, folder names such as
`resultados`, `ruido`, `tabelas`, JSON keys such as `epoca_melhor`) were kept on purpose: the result files and the frozen-protocol
hashes refer to them. Comments, docstrings and console messages are in English. See `EQUIVALENCE_NOTE.md` for the proof that this version
differs from the code used in the runs only in comments, docstrings and messages.

## 1. Overview of the study

* **Task.** Binary classification of breast ultrasound images (BreastMNIST, 224x224, official split: 546 train / 78 validation /
  156 test; 26.9% malignant in every split). Positive class = malignant (label 0); label 1 = normal or benign.
* **Backbone.** Pretrained ViT-tiny (`timm`, `vit_tiny_patch16_224`, last 3 blocks and the final norm fine-tuned), 192-d features.
* **Quantum module.** A 6-qubit QCNN (RY encoding, convolution blocks of RY-CNOT-RY-CNOT, controlled-RY pooling, 25 trainable
  parameters, readout of `<Z>` on qubit 0), fused with a classical branch by a learned weighted sum `alpha*h_c + (1-alpha)*h_q`,
  `alpha = sigmoid(gamma)`.
* **Question.** Does the quantum module help once the comparison is controlled? The study compares the hybrid network with a plain
  ViT + linear head, an architecture-equivalent ViT + MLP, a classical "mini-network" with the same 25 parameters, the quantum branch
  trained alone, and, in a second battery, 16 variants of the quantum head (exact PennyLane simulation, re-uploading circuits,
  multi-observable readout, different fusions) each paired with a classical surrogate of similar size.
* **Rigor.** All 21 models use one frozen protocol (`protocolo_congelado.json`), 10 seeds, per-sample probabilities saved, paired
  exact sign-flip permutation tests with Holm correction, bootstrap over test images, TTA and non-TTA evaluation.
* **Hardware part.** The trained QCNN of the `hibrido` model was executed on `ibm_kingston` (two jobs on 2026-12-19: main and a
  control without readout mitigation) and compared with classical noise simulations; the measured `<Z>` was propagated through the
  rest of the network to count how many predictions change.
* **Protocol, in brief.** Adam (lr 1e-4 backbone, 1e-3 other layers, 5e-3 quantum module or its surrogate, weight decay 1e-3),
  dropout 0.3, batch 32, class-weighted cross-entropy, `StepLR(22, 0.5)`, augmentation by horizontal flip and rotation in [-15, 15]
  degrees, early stopping on the validation AUC smoothed over 3 epochs (patience 10, cap 150 epochs, best state restored). Two
  evaluations: TTA with 8 views and a threshold chosen on validation only (grid 0.15 to 0.83, step 0.02, F1 of the malignant
  class), and no TTA with threshold 0.5 (deterministic). Randomness: initialization / batch order / augmentation = `seed`; SPSA =
  `seed + 1000`; TTA = `seed + 2000`; post-training controls = `seed + 3000`.

## 2. Folder structure

```
.
|-- qcnn_lib.py            Core library: data, QCNN circuit (Qiskit), model, training, evaluation, post-training controls, run()
|-- qcnn_var.py            Block 1 of variants (PennyLane exact simulation: qcnn / vqc, 1 or 12 readouts) and classical surrogates
|-- qcnn_var2.py           Blocks 2-4: serial, concatenation, other encoding, two circuits, Fourier surrogate (+ discarded "_ns" variants)
|-- qcnn_kernel.py         Secondary exploratory script (quantum kernel / reservoir vs classical); no results of it are part of the article
|-- run_all.py             Runs the main battery (5 models x 10 seeds), resumable
|-- run_var.py             Runs the variant battery (16 models x 10 seeds), resumable
|-- run_sens.py            Sensitivity controls for q_only and pl_serial (configs c1, c2, c3)
|-- analise_todos.py       Summary and paired exact permutation tests for the 21 models (writes tabelas/resumo_todos.csv, pareados_todos.csv)
|-- metricas_novas.py      Extra metrics from the saved probabilities (balanced accuracy, MCC, AP, Brier, ECE, net benefit, churn)
|-- progresso.py           Progress table of the main battery
|-- recuperar_hardware.py  READ-ONLY query of an earlier IBM job (metadata and calibration); submits nothing
|-- protocolo_congelado.json  Frozen protocol (hyperparameters, seeds, split counts, package versions, dataset hashes)
|-- ruido/                 Hardware and noise-simulation pipeline (steps 1-12), inputs and outputs (see section 6)
|-- resultados/            225 JSON results (210 for the 21 models + 15 for the exploratory non-saturated variants) + per-sample probability files (*_probas.npz); checkpoints NOT included
|-- resultados_sensibilidade/  6 sensitivity runs (q_only and pl_serial, configs c1-c3, seed 42): JSON + probas
|-- tabelas/               Summary tables (CSV)
|-- provenance/            Code manifest recorded at the time of the runs (hashes of the original files)
|-- environment_main.txt   pip freeze of the main environment (training, analysis, PennyLane, Qiskit 1.x)
|-- environment_hardware.txt  pip freeze of the hardware environment (Qiskit 2.x, Aer, IBM Runtime)
|-- requirements.txt       Direct dependencies of the main environment, exact versions
|-- MANIFEST_sha256.txt    SHA-256 of every file in this package
|-- EQUIVALENCE_NOTE.md    Proof that this code equals the code used in the runs up to comments/docstrings/messages
|-- CITATION.cff, LICENSE, .gitignore
```

The figure and article-analysis scripts (`analise.py`, which writes `tabelas/resumo.csv`, `por_seed.csv`, `testes_pareados.csv`,
`mcnemar_por_seed.csv`, `taxas_erro_bootstrap_*.csv` and figures 1-10, and the `fig_*.py` scripts that draw the architecture and circuit
figures) are added to the package separately.

The 210 model checkpoints (`resultados/<model>_seed<seed>.pt`, about 4.7 GB) are **not archived**: neither this repository nor the Zenodo record contains them. They are needed only for
`ruido/etapa1_extrair.py` and `ruido/etapa7*_propagar*.py`, which read the `hibrido` checkpoints; the extracted features and the hardware inputs they produce
(`ruido/ext_hibrido_seed<s>.npz`) are shipped, so every analysis in the article can be reproduced without them. The checkpoints can be regenerated by re-running
the training with the same seeds (Section 6.3), or provided by the author on request.

## 3. Model identifiers and article names

| Identifier | Name in the article | Description |
|---|---|---|
| `classico` | ViT+linear | ViT-tiny, linear head 192 -> 2 |
| `mlp` | ViT+MLP | ViT-tiny, 192 -> 32 -> 2 (architecture-equivalent baseline, no QCNN) |
| `q_classico` | ViT+mini-network | Classical control with the same 25 parameters: 192 -> 6 -> MLP 6-3-1, same fusion |
| `hibrido` | ViT+QCNN (SPSA) | The hybrid model: QCNN simulated with Qiskit, gradients by SPSA (estimator precision 0, fixed SPSA seed) |
| `q_only` | ViT+QCNN alone | Quantum branch trained alone, without classical branch |
| `pl_qcnn` | ViT+QCNN (exact) | Same QCNN, PennyLane exact simulation, backpropagation gradient, 1 readout |
| `pl_qcnn_multi` | ViT+QCNN (12 readouts) | QCNN with 12 outputs (Z_i and Z_i Z_{i+1} on a ring) |
| `pl_vqc_z1` | ViT+re-upload (1 readout) | Data re-uploading circuit (6 qubits, 2 layers), 1 readout |
| `pl_vqc_multi` | ViT+re-upload (12 readouts) | Re-uploading circuit, 12 readouts |
| `c_z1` | ViT+network (1 output) | Classical surrogate with 1 output |
| `c_multi` | ViT+network (12 outputs) | Classical surrogate with 12 outputs |
| `pl_enc_rxrz_multi` | ViT+re-upload (R_Y R_Z encoding) | Re-uploading circuit with R_Y followed by R_Z encoding (complex state) |
| `pl_multi2` | ViT+2 circuits | Two circuits in parallel on the same 6 inputs (24 outputs) |
| `c_multi2` | ViT+2 networks | Classical surrogate of `pl_multi2` |
| `c_fourier` | ViT+Fourier series | Classical Fourier-feature surrogate (cos/sin(kx), k = 1..2, linear layer) |
| `pl_concat` | ViT+re-upload, concatenation | `pl_vqc_multi` with fusion by concatenation `[h_c ; h_q] -> Linear(64, 2)` |
| `c_concat` | ViT+network (12 outputs), concatenation | Classical surrogate with concatenation |
| `pl_sintese` | ViT+2 circuits, concatenation | Two circuits with concatenation fusion |
| `c_sintese` | ViT+2 networks, concatenation | Two networks with concatenation fusion |
| `pl_serial` | ViT+re-upload, no classical module | `pl_vqc_multi` without the classical shortcut branch (alpha frozen near 0) |
| `c_serial` | ViT+network (12 outputs), no classical module | Classical surrogate without the shortcut branch |
| `pl_qcnn_ns` | ViT+QCNN (exact), unsaturated input | `pl_qcnn` with BatchNorm (no affine parameters) before the encoding `pi*tanh(z/1.5)`; 5 seeds, exploratory (article Section 4.5) |
| `pl_vqc_multi_ns` | ViT+re-upload (12 readouts), unsaturated input | `pl_vqc_multi` with the same normalisation; 5 seeds, exploratory |
| `c_multi_ns` | ViT+network (12 outputs), unsaturated input | `c_multi` with the same normalisation; 5 seeds, exploratory |

Prefixes: `pl_` = PennyLane circuit (exact simulation); `c_` = classical surrogate; `q_` = quantum or quantum-control variants of the
main battery. The variants `pl_vqc_multi_L1`, `pl_vqc_multi_L3`, `pl_vqc_multi_q1...q8` and `c_q*` are defined in `qcnn_var.py` but
were not part of the reported 21 models; variants ending in `_ns` (`qcnn_var2.py`) are the three exploratory unsaturated-input models of the table above (seeds 42, 123, 2024, 7, 55) and are reported in the article.

## 4. Data dictionary

### 4.1 `resultados/<model>_seed<seed>.json`

| Key | Meaning |
|---|---|
| `variante` | Model identifier (table above) |
| `seed`, `spsa_seed`, `tta_seed` | Initialization seed, SPSA seed (`seed+1000`), TTA seed (`seed+2000`) |
| `tta` | Metrics with 8-view TTA and the decision threshold chosen on validation |
| `det` | Metrics without TTA, threshold 0.5 (deterministic) |
| `tta.acc` / `det.acc` | Accuracy on the 156 test images |
| `.auc` | ROC AUC (malignant vs not) |
| `.sens` | Sensitivity (recall of the malignant class) |
| `.spec` | Specificity (recall of the normal/benign class) |
| `.prec` | Precision of the malignant class |
| `.f1` | F1 of the malignant class |
| `.matriz` | Confusion matrix `[[TP, FN], [FP, TN]]` with labels `[0, 1]` (rows = true class, columns = predicted; class 0 = malignant) |
| `.limiar` | Threshold applied to P(normal): predicted normal when `P(normal) >= limiar` (0.5 for `det`) |
| `tempo_s` | Wall-clock training time in seconds (see section 7) |
| `epoca_melhor` | Epoch (0-based) of the best smoothed validation AUC, whose weights were restored |
| `epocas_rodadas` | Number of epochs actually run |
| `auc_val_suav` | Best validation AUC smoothed by a 3-epoch moving average |
| `parou_por_early_stopping` | `true` if training stopped by early stopping before the 150-epoch cap |
| `hist_auc_val` | Validation AUC per epoch (raw, unsmoothed) |
| `hist_perda_treino` | Mean training loss per epoch |
| `controles` | Only for models with a quantum branch or surrogate (`hibrido`, `q_classico`, `pl_*`, `c_*`); post-training controls |
| `controles.real / const / ruido / embaralhado` | Metrics (no TTA, threshold 0.5, same fields as `det`) when the branch output is, respectively, the real one, replaced by its mean (constant), replaced by Gaussian noise with the same mean and standard deviation, or shuffled across test samples |
| `controles.influencia.alpha`, `.gamma` | Fusion weight `sigmoid(gamma)` of the classical branch and the learned scalar `gamma` |
| `.raw_min`, `.raw_max`, `.raw_std` | Minimum, maximum and standard deviation of the branch output over the test set (for 12-readout variants, over all outputs) |
| `.razao_norma_q_sobre_c` | Mean norm of the weighted quantum contribution divided by that of the classical contribution at the fusion |
| `.dif_proba_real_const`, `.dif_proba_real_embaralhado` | Mean absolute change of P(normal) when the branch output is made constant / shuffled |
| `.mudanca_classe_const`, `.mudanca_classe_embaralhado` | Fraction of test predictions whose class changes in those two controls |

`resultados_sensibilidade/*.json` have the same keys plus `config` (`c1`, `c2`, `c3`) and `hiperparametros` (all hyperparameters used:
`lr_q`, `wd`, `paciencia`, `n_epochs`, `lr_head`, `lr_backbone`, `dropout`, `batch`, `steplr`).

### 4.2 `resultados/*_probas.npz`

`tta` = P(normal) per test image with 8-view TTA (156 values); `det` = P(normal) without TTA; `y` = true labels (0 = malignant, 1 =
normal/benign). P(malignant) = 1 - P(normal). Image order is the order of the official BreastMNIST test split.

### 4.3 Tables (`tabelas/`)

| File | Columns |
|---|---|
| `resumo_todos.csv` | `modelo`; mean and standard deviation (`_dp`, ddof=1) over 10 seeds of `acc`, `auc`, `sens`, `f1` (TTA evaluation); `acc_sem_tta`, `auc_sem_tta` (no-TTA means); `epoca_melhor` (mean best epoch) |
| `pareados_todos.csv` | `a`, `b` (models; difference = a minus b, per seed), `metrica` (`acc`/`auc`, TTA), `dif` (mean difference), `ic_inf`, `ic_sup` (95% t interval), `p_perm` (exact two-sided sign-flip permutation p-value), `n_nao_nulas` (seeds with non-zero difference), `p_holm` (Holm-adjusted, family of 28 tests) |
| `metricas_extra_por_seed.csv` | `modelo`, `seed`, `acc_bal` (balanced accuracy), `mcc`, `ap` (average precision, P(malignant)), `brier`, `ece` (10 bins; both on the no-TTA probabilities), `mud_const`, `mud_emb` (class-change fractions of the controls), `acc_majoritaria` (accuracy of always predicting normal, 0.731) |
| `metricas_extra_resumo.csv` | per model: `n`; mean and `_dp` of `acc_bal`, `mcc`, `ap`; mean `brier`, `ece`, `mud_const`, `mud_emb`; `n_seeds`; `discordam` (fraction of test images on which the seeds disagree), `par_a_par` (mean pairwise disagreement between seeds) |
| `pareados_bootstrap_imagens.csv` | From `analise_bootstrap_imagens.py`: for the 14 contrasts, the paired difference of accuracy and AUC (TTA) with 95% percentile intervals from a bootstrap over test images only (`acc_inf`, `acc_sup`, `auc_inf`, `auc_sup`) and over images and seeds together (`*_comb_*`) |
| `complementar_tost_friedman.csv` | From `analise_complementar.py`: TOST (margin 0.03) p values per contrast and metric, without and with Holm (`p_tost`, `p_tost_holm`) |
| `ns_resumo.csv`, `ns_pareados.csv` | From `analise_ns.py`: the three unsaturated-input variants and their saturated counterparts on the same 5 seeds (means, standard deviations, output standard deviation `saida_dp`, class change under a constant `muda_const`), and paired differences with 95% t intervals |
| `curva_decisao_por_seed.csv` | `modelo`, `seed`, `pt` (threshold probability), `nb` (net benefit, decision-curve analysis, no-TTA probabilities) |
| `resumo.csv` | `modelo`, `protocolo` (`tta`/`det`), `n`, `metrica` (`acc`, `auc`, `sens`, `spec`, `f1`), `media`, `dp`, `ic95_t_inf`, `ic95_t_sup`, `min`, `max` |
| `por_seed.csv` | `modelo`, `seed`, `protocolo`, `acc`, `auc`, `sens`, `spec`, `prec`, `f1`, `limiar`, `epoca_melhor`, `epocas`, `parou_es`, `tempo_s` |
| `testes_pareados.csv` | `a`, `b`, `metrica` (`acc`, `auc`, `sens`, `f1`), `protocolo`, `n`, `dif_media`, `ic_t_inf`, `ic_t_sup`, `boot_inf`, `boot_sup` (percentile bootstrap over seeds), `p_wilcoxon`, `p_holm`, `p_min_possivel` (`2/2^n`) |
| `mcnemar_por_seed.csv` | `a`, `b`, `seed`, `b01` (images `a` classifies right and `b` wrong), `b10` (the reverse), `p_exato` (exact McNemar), no TTA, threshold 0.5 |
| `taxas_erro_bootstrap_tta.csv`, `..._det.csv` | `modelo`, `protocolo`, `taxa` (`erro` = error rate, `fnr` = false-negative rate, `fpr` = false-positive rate), `valor`, `ic95_inf`, `ic95_sup` (class-stratified bootstrap over test images, 5000 resamples, mean of 10 seeds in each replicate) |
| `parciais_todos_modelos.csv` | per model: `n` and `mean±sd` strings of `acc_tta`, `auc_tta`, `sens_tta`, `spec_tta`, `f1_tta`, `acc_det`, `auc_det`, plus `epoca_melhor` and `mud_classe_constante` |

### 4.4 `ruido/` data files

| File | Content |
|---|---|
| `ext_hibrido_seed<s>.npz` | From `etapa1`: for the `hibrido` checkpoint of seed `s`, on the 156 test images without augmentation: `x` (156x6 circuit input angles), `w` (25 circuit weights), `z_ideal` (exact `<Z>`), `feat` (156x192 backbone features), `y`, `alpha` |
| `hw_plano_enviado.json` | Plan of the main hardware job: backend, 360 points (10 seeds x 36 images), `indices_imagens` (test-image indices, same for all seeds), precision 0.015625, transpiled depth 87 and 20 CZ, `ordem_parametros`, `job_id`, `rotulos` (`[seed, image]` per point), `z_ideal` |
| `hw_resultado.npz` | Main job result: `z_hw` (measured `<Z>`), `std` (standard error), `z_ideal`, `rotulos` |
| `hw_controle_enviado.json`, `hw_controle_resultado.npz` | Control job (no readout mitigation, 100 of the 360 points): `job_id`, `indices_ref` (positions in the 360), `imagens`; results `z_controle`, `std`, `z_ideal`, `z_principal`, `ref` |
| `hw_plano_teste.json`, `hw_controle_plano_teste.json` | Plans written by the local test mode (nothing sent), kept for checking |
| `sim_hibrido_seed42.npz` | `etapa2` smoke test on the first 3 test images (ideal, finite shots, FakeKingston full / readout only / gates only) |
| `sim_mesmos_pontos.npz`, `sim_mesmos_pontos_v2.npz` | The 360 points simulated in five scenarios (`ideal`, `so_amostragem`, `ruido_completo`, `so_leitura`, `so_portas`); `layout` = physical qubits, `profundidade`, `cz`. `_v2` uses a distinct simulator seed per point |
| `sim_calibracao_dia.npz` | Simulation with the calibration of the day of the job: `dia_bruto`, `dia_mitigado`, `abril_bruto`, `abril_mitigado`, readout errors `e0`, `e1` |
| `abril_mitigado_corrigido.npz` | April snapshot with its own readout errors (`abril_bruto`, `abril_mitigado`, `e1_abril`, `e0_abril`) |
| `propagacao_resultados.json`, `propagacao_resultados_v2.json` | Propagation of each scenario's `<Z>` through the rest of the network, per seed: `muda` (fraction of predictions whose class changes), `dp` (mean absolute change of probability), `acc`, `sens`, `auc`, `n_muda` |
| `inclinacoes_bootstrap.json` | Slope `a` of measured/simulated vs ideal `<Z>` with 95% bootstrap CI over seeds (`lo`, `hi`), intercept `b`, `desvio` (mean deviation), `rms`, for the 360 and the 100 points, and the mitigation gain (`ganho`) |

## 5. Seeds

`{42, 123, 2024, 7, 55, 11, 77, 314, 999, 1234}` for every model. For a seed `s`: initialization / batch order / augmentation `s`,
SPSA `s+1000`, TTA `s+2000`, post-training controls `s+3000`. Hardware subset of test images: seed 20261219 (stratified, 10 malignant
and 26 normal); control subset: seed 20261220; bootstrap: seeds 20261219 (hardware slopes) and those in `analise.py`.

## 6. How to reproduce

Run everything from the repository root (paths such as `ruido/...` and `resultados/...` are relative).

### 6.1 Environment

```bash
python3.13 -m venv venv && source venv/bin/activate
pip install -r requirements.txt            # or: pip install -r environment_main.txt (full pinned list)
# hardware part, separate environment (Qiskit 2.x):
python3.13 -m venv venv_hw && venv_hw/bin/pip install -r environment_hardware.txt
```

Python 3.13.3, PyTorch 2.15.0, timm 1.0.32, Qiskit 1.4.6, Qiskit Machine Learning 0.8.4, Qiskit Algorithms 0.4.0, PennyLane 0.45.1,
MedMNIST 3.0.2. Training ran on CPU (Apple M2) with 4 threads (`torch.set_num_threads`); `DEVICE = "cpu"` in `qcnn_lib.py`.

### 6.2 Data

The BreastMNIST file (224x224) is downloaded automatically by `medmnist` on the first run
(`BreastMNIST(split=..., download=True, size=224)`, stored in `~/.medmnist/`). Expected file: `breastmnist_224.npz`, 30,903,564 bytes,
MD5 `b56378a6eefa9fed602bb16d192d4c8b` (also in `protocolo_congelado.json`). Source: https://zenodo.org/records/10519652 (CC BY 4.0). The
data are not redistributed here. The pretrained ViT-tiny weights are downloaded by `timm` (internet access required on first use).

### 6.3 Training (the experiments are resumable: finished runs are skipped)

```bash
# main battery: 5 models x 10 seeds (writes resultados/<model>_seed<seed>.{json,pt,_probas.npz})
python run_all.py --modelos classico mlp q_classico hibrido q_only --threads 4

# variant battery: 16 models x 10 seeds (PennyLane variants and classical surrogates)
python run_var.py --threads 3 --modelos pl_qcnn pl_qcnn_multi pl_vqc_z1 pl_vqc_multi c_z1 c_multi \
    pl_enc_rxrz_multi pl_multi2 c_multi2 c_fourier pl_concat c_concat pl_sintese c_sintese pl_serial c_serial

# sensitivity controls (c1: 60 epochs no early stopping; c2: + weight decay 0; c3: + quantum lr 2e-2)
python run_sens.py --configs c1 c2 c3 --modelos q_only pl_serial --seeds 42 --threads 4
python progresso.py                     # progress table of the main battery
```

Arguments: `--modelos` (model identifiers), `--seeds` (default: the ten seeds), `--pasta` (output folder, default `resultados`),
`--epocas` (epoch cap, default 150), `--threads`. Do not change the hyperparameters if the goal is to reproduce the article:
they are fixed in `qcnn_lib.treinar` and recorded in `protocolo_congelado.json`.

### 6.4 Analysis

```bash
python analise_todos.py     # tabelas/resumo_todos.csv, tabelas/pareados_todos.csv  (needs only resultados/*.json)
python metricas_novas.py    # tabelas/metricas_extra_*.csv, tabelas/curva_decisao_por_seed.csv (needs *_probas.npz)
python analise_complementar.py        # Friedman, TOST (with and without Holm), minimum detectable difference, Clopper-Pearson, TTA accuracy at 0.5
python analise_bootstrap_imagens.py   # paired bootstrap over test images and seeds (a few minutes)
python analise_ns.py                  # unsaturated-input variants (needs the *_ns results)
python ruido/medir_ruido_estimador.py # default 1/64 noise of EstimatorQNN (needs the main environment)
```

Both run in seconds on the shipped results, without any checkpoint. Re-running them on the shipped files reproduces the shipped CSVs
byte for byte (see `EQUIVALENCE_NOTE.md`).

### 6.5 Hardware and noise pipeline (`ruido/`)

Steps 1, 7 and 7b need the `hibrido` checkpoints (Zenodo archive) and the main environment; the others use `venv_hw`. Steps 4 (with
`--enviar`), 5, 8, 9, 10 (with `--enviar`), 11 and `recuperar_hardware.py` need IBM Quantum access; credentials must be saved locally with
`QiskitRuntimeService.save_account(...)` and are never part of this repository.

```bash
for s in 42 123 2024 7 55 11 77 314 999 1234; do python ruido/etapa1_extrair.py hibrido $s; done   # ext_hibrido_seed*.npz
python ruido/etapa2_simular.py hibrido 42        # smoke test of the simulators on every image of ext_hibrido_seed42.npz
#   (the shipped sim_hibrido_seed42.npz used only 3 images: run etapa1 with a third argument 3 first; with 156 images it is slow)
python ruido/etapa4_hardware.py                    # LOCAL TEST (nothing is sent); with --enviar it submits ONE job
python ruido/etapa5_hw_resultado.py                # retrieves the job (read-only) -> hw_resultado.npz
python ruido/etapa6_simular_mesmos_pontos.py       # simulates the 360 points (FakeKingston snapshot)
python ruido/etapa6b_sementes_distintas.py         # same, with a distinct simulator seed per point
python ruido/etapa7_propagar.py                    # propagation through the network (v1)
python ruido/etapa7b_propagar_v2.py                # propagation with step 6b data
python ruido/etapa8_calibracao_do_dia.py           # same-day calibration model (needs IBM access for the properties)
python ruido/etapa8b_abril_mitigacao.py            # April snapshot with its own readout errors
python ruido/etapa9_relaxacao_ociosa.py            # adds idle-qubit relaxation (writes sim_relaxacao_ociosa.npz, not shipped)
python ruido/etapa10_hardware_controle.py          # LOCAL TEST of the control job; with --enviar submits it
python ruido/etapa11_analisar_controle.py          # retrieves the control job, compares with the main job and simulations
python ruido/etapa12_inclinacoes_bootstrap.py      # slopes with bootstrap CI -> inclinacoes_bootstrap.json
```

Steps 6, 6b, 8, 9 and 10 read the circuit definition from `ruido/etapa4_hardware.py` by text slicing (see `EQUIVALENCE_NOTE.md`); keep
that file in place. Steps 2, 4 (without `--enviar`), 6, 6b, 8b, 12 and the local mode of 10 do not need credentials; the results of
the IBM-dependent steps are shipped (`hw_resultado.npz`, `hw_controle_resultado.npz`, `sim_calibracao_dia.npz`).

## 7. Approximate running times

Recorded in `tempo_s` of each JSON (wall-clock, Apple M2 CPU, 3 to 4 torch threads; some runs shared the machine, so the spread is large).
Mean per run: `classico` 12 min, `mlp` 19 min, `q_classico` 10 min, `hibrido` 15 min, `q_only` 11 min; PennyLane variants 8 to 81 min on average
(`pl_serial` 8 min; `pl_qcnn` and `pl_qcnn_multi` about 80 min; `c_concat` 81 min), with individual runs from 2 min to about 10 h under load. The sum of
the recorded times over the 210 runs is about 121 hours. The sensitivity runs average about 44 min. The analysis scripts run in seconds. The
local hardware tests take a few seconds; the planned QPU time was about 436 s (ceiling 557 s) for the main job and about 115 s for the control
job; step 6 (permutation search over layouts, capped at 90 s) and step 8/9 (density-matrix simulation of 360 points) take minutes.

## 8. Limitations of reproducibility

* **Numerical variation between platforms.** Fixed seeds make the runs repeatable on the same software and hardware, but results are not
  guaranteed to be bitwise identical on other CPUs, operating systems, BLAS libraries, thread counts or library versions (floating-point
  accumulation order, `torch`/`timm`/Qiskit changes). Small differences can change the epoch at which early stopping triggers and, through it,
  the final weights; expect results close to, but not necessarily equal to, the shipped ones. The shipped per-sample probabilities allow
  all downstream analysis to be reproduced exactly without retraining.
* **SPSA.** The gradient of `hibrido` and `q_only` is stochastic. The SPSA seed is fixed (`seed + 1000`), but the stochastic gradient
  is sensitive to the order of operations and library versions. The PennyLane variants use exact backpropagation and have no such noise.
* **Estimator precision.** In `qiskit-machine-learning` 0.8.4, `EstimatorQNN` uses by default a precision of 1/64 that perturbs each
  `<Z>` with Gaussian noise even with the exact `StatevectorEstimator`; the code sets `default_precision=0.0`. Other versions were not checked.
* **Hardware jobs cannot be re-run without IBM access.** The main job (`dcj97icf4m3s73cehvfg`) and the control job (`dcjcpjks3rfc73barka0`) ran on
  `ibm_kingston` on 2026-12-19. Re-running requires an IBM Quantum account, quota and a processor whose calibration will have drifted; results
  would differ. The measured values are shipped (`ruido/hw_resultado.npz`, `ruido/hw_controle_resultado.npz`) and everything downstream of them is
  reproducible. The calibration of the day was read through the IBM API and is shipped as `sim_calibracao_dia.npz`; historical calibration
  may no longer be retrievable.
* **The physical qubit layout was reconstructed.** The transpiled circuit has depth 87 and 20 CZ on physical qubits 57 and 65 to 69; the
  assignment of logical to physical qubits (67, 66, 68, 57, 65, 69) was found by a search that reproduces depth and CZ count
  (`etapa6`), not read from the job. The logical-to-physical order of the real job is therefore inferred.
* **The FakeKingston snapshot** (2026-04-15) comes from `qiskit-ibm-runtime`; its content may change with the package version
  (the shipped simulation outputs were produced with the versions in `environment_hardware.txt`).
* **Pretrained weights and data** are downloaded from external servers; upstream changes there are outside the control of this repository.
* **Test set size.** With 42 malignant test cases one prediction changes sensitivity by 2.4 percentage points; this limits every claim.

## 9. Licenses and citation

* Source code (`*.py`): MIT License (`LICENSE`).
* Results and tables (`resultados/`, `resultados_sensibilidade/`, `tabelas/`, `ruido/*.npz`, `ruido/*.json`,
  `protocolo_congelado.json`): Creative Commons Attribution 4.0 International (CC BY 4.0).
* BreastMNIST data (MedMNIST v2/v3, derived from Al-Dhabyani et al., 2020): CC BY 4.0, not redistributed here.
* Please cite the article and the archived release using `CITATION.cff`. The use of AI tools in the work is disclosed in the article.

## 10. Integrity

`MANIFEST_sha256.txt` lists the SHA-256 of every file of this package. Verify with `shasum -a 256 -c MANIFEST_sha256.txt` (macOS) or
`sha256sum -c MANIFEST_sha256.txt` (Linux).
