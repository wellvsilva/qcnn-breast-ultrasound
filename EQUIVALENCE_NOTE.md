# Equivalence note: this code version versus the code used in the runs

**Statement.** The source files in this package are the code that produced the results, with the comments, docstrings, console/log/error
messages and `argparse` texts translated from Portuguese to English. Nothing else was changed: no function, variable, command-line
argument, JSON/CSV key, file name or model identifier was renamed, and no statement of logic was altered. Therefore the results
(`resultados/`, `resultados_sensibilidade/`, `ruido/`, `tabelas/`) were produced by code that differs from this version only in
comments, docstrings and message text. The SHA-256 hashes in `protocolo_congelado.json` (`sha256_qcnn_lib_no_congelamento`) and in
`provenance/manifesto_codigo_original_20261219.json` refer to the ORIGINAL Portuguese files; the hashes of the files in this package are in
`MANIFEST_sha256.txt` and in the table below.

## Evidence

1. **Syntax and import.** All 25 translated files pass `python -m py_compile` (main environment, Python 3.13.3, and hardware
   environment). `qcnn_lib`, `qcnn_var`, `qcnn_var2` and `qcnn_kernel` import without side effects. The training and IBM scripts were not run
   (no retraining; no job submission).
2. **Abstract syntax tree (AST).** For each file, `ast.dump` of the original and of the translated version was compared after
   removing docstrings and replacing every string constant by a placeholder (comments are not part of the AST). Result: the 25 files
   have **identical ASTs**. A complementary check listed the string constants that differ: only message/label texts changed (for
   example `"ERRO"` -> `"ERROR"`, `"FIM"` -> `"END"`, headers of printed tables); no dictionary key, file name, model identifier or
   command-line option changed.
3. **Re-execution of the analysis scripts.** `analise_todos.py` and `metricas_novas.py` were re-run on the stored results and the CSV files they write
   (`tabelas/resumo_todos.csv`, `pareados_todos.csv`, `metricas_extra_resumo.csv`, `metricas_extra_por_seed.csv`,
   `curva_decisao_por_seed.csv`) were compared with copies made before the translation: **byte-for-byte identical** (`cmp`).
4. **Hardware-side scripts that run locally.** `ruido/etapa12_inclinacoes_bootstrap.py` (reads local files) regenerated
   `ruido/inclinacoes_bootstrap.json` identically. `ruido/etapa4_hardware.py` and `ruido/etapa10_hardware_controle.py` were run in their
   default local-test mode (FakeKingston; nothing is sent to IBM) and regenerated `ruido/hw_plano_teste.json` and
   `ruido/hw_controle_plano_teste.json` identically.
5. **One coupled string.** `etapa6`, `6b`, `8`, `9` and `10` load the circuit definition of `etapa4_hardware.py` by slicing its source text
   between `def circuito` and a comment marker. That marker comment was translated (`# ---- subconjunto fixo` ->
   `# ---- fixed subset`) in `etapa4_hardware.py` and, consistently, in the five scripts that search for it (the only string
   constants whose change is functionally coupled; verified by running `etapa4` and `etapa10`).

## Note on `qcnn_var2.py`

The code manifest recorded at the time of the runs (`provenance/manifesto_codigo_original_20261219.json`) lists
`b6b9a838df...` for `qcnn_var2.py`. The file in the project at the time of this release already contained an extra, later "block 4"
(variants `pl_qcnn_ns`, `pl_vqc_multi_ns`, `c_multi_ns`: BatchNorm before the tanh), whose runs were discarded and are not among the 21 models
of the article. Removing exactly those additions (the three `_ns` entries of `NOVAS`, the `if nome.endswith("_ns")` block and the `_raw`
override) from the original file reproduces the manifest hash `b6b9a838df...` **exactly**. The additions are inactive for every model
reported in the article (they are reached only when the model name ends with `_ns`). The release file keeps them, translated.

## Hashes (original Portuguese version versus this package)

| File | SHA-256 original | SHA-256 this package |
|------|------------------|----------------------|
| `analise_todos.py` | `142e55d92de93d25d00a62639e694f08ac861d1e4d6dc57dc6f98f7ece8da44e` | `0cb1f259aaf085dff901a28c7dfc19dfe8b50484f456ac6fb3f2778d1ccfdb62` |
| `metricas_novas.py` | `da8e219a13860ca6a574d061742ef00a4ce7a562bada4a31c848d7d8b1ae202d` | `b5f99fb238d9771dab39e6e1dce2a750021baaec0b88cac61326f8d4e98a5535` |
| `progresso.py` | `aee006450e9bd507ae26da7e7c945a7f54f3dd1182df7390c965c6791c600f9f` | `039896bb355298f87c2b135681a3d3b7f18030571f09f32dede1b24943e2e7ab` |
| `qcnn_kernel.py` | `6a712eb319c0a82a256a922b627ac8e037e9ab559afa1d38d1a848ae5c4583e9` | `5f7c656de65d2c579cf869be8392eca254eae5e30448b99e7b794b6a7893b740` |
| `qcnn_lib.py` | `fb8f08426ece045373de248db3dd9803f72f523810ee5d2887ef1862b5ef8187` | `5be1f334e460e8fd85b3a46178b44c141c4ce69eb397f809edc9ecffceea303e` |
| `qcnn_var.py` | `595789f5d7fd473256a52f373840a96c7ffa07adc72598152f6d9cecb599b0f3` | `b30cd75a078d295067ed4360ac781f97ff528de9cdf2fcc024f4fa3248ee448e` |
| `qcnn_var2.py` | `3ab2a0db41d2a848ada1d44995737e06fb7eb40cfb3bb9f0e28ea6f614d1e272` | `c8ba1858b101000f743ea1e5a5088b7e59b8ec2c9603d7b686ac54bb32061f90` |
| `recuperar_hardware.py` | `219bc90b53171b15c020cbb6ce3ccfa8e21353264e08f46dc53a14220dcdee32` | `1cf9925988f8a4e993a67583f2166959296563683c6d54e8a7980f8375205551` |
| `ruido/etapa10_hardware_controle.py` | `2d601f83f8fe3b538e1774e9bac246847786b90f9baa6aa370654b925d8492d6` | `441e0a8cd708ef5acc862a78e54bedc09006dee7a625937b8afe7697e09ca7ea` |
| `ruido/etapa11_analisar_controle.py` | `53749faadb0db4398df05da0df0199c6fefdb5ff32ec83fdd4421e8a67ae3beb` | `7b4ffda9ac03c87a3953996df300a1e8801b967a0c74d710f730a3eeac0abf96` |
| `ruido/etapa12_inclinacoes_bootstrap.py` | `23a4db75370036c3b273cd3fe1c0981be786e48afc1e7f83b02df35955eed90c` | `145bf6b2c045f72104e537b6e746918c2f9bc675427d5b888d520239462f5e6f` |
| `ruido/etapa1_extrair.py` | `e022dfef22a815aeebba7db8fc3615944dff08d8cba69bf03b87ca2e0f65e5a9` | `c8df7c86bc6e02afddfb15e18e46ec489f6d60ae42aec971981bfa2e65806fa2` |
| `ruido/etapa2_simular.py` | `00b852d07f7dc23709748fd0d4527c3f00c3be7cec49ddce7f317fa2009d45f9` | `76c34f0b4817b571e230e815d6417d4f716fa07bf2f982d75e6b087d9238b93d` |
| `ruido/etapa4_hardware.py` | `77105e37d51e8a2e3a5d6d1272a90da1ffb0030cd6b40815ee5b9e745a629645` | `c49eaf35cb6d649c64c21d6ac2a1afa99b01c61c280bff4d00623dc396db67b5` |
| `ruido/etapa5_hw_resultado.py` | `9b5610ddb285d1135828b3932adeb99f1904119afa01f2951bb2f8fcc62f30cd` | `da2183317382cc15ca442c57eb59228b34047192445651f3a09bb9b645809501` |
| `ruido/etapa6_simular_mesmos_pontos.py` | `e2c5665fa0df48d66b119769f4484c38e1557dc3066576090cc5249e72418f08` | `1ddc924de70baf7d10278ee7298ee6598c3daebdb96f6335a3de924a2ac63eb8` |
| `ruido/etapa6b_sementes_distintas.py` | `c0e16727ccaa42d05120fc1b3ca7b12c3f0fc47be6e29d2171b5a06a82efea38` | `5e7e0ef3e4344423dc532d45a04f32960dfa8d22021c5388367d48f988980c05` |
| `ruido/etapa7_propagar.py` | `d71f20c8eb00f735dd942a0f36bc011aa33f3aa1f0fbcd1a2b2d6bd87e051055` | `951892dce439a0dc54ab386c5c21008e439e5fa68c2f10ecf1e130c3fa7841ed` |
| `ruido/etapa7b_propagar_v2.py` | `668dbd9b1d1cec6f02d102591d79e62537db5d37be948849c929fd2cdd8eed32` | `c2fa1cd698faca82ed4215d64f6e81f63bc1e81647466103af57a65a43ffb97d` |
| `ruido/etapa8_calibracao_do_dia.py` | `1955e553eb3ab8cba012119a7aa008961b28d6a2bac2e97e1bdac9c3a4b40f9c` | `978e434b3aa929d4ec73050db112a2d39761c743b1acd204c4303a0e714f3feb` |
| `ruido/etapa8b_abril_mitigacao.py` | `b011563c8312376adf4050db88fd2eae155534ab101bf8757c88007193f39a1f` | `a21171dfc27ff075abc33e8660e7642f65deec7dd218c8236f7b18a2f62d3c3e` |
| `ruido/etapa9_relaxacao_ociosa.py` | `81ec1a4749964f982a0f2d4c437a9aa8b393e015445a7d4f1250279335769370` | `36b83b3cf0f561a9165c33d405d0260d8a0d79f674b9eef7e6b111ca21ff720f` |
| `run_all.py` | `3bc2ef4202fc7f91aad8dd85d248252687ce2758cddf52549ec2a5f2c51d4243` | `8add2c5e09d90a9383ba84a91c4ea559cb02408a962f29fbd615eee8102156c1` |
| `run_sens.py` | `4429c6cea3e157bc69a8224070672131a27ea469ee9ee80299badbff2f291118` | `f36d84836b58bcf97d64e52efc80a2eb2a35af8a0fbae671b45f468dda15ad6e` |
| `run_var.py` | `dc616e55158c2213fcd726111d8379e05ebb26f627cb881f18d03c625b037f6a` | `95cb44c513c573c14e3a0d307722b0832fa29d839ebfbb01dcffe64ecea694bb` |

`analise.py` and the `fig_*.py` scripts are not covered by this note (they are added to the package separately, with their own edits).
