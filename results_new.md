# Results: pre-surgery inputs only (2026-12-12)

Only inputs known before surgery are used: demographics and CT. The tissue-derived groups
`clinical_pathology` (histology, lymphovascular and pleural invasion, `percent_gg`) and
`clinical_genomics` (EGFR, KRAS, ALK) are disabled. `histo_grade`, `t_stage` and `n_stage` are in
the disabled `other_features` group, so no model uses them either.

## Inputs

| Name | Tokenizer groups | Columns |
|---|---|---|
| Demographics | `clinical_demographics` | 5: age, sex, smoking (never / former / current) |
| Semantic CT | `nodule_location`, `nodule_morphology`, `associated_findings`, `internal_emphysema` | 52: radiologist-scored CT features, including `tumor_loc_*` |
| PyRadiomics | `radiomics_firstorder`, `_glcm`, `_glrlm`, `_glszm`, `_ngtdm`, `_shape` | 93 |
| FMCIB | `ct_fmcib` | 16 PCs of the 4096-d FMCIB embedding, PCA fitted on each fold's train patients |
| CT patch | `imaging` | 64³ patch around the nodule, encoded by the frozen v3 rotation-pretrained CNN |

## Models

| Model | What it does | Config | Run |
|---|---|---|---|
| **Baseline** | `gse_pca` on demographics + semantic CT (57 columns): ridge predicts each patient's scores on the top 20 PCA axes of the fold's GSE train expression, projected back to genes | `sweep_configs/preop/s4_preop_semoffset_gse.yaml` | `outputs/baseline_preop_demo_semantic_1797081580/gse_pca` |
| **Low-rank FMCIB** | prediction = baseline (as a fixed offset) + small network on PyRadiomics + FMCIB → low-rank head on the same 20 GSE axes | `sweep_configs/preop/s4_preop_semoffset_gse.yaml` | `outputs/run_1797076356` |
| **Two-stage transformer** | transformer v3 on tokens (demographics, semantic CT, PyRadiomics) + CT patch, TCGA-pretrained frozen gene decoder; no offset; trained in two stages (below) | `sweep_configs/preop/transformer_v3_preop_two_stage.yaml` | `outputs/run_1797079795` |

The low-rank model is s4 (`sweep_configs/ladder/s4_lowrank_small_fmcib.yaml`) with three
changes:

- `residual.offset_groups`: the offset is the baseline above. Its train offsets are cross-fitted
  (5 inner folds); its test offsets come from a ridge fitted on all train patients. The offset
  alone gives r 0.1703, the baseline exactly.
- `residual.network_groups`: the network sees only PyRadiomics and FMCIB, nothing the offset
  already uses.
- `residual.axes: gse`: the offset and the low-rank head use the fold's GSE train PCA axes
  instead of TCGA axes.

The two-stage transformer is `sweep_configs/preop/transformer_v3_preop.yaml` (the best
transformer, MLP token projection) with `training.two_stage.enabled: true`:

- Stage 1 (300 epochs, LR 5e-5): alignment loss only. Everything up to the latent bridge learns to
  match the CT latents to the frozen TCGA RNA-encoder latents of the train patients.
- Stage 2 (150 epochs, LR 5e-5, no weight decay): only the gene queries train, on MSE 0.4 +
  per-sample Pearson 0.1 + per-gene Pearson 0.5. The gene decoder stays frozen in both stages.

All three use the same patients (n = 117), 5 folds, seed and 1,765 genes. Scoring is pooled out of
fold, with a within-fold permutation test (400,000 permutations, Holm–Šidák) and a paired
within-fold patient bootstrap (2,000 resamples). Trained on GPU.

## Results (1,765 genes, n = 117)

| Metric | Baseline | **Low-rank FMCIB** | Two-stage transformer |
|---|---|---|---|
| Pooled mean per-gene r | 0.170 | **0.182** | 0.126 |
| Pooled median per-gene r | 0.173 | 0.181 | 0.126 |
| Mean per-gene Spearman | 0.177 | 0.188 | 0.131 |
| Mean per-gene R² | 0.037 | 0.039 | 0.023 |
| Genes with r > 0 | 87.2% | 89.2% | 79.9% |
| Genes with r > 0.5 | 0.9% | 1.3% | 0.1% |
| Fold-mean r | 0.185 | 0.196 | 0.133 |
| **Significant genes (Holm–Šidák)** | 178 (10.1%) | **202 (11.4%)** | 93 (5.3%) |
| Genes with pooled r > 0.20 | 774 | 795 | 533 |

| Comparison | Δ mean r | 95% CI | Genes improved |
|---|---|---|---|
| Low-rank FMCIB − baseline (gain over the offset) | +0.012 | −0.004 to +0.029 | 59.6% |
| Two-stage transformer − baseline | −0.045 | −0.091 to −0.003 | 34.9% |
| Two-stage transformer − low-rank FMCIB | −0.057 | −0.096 to −0.020 | 29.3% |

r(network output, target − offset), from `residual_gain.txt`: +0.045 (95% CI +0.001 to +0.089;
> 0 for 65.9% of genes).

## What this shows

- **The baseline carries most of the signal.** Demographics + semantic CT through a linear
  low-rank model reach r 0.170 and 178 significant genes.
- **PyRadiomics + FMCIB add a little on top, but not significantly:** +0.012 r (CI −0.004 to
  +0.029), with 60% of genes improving and 24 more significant genes. The network's output
  correlates only weakly with what the baseline misses (+0.045, CI just above 0).
- **The two-stage transformer is significantly worse than both.** It sees the baseline's columns
  plus PyRadiomics and the CT patch, yet scores −0.045 r below the baseline and −0.057 r below the
  low-rank model (both CIs exclude 0), with 93 significant genes. Two-stage training lifts the
  one-stage pre-op transformer (`outputs/run_1797072056`) only from r 0.119 / 53 genes to 0.126 /
  93 genes (+0.007, CI −0.023 to +0.035).

## Reproduce

```bash
uv run python -m scripts.baseline --config sweep_configs/preop/s4_preop_semoffset_gse.yaml --models gse_pca --pca-components 20 --run-name preop_demo_semantic --exclude-groups radiomics_firstorder radiomics_glcm radiomics_glrlm radiomics_glszm radiomics_ngtdm radiomics_shape
```

```bash
uv run train.py --config sweep_configs/preop/s4_preop_semoffset_gse.yaml
```

```bash
uv run python -m scripts.compare_models --run baseline=outputs/baseline_preop_demo_semantic_1797081580/gse_pca --run lowrank_fmcib=outputs/run_1797076356 --out outputs/comparison_preop/semantic_offset
```

```bash
uv run train.py --config sweep_configs/preop/transformer_v3_preop_two_stage.yaml
```

```bash
uv run python -m scripts.compare_models --run baseline=outputs/baseline_preop_demo_semantic_1797081580/gse_pca --run lowrank_fmcib=outputs/run_1797076356 --run tv3_preop_2stage=outputs/run_1797079795 --out outputs/comparison_preop/two_stage_vs_semantic_offset
```

Gain over the offset: `outputs/run_1797076356/residual_gain.txt`.
