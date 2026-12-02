# Results: final model comparison (2026-11-14)

This compares the three main models on the same patients, folds and genes, then sets them
against HE2RNA (Schmauch et al., *Nat Commun* 11:3877, 2020), which predicts RNA-seq from
H&E whole-slide images. Method details for each model are in [FEATURES.md](FEATURES.md).

## Setup

All three models use the same setup:

- **Data:** GSE103584, 117 patients.
- **Cross-validation:** 5-fold, seed 42, `val_frac: 0` (no early stopping). Every model trains on the same patients in each fold.
- **Genes:** 2,000 HVGs per fold, picked within the pretrained TCGA vocabulary. **1,765 genes** are selected in all five folds.
- **Scoring:** pooled out-of-fold. Each patient is predicted by the fold model that never saw them. Predictions and targets are centred within each fold, then one per-gene Pearson r is computed over all 117 patients.
- **Significance:** one-sided permutation test, with patients shuffled within folds (400k permutations), then Holm–Šidák correction across genes at α 0.05.
- **Pairwise differences:** paired patient bootstrap, resampled within folds (2,000 resamples).

| # | Model | Inputs | Run |
|---|---|---|---|
| 1 | **Best baseline**: `tcga_pca` low-rank ridge onto 20 fixed TCGA expression axes | clinical only (age, sex, smoking, histology, invasion, EGFR/KRAS/ALK) | `outputs/baseline_clinical_1794489420/tcga_pca` |
| 2 | **Transformer + gene decoder**, MLP token projection (`tokenizer.projection: mlp`), TCGA-pretrained frozen decoder, alignment loss | all tokens + 64³ CT patch (rotation-pretrained CNN) | `outputs/run_1794479360` (`configs/examples/transformer_decoder.yaml` with `projection: mlp`) |
| 3 | **Low-rank small FMCIB**: clinical offset (= model 1) + small network → low-rank head on the same 20 TCGA axes | imaging tokens + 16 FMCIB PCs | `outputs/run_1794508104` (ablation step 4) |

"Best baseline" means the best baseline on these genes. On 1,765 genes the clinical `tcga_pca` model (0.217, 332 significant) beats the clinical `ridge` and `gse_pca` models, and every baseline that also sees imaging features (0.13–0.14).

## Main table (1,765 genes, n = 117)

| Metric | 1 Baseline | 2 Transformer decoder | 3 Low-rank FMCIB |
|---|---|---|---|
| Pooled mean per-gene r | 0.217 | 0.202 | **0.235** |
| Pooled median per-gene r | 0.215 | 0.193 | **0.227** |
| Mean per-gene Spearman | 0.208 | 0.208 | **0.231** |
| Mean per-gene R² | 0.062 | 0.032 | **0.069** |
| Genes with r > 0 | 90.1% | 89.3% | **93.1%** |
| Genes with r > 0.5 | 5.5% | 5.2% | **6.7%** |
| Fold-mean r (HE2RNA-style: r per fold, averaged) | 0.226 | 0.206 | **0.242** |
| **Significant genes (Holm–Šidák)** | 332 (18.8%) | 282 (16.0%) | **361 (20.5%)** |
| Genes with pooled r > 0.20 | 940 | 852 | **995** |
| Model size | ridge maps onto 20 axes | 6.9M parameters (state dict, decoder frozen) | 48k parameters |

### Paired differences

| Comparison | Δ mean r | 95% CI | Genes improved |
|---|---|---|---|
| Low-rank FMCIB − baseline | **+0.017** | +0.002 to +0.034 | 64.5% |
| Transformer decoder − baseline | −0.015 | −0.061 to +0.032 | 42.8% |
| Low-rank FMCIB − transformer decoder | +0.033 | −0.004 to +0.070 | 63.1% |

### What this shows

- **Only the low-rank FMCIB model beats the clinical baseline, and only narrowly.** The CI excludes 0 and the gain is consistent across genes (64.5% improve), but its size is +0.017 r. The baseline already explains most of what is predictable.
- **The transformer decoder is the weakest of the three, but not clearly.** It is 0.015 r below the clinical-only linear model (CI −0.061 to +0.032) and 0.033 r below the low-rank model (CI −0.004 to +0.070). Neither difference is significant. With 6.9M parameters it does not beat 20 ridge maps on clinical variables.
- **The MLP token projection is used here because it beat the linear one.** A run with `tokenizer.projection: linear` and everything else the same (`outputs/run_1794645052`) gave 0.178 with 211 significant genes. Linear − MLP: −0.024 (95% CI −0.051 to +0.004), with 35% of genes improved.
- **Reproducibility:** re-running model 3 on the refactored code (`outputs/run_1794645719`) gives the same r (0.2345) and gain (+0.0172, same CI). It finds 357 significant genes instead of 361. The difference is Monte Carlo noise in the permutation p-values of genes near the cutoff.
- **The "significance threshold" is not one number.** The permutation test does not assume normality, so a heavy-tailed gene can pass at low r (TRAM1 at r 0.226). Most significant genes have r ≥ 0.34, and every gene with r > 0.38 is significant.

### All genes (genome-wide, closer to HE2RNA's setting)

The same low-rank FMCIB model trained on all genes that pass the filters (`outputs/run_1794571681`; detected in ≥ 70% of train patients and present in TCGA):

| 10,595 genes, n = 117 | Low-rank FMCIB, all genes |
|---|---|
| Pooled mean / median per-gene r | 0.132 / 0.120 |
| Fold-mean r | 0.140 |
| Significant genes (Holm–Šidák, 2.2M permutations) | 421 (4.0%) |
| Genes with pooled r > 0.20 | 2,973 (28%) |

## Comparison with HE2RNA (Schmauch et al. 2020)

| | HE2RNA, TCGA lung (LUAD + LUSC) | Ours, best model (low-rank FMCIB) |
|---|---|---|
| Input | H&E whole-slide image of the **same tissue** that was sequenced | CT (semantic features, radiomics, FMCIB embedding) + clinical |
| Patients / samples | **1,046 slides** (of 8,725 patients pan-cancer; the model was trained on all 28 cancers) | **117** |
| Genes tested | 30,839 (nonzero median expression) | 1,765 HVGs, or 10,595 (all genes that pass the filters) |
| CV | 5-fold, per-gene R averaged over folds; early stopping on 10% of train | 5-fold, pooled out-of-fold (fold-mean also reported); no early stopping |
| Null for significance | the same architecture, **untrained** | **permuted patients** (within folds) |
| Correction | Holm–Šidák per cancer type, α 0.05 | Holm–Šidák, α 0.05 |
| r needed for significance (R_sign) | **0.20** | ≈ 0.34–0.38 (1,765 genes); ≈ 0.37–0.44 (10,595 genes) |
| Significant genes | **15,391 / 30,839 (≈ 50%)** | 361 / 1,765 (20%); 421 / 10,595 (4%) |
| Mean per-gene r | not stated in the text (violin plot only) | 0.235 (HVGs); 0.132 (all genes) |
| Genes with r > 0.20 | ≥ 15,391 (all significant genes clear 0.20) | 995 / 1,765; 2,973 / 10,595 |

### Why HE2RNA has the large advantage

1. **Modality.** H&E is a picture of the sequenced tissue itself: cell types, immune infiltrate, stroma and proliferation are all visible. CT at about 1 mm resolution sees only shape, density and texture. HE2RNA's best-predicted genes are immune, T-cell and cell-cycle genes, i.e. exactly what a slide shows directly.
2. **Sample size sets the bar.** The r needed for significance falls with n. A one-sided t approximation of the first Holm–Šidák step at α 0.05 gives:

   | Setting | r needed |
   |---|---|
   | n = 117, 1,765 genes | 0.37 |
   | n = 117, 30,839 genes | 0.42 |
   | n = 1,046, 30,839 genes | 0.14 (HE2RNA reports R_sign 0.20; their per-fold averaging and untrained-model null differ from this approximation) |

   At n = 117, a gene needs about **2–3 times the correlation** to count as significant. Our 2,973 genes with r > 0.20 would mostly be significant at HE2RNA's sample size, if that r held up.
3. **Training data.** HE2RNA trained one model on about 10,500 slides from all of TCGA, then fine-tuned. Our network sees about 94 patients per fold. TCGA enters only as fixed gene axes, because TCGA has no matching CT.
4. **The null hypotheses differ.** "Better than an untrained network" is a weaker null than "better than shuffled patients". An untrained model can produce correlations near 0 with a narrow spread, so the comparison favours HE2RNA a little more.

### What is fair to claim

- From CT, at n = 117, the best model predicts about 1 in 5 of the 1,765 most variable genes significantly, with mean r 0.235. HE2RNA predicts about half of all genes from histology at n ≈ 1,000.
- The numbers cannot be compared directly. Modality, sample size, gene set and null all differ, and every difference favours HE2RNA. The fairest common ground is the per-gene r distribution: ours has a mean of 0.235 on high-variance genes and 0.13 genome-wide. The HE2RNA text gives no mean r for lung, only the violin plot in its Fig. 2a, so this comparison needs that figure or the supplementary tables.
- Imaging adds only **+0.017 r** beyond clinical variables (model 3 vs model 1). Most of our predictive signal comes from histology, smoking and the other clinical variables, not from the CT.

## Reproduce

```bash
uv run python -m scripts.compare_models \
    --run baseline=outputs/baseline_clinical_1794489420/tcga_pca \
    --run transformer_decoder=outputs/run_1794479360 \
    --run lowrank_fmcib=outputs/run_1794508104 \
    --out outputs/comparison_final
```

```bash
uv run python -m scripts.compare_models --run lowrank_fmcib_allgenes=outputs/run_1794571681 --out outputs/comparison_final/allgenes
```

```bash
uv run python -m scripts.compare_models --run transformer_mlp_proj=outputs/run_1794479360 --run transformer_linear_proj=outputs/run_1794645052 --out outputs/comparison_final/projection
```

Outputs: `summary.csv`, `pairwise.csv`, `thresholds.csv`, `per_gene.csv`, `report.txt` in each folder.

## Ablations (reviewer comment on §4.1 / §4.3, 2026-12-02)

All on the 1,765 shared genes, n = 117, pooled out-of-fold. Full tables (CSV + LaTeX) in
`outputs/comparison_ablation/`; paper appendix tables `tab:abl_k`, `tab:abl_inputs`, `tab:abl_ladder`, `tab:abl_mixer`.

- **k sweep (clinical baseline, TCGA axes):** mean r 0.216–0.221 for k ∈ {5,…,50}. Largest change vs k = 20 is +0.004 at k = 5 (paired CI −0.003 to +0.011); k = 50 − k = 20: −0.000 (−0.002 to +0.002). GSE-train axes: 0.187–0.192 at every k.
- **Inputs (k = 20, TCGA axes):** clinical 0.217 > clinical + semantic + radiomic 0.135 ≈ all 0.132 > semantic + radiomic 0.096. Ridge and GSE-train axes are lower for every input set.
- **Design steps (gain over clinical offset, real / shuffled CT):** s0 +0.015 / −0.113; s1a −0.010 / −0.114; s1b −0.038 / −0.080; s2 +0.000 / −0.131; s3 +0.011 / −0.036; s4 +0.017 [+0.002, +0.034] / −0.031. Only s4 has a CI above 0.
- **Mixer (s4 with everything else fixed), rerun on current code:** attention +0.017 (reproduces s4), mean pooling +0.017, MLP (hidden 206) +0.025. Paired vs attention: mean pooling −0.001 (−0.006 to +0.005), MLP +0.008 (−0.007 to +0.023). The earlier `sweep_configs/attn` attention runs (run_1794573629, run_1794573687) did not reproduce s4 and are superseded.

```bash
sweep_configs/ablation/run_all.sh          # k sweep, semantic+radiomic baseline, mixer runs (~40 min)
uv run python -m scripts.ablation_tables   # tables + outputs/comparison_ablation/ablation_gain.pdf
uv run python -m scripts.compare_models --run attention=outputs/run_1796221190 --run meanpool=outputs/run_1796221522 --run mlp=outputs/run_1796221811 --out outputs/comparison_ablation/mixer_pairwise
uv run python -m scripts.compare_models --run k5=outputs/baseline_clinical_1796221036/tcga_pca --run k20=outputs/baseline_clinical_1796221093/tcga_pca --run k50=outputs/baseline_clinical_1796221156/tcga_pca --out outputs/comparison_ablation/k_pairwise
```
