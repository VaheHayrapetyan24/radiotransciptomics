# Features

## Gene-decoder pretraining on TCGA lung RNA-seq

**Status:** implemented and smoke-tested on synthetic data. Not yet run on real TCGA data.

### What and why

The model maps CT tokens to 1,000 genes using about 100 training patients (GSE103584). The gene side has to learn how genes co-vary from those same patients:

- `gene_queries`
- `decoder_layers`
- `decoder_norm`
- `output_head`

TCGA has about 1,000 lung tumours with RNA-seq but no matching AIM/CT features. So we **pretrain only the gene side** on TCGA expression, then attach it to the CT encoder. This is the same "learn the expression structure from a large public cohort, then map imaging onto it" idea as Gevaert et al. 2012 [1] and the metagenes of Zhou et al. 2018 [2]. Here the structure is learned by a neural decoder instead of clustering.

HE2RNA [3] used this TCGA RNA-seq together with H&E slides. Only the RNA-seq part is relevant here; whole-slide images can't help a CT encoder.

### How

**Stage A — masked-expression autoencoder** (`pretrain_gene_decoder.py`, TCGA only)

```
TCGA expression (50% of genes masked) ──RNAEncoder──► K=8 latent tokens ──GeneDecoder──► expression
```

- The input is `[x·keep, keep]`. The loss is MSE on the masked genes only. This is masked-autoencoder pretraining [4], applied to genes as in masked gene modelling [5].
- Each step decodes a random subset of 1,000 of the V=4,000 vocabulary genes. That is the downstream HVG count, and it keeps memory bounded. The decoder has no gene-position encoding, so any subset is valid.
- `GeneDecoder` is built from `configs/config.yaml → model.*` and uses the same attribute names as `RadiogenomicsTransformer`, so the weights transfer 1:1.
- Gene vocabulary: the 4,000 most variable TCGA genes that pass the `data.min_detected_frac` filter and whose symbol also appears in GSE103584. Only GSE gene *names* are used, never GSE values, so nothing from the test folds can leak in.
- A 10% TCGA patient hold-out is used only for logging, never for model selection. Training runs for a fixed number of epochs (default 300).

**Stage B — fine-tuning on GSE103584** (`train.py` with `gene_pretraining.checkpoint` set)

```
CT tokens [+ image token] ─► encoder ─► LatentBridge (K learned queries, cross-attention) ─► pretrained decoder ─► genes
```

- `LatentBridge` is a Perceiver-style latent read-out [6]. It turns the T CT tokens into the K-token memory the decoder saw during pretraining.
- **Alignment loss:** `alignment_weight · MSE(bridge latents, frozen RNAEncoder(train patient's RNA))`. This is computed per fold for **train patients only** (`models/gene_decoder.py:compute_latent_targets`). The CT side gets a dense K×d target in addition to the 1,000 noisy genes. It is a regression variant of cross-modal latent alignment (cf. CLIP [7]).
- Gene queries are copied **by gene symbol**. `restrict_hvg_to_vocab: true` picks each fold's HVGs from the vocabulary only, so every query is pretrained.
- The pretrained decoder gets its own learning rate (`decoder_learning_rate`). It can optionally be frozen (`freeze_decoder`); gene queries always stay trainable.
- Attention maps are still reported per CT token: gene→latent attention is multiplied by latent→token attention.

### Data harmonisation (TCGA → GSE103584)

| Step | Choice |
|---|---|
| Unit | Xena `star_fpkm` (log2(FPKM+1)) is converted back to linear FPKM. GSE103584 values look FPKM-scale (median ≈ 6, 95th percentile ≈ 63); this is not confirmed in the GEO metadata. |
| Detection floor | TCGA values below the smallest detected GSE value (0.123) are set to 0. This mimics GSE's "NA = not detected" handling. |
| Transform | `log_{rnaseq_log_base}(x+1)`, the same as GSE. Then each gene is z-scored **within each dataset** (TCGA training set during pretraining; each fold's GSE train patients during fine-tuning). |
| Samples | Primary tumour (barcode type `01`) only, one per patient, LUAD + LUSC. |
| Genes | Ensembl → symbol through the GENCODE v36 probemap; duplicated symbols keep the highest-mean ID. The GSE file uses older symbols, so renamed genes are dropped. The script logs the overlap. |

### Run

```bash
python preprocessing/prepare_tcga_rnaseq.py --download   # ~310 MB → data/tcga_raw, writes data/tcga_lung/tcga_lung_fpkm.npz
python pretrain_gene_decoder.py                           # → pretrained_models/gene_decoder_tcga_lung.pt
# then in configs/config.yaml: gene_pretraining.checkpoint: "pretrained_models/gene_decoder_tcga_lung.pt"
python train.py
```

After changing `model.d_model`, `nhead`, `num_decoder_layers` or `dim_feedforward`, re-run the pretraining; the loader refuses a mismatched checkpoint.

### Files

- `models/gene_decoder.py`: `GeneDecoder`, `RNAEncoder`, `LatentBridge`, `compute_latent_targets`
- `preprocessing/prepare_tcga_rnaseq.py`: download and harmonise TCGA
- `utils/tcga.py`: load the harmonised TCGA matrix (shared with `baseline.py`)
- `pretrain_gene_decoder.py`: Stage A
- Changes for Stage B:
  - `models/radiogenomics_transformer.py`: bridge, loading by gene name
  - `utils/data_utils.py`: vocabulary restriction, latent targets
  - `utils/losses.py`: alignment term
  - `utils/trainer.py`: decoder learning-rate group
  - `train.py`
  - `configs/config.yaml → gene_pretraining`

### Caveats

- Platform shift (Stanford RNA-seq vs the TCGA STAR pipeline) is handled only by per-dataset z-scoring and the detection floor.
- In GSE103584, per-patient column sums range from 4×10⁵ to 4×10⁹, with a maximum value of 2.2×10⁹. A few samples look badly scaled or contain outlier values. Check this before trusting any gene-level result.
- The comparison that matters is with vs without pretraining, on the same folds, using the pooled permutation test. See "Baselines" below.

## Baselines (`baseline.py`)

These use the same folds, HVG selection (including `restrict_hvg_to_vocab`), scaling and pooled permutation test as `train.py`. They use tabular features only, with no CT patches.

| Model | What it does |
|---|---|
| `ridge` | Ridge regression per gene, with alpha chosen by leave-one-out CV on the training set. |
| `pls` | Partial least squares (PLS) regression with `--pls-components` components. |
| `tcga_pca` | **Low-rank head.** The top `--pca-components` (20) PCA axes of TCGA expression are fixed. Ridge predicts each patient's scores on those axes, which are then projected back to genes. This is the linear analogue of the pretrained gene decoder [1, 2]. |
| `gse_pca` | The same low-rank head, but with axes fitted on the fold's GSE **training** patients. This is a control: does TCGA's gene structure beat the cohort's own? |

| `--feature-set` | Features |
|---|---|
| `tokenizer` | Enabled tokenizer groups, i.e. what the transformer sees (default). |
| `clinical` | The `clinical_*` groups only: age, sex, smoking, histology, invasion, EGFR/KRAS/ALK. **No imaging.** |
| `imaging` | Everything except `clinical_*`: semantic CT features and radiomics. |
| `all` | Every feature column. |

```bash
python baseline.py --models ridge pls tcga_pca gse_pca                 # tokenizer features
python baseline.py --feature-set clinical --models ridge tcga_pca gse_pca
python baseline.py --feature-set imaging  --models ridge tcga_pca gse_pca
```

Each run writes `outputs/baseline_<feature-set>_<ts>/comparison.csv`.

### First results (2026-11-12)

Setup: 5-fold CV, 117 patients, 818 genes, pooled within-fold permutation test (100k permutations) with Holm–Šidák correction.

| Features | ridge r / sig | tcga_pca r / sig | gse_pca r / sig |
|---|---|---|---|
| clinical only | 0.172 / 195 | **0.244 / 228** | 0.229 / 232 |
| imaging only | 0.069 / 53 | 0.128 / 78 | 0.134 / 84 |
| tokenizer (both) | 0.087 / 70 | 0.176 / 152 | 0.175 / 162 |

r is the pooled mean per-gene Pearson r; sig is the number of significant genes. PLS (tokenizer features): r = 0.001, 1 significant gene.

For comparison, the transformer with the TCGA-pretrained decoder (`run_1794475933`) reached pooled r 0.218 with 199/799 significant genes. With the decoder frozen (`run_1794476836`) it reached 0.215 with 200/799. Those runs used `val_frac` 0.10, so they don't share the baselines' exact training sets or gene set.

What this shows so far:

- **Clinical variables alone, through a linear low-rank head, match or beat every model that also sees imaging.** Adding the imaging features to ridge or the PCA heads makes them *worse*: the extra features add variance without adding signal at n≈117.
- Imaging alone carries some signal (78–84 significant genes). Some of it may be imaging standing in for histology or smoking.
- The low-rank heads roughly double ridge's per-gene r. TCGA axes and the cohort's own axes perform about the same, so with linear models TCGA's structure adds no clear gain beyond regularisation.

### Transformer ablation: clinical-only vs all tokens (2026-11-12)

Both runs use the baselines' folds and training sets (`val_frac: 0`, 818 genes) and the TCGA-pretrained, frozen decoder with the alignment loss.

| Run | Inputs | Pooled r | Significant |
|---|---|---|---|
| `run_1794477841` | clinical tokens only, no CT patch | 0.198 | 183 |
| `run_1794478129` | all tokens + CT patch | 0.234 | 227 |
| linear `tcga_pca`, clinical (reference) | clinical only | 0.244 | 228 |

Paired comparison: patients resampled within folds (2,000 bootstrap samples); the difference is in mean per-gene r.

- **transformer all − transformer clinical:** +0.036 (95% CI −0.008 to +0.081). All tokens win on 66% of genes.
- **transformer all − linear clinical:** −0.009 (95% CI −0.050 to +0.031). The transformer wins on 45% of genes.
- **linear clinical − transformer clinical:** +0.046 (95% CI +0.018 to +0.075). The linear model wins on 78% of genes.

What this shows:

- Within the transformer, adding CT is associated with a gain, but the CI includes 0. With n=117 this is suggestive, not established.
- The transformer **makes poorer use of the clinical variables** than a linear low-rank model does; this is the only clearly significant difference.
- The full transformer is statistically indistinguishable from the clinical-only linear model. There is **no evidence yet that CT adds information beyond clinical/pathology variables**.
- Possible next steps:
  - Give the transformer a linear clinical shortcut (predict the residual after the clinical low-rank model), then test whether CT explains the residual.
  - Run the imaging-shuffle control (`shuffle_patch_map` in `train.py`).

### Re-run at 2,000 HVGs (2026-11-12)

`n_hvg: 2000` (1,765 genes in the pooled set), transformer trained for 150 epochs; otherwise the same as above. The baselines were re-run at the same setting, so all rows share folds, patients and genes.

| Run | Inputs | Pooled r | Significant |
|---|---|---|---|
| `run_1794479360` (transformer) | all tokens + CT patch | 0.202 | 282 |
| `baseline_all_1794489066` `tcga_pca` | all features | 0.132 | 157 |
| `baseline_tokenizer_1794489448` `tcga_pca` | tokenizer features | 0.135 | 173 |
| `baseline_clinical_1794489420` `tcga_pca` | clinical only | 0.217 | 332 |

Paired patient bootstrap (within folds, 2,000 samples; difference in mean per-gene r):

- **transformer − linear all features:** +0.070 (95% CI +0.004 to +0.124). The transformer wins on 72% of genes.
- **transformer − linear tokenizer:** +0.067 (95% CI +0.009 to +0.117). The transformer wins on 71% of genes.
- **transformer − linear clinical:** −0.015 (95% CI −0.063 to +0.030). The transformer wins on 43% of genes.
- **linear clinical − linear all features:** +0.085 (95% CI +0.028 to +0.136).

What this shows: the transformer handles the noisy imaging columns much better than ridge does, because adding them *hurts* the linear model. But the transformer still does not beat clinical variables alone, so the conclusion from the 1,000-HVG ablation stands.

## Clinical-residual model (`residual:` in `configs/config.yaml`)

**What:** prediction = **linear clinical offset** + **network output**. The offset is the `tcga_pca` low-rank ridge fitted on clinical features only. It is fixed, not trained with the network. The network therefore only gets credit for expression the clinical model misses. This directly tests whether CT (semantic, radiomic or patch) adds information beyond clinical variables, in the same spirit as testing incremental value over a clinical model [12].

**How:**

- Per fold, preprocessing (HVGs, scaling) is fitted on train as usual.
- Test offset: the low-rank ridge fitted on all train patients. This is identical to the `tcga_pca` clinical baseline, so "offset alone" reproduces it exactly (0.2173).
- Train offset: **cross-fitted** (`inner_folds`: 5), so each patient's offset comes from a model that did not see them. An in-sample fit would leave train residuals that are smaller than test residuals, and the network would learn to undo the offset's overfit.
- The loss is on the total prediction. The runner, the attention analysis and the saved predictions all include the offset.
- The network still sees every enabled token, clinical ones included. Disable the `clinical_*` groups in `tokenizer.feature_groups` to force it onto imaging only.
- Outputs:
  - `residual_gain.txt`: pooled mean per-gene r of offset + network vs offset alone, with a paired patient bootstrap within folds.
  - `residual_gain_per_gene.csv`
  - `fold_*/offset_predictions.csv`

**Config:** `enabled`, `feature_set` (clinical), `axes` (`tcga` | `gse`), `pca_components` (20), `inner_folds` (5), `tcga_path`, `n_bootstrap` (2000).

**Files:**

- `utils/lowrank.py`: `LowRankRidge`, `TCGAAxes`, `feature_idx` and `clinical_offsets`. Moved out of `baseline.py`, which now imports them.
- `train.py`: `make_offset_fn`, `residual_gain`.
- `utils/data_utils.py`: `offsets` / `offset_fn`.
- `utils/runner.py`, `utils/attention_analysis.py`: add the offset to the prediction.

**Run:** set `residual.enabled: true` and run `python train.py`.

### First result (2026-11-12, `outputs/run_1794489791`)

Setup: all tokens + CT patch, 2,000 HVGs (1,765 pooled genes), 150 epochs, frozen pretrained decoder; otherwise the same as `run_1794479360`.

| | Pooled mean per-gene r | Significant |
|---|---|---|
| Offset alone (= `tcga_pca`, clinical) | 0.217 | 332 |
| Offset + network | 0.228 | 331 |

- **Gain:** +0.011 (95% CI −0.030 to +0.054). It improves 50.7% of genes.
- **Per-gene gains:** SD 0.098, which is about what you expect from noise at n=117 (1/√117 ≈ 0.092). Gains and losses are roughly symmetric: 279 genes gain more than 0.1 and 207 lose more than 0.1.
- The largest gains are extracellular-matrix / stromal genes (FBN1, COL15A1, DPT, COL6A1, EMILIN1). That is biologically plausible for CT, but it is **a hypothesis, not a finding**: it is the top of 1,765 noisy differences.
- What this shows: residual learning removes the transformer's clinical deficit (it now matches or slightly exceeds the clinical model instead of trailing it). But **there is still no evidence that CT explains the clinical residual.**

### Datasets

- **GSE103584 / NSCLC Radiogenomics** (downstream, 130 patients):
  - GEO: <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE103584>
  - TCIA: <https://www.cancerimagingarchive.net/collection/nsclc-radiogenomics/>
  - Bakr et al. [8]
- **TCGA-LUAD / TCGA-LUSC RNA-seq, STAR FPKM** (pretraining), from the UCSC Xena GDC hub [9]:
  - <https://xenabrowser.net/datapages/?hub=https://gdc.xenahubs.net:443>
  - Files: <https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-LUAD.star_fpkm.tsv.gz>, <https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-LUSC.star_fpkm.tsv.gz>, <https://gdc-hub.s3.us-east-1.amazonaws.com/download/gencode.v36.annotation.gtf.gene.probemap>
  - Original source: NCI GDC, <https://portal.gdc.cancer.gov/>. Cohort papers: [10] (LUAD), [11] (LUSC).

### References

1. Gevaert O. et al. Non–small cell lung cancer: identifying prognostic imaging biomarkers by leveraging public gene expression microarray data. *Radiology* 264(2):387–396 (2012). <https://doi.org/10.1148/radiol.12111607>
2. Zhou M. et al. Non–small cell lung cancer radiogenomics map identifies relationships between molecular and imaging phenotypes with prognostic implications. *Radiology* 286(1):307–315 (2018). <https://doi.org/10.1148/radiol.2017161845>
3. Schmauch B. et al. A deep learning model to predict RNA-Seq expression of tumours from whole slide images (HE2RNA). *Nat. Commun.* 11:3877 (2020). <https://doi.org/10.1038/s41467-020-17678-4>
4. He K. et al. Masked autoencoders are scalable vision learners. *CVPR* (2022). <https://arxiv.org/abs/2111.06377>
5. Theodoris C.V. et al. Transfer learning enables predictions in network biology (Geneformer). *Nature* 618:616–624 (2023). <https://doi.org/10.1038/s41586-023-06139-9>
6. Jaegle A. et al. Perceiver: general perception with iterative attention. *ICML* (2021). <https://arxiv.org/abs/2103.03206>
7. Radford A. et al. Learning transferable visual models from natural language supervision (CLIP). *ICML* (2021). <https://arxiv.org/abs/2103.00020>
8. Bakr S. et al. A radiogenomic dataset of non-small cell lung cancer. *Sci. Data* 5:180202 (2018). <https://doi.org/10.1038/sdata.2018.202>
9. Goldman M.J. et al. Visualizing and interpreting cancer genomics data via the Xena platform. *Nat. Biotechnol.* 38:675–678 (2020). <https://doi.org/10.1038/s41587-020-0546-8>
10. The Cancer Genome Atlas Research Network. Comprehensive molecular profiling of lung adenocarcinoma. *Nature* 511:543–550 (2014). <https://doi.org/10.1038/nature13385>
11. The Cancer Genome Atlas Research Network. Comprehensive genomic characterization of squamous cell lung cancers. *Nature* 489:519–525 (2012). <https://doi.org/10.1038/nature11404>
12. Pencina M.J., D'Agostino R.B. Sr, D'Agostino R.B. Jr, Vasan R.S. Evaluating the added predictive ability of a new marker: from area under the ROC curve to reclassification and beyond. *Stat. Med.* 27:157–172 (2008). <https://doi.org/10.1002/sim.2929>
