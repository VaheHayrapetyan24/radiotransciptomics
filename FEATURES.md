# Features

The final side-by-side evaluation of the main models is in [results.md](results.md).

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
uv run python -m scripts.preprocessing.prepare_tcga_rnaseq --download   # ~310 MB → data/tcga_raw, writes data/tcga_lung/tcga_lung_fpkm.npz
uv run python -m scripts.pretrain_gene_decoder                           # → pretrained_models/gene_decoder_tcga_lung.pt
# then in configs/config.yaml: gene_pretraining.checkpoint: "pretrained_models/gene_decoder_tcga_lung.pt"
uv run python train.py
```

After changing `model.d_model`, `nhead`, `num_decoder_layers` or `dim_feedforward`, re-run the pretraining; the loader refuses a mismatched checkpoint.

### Files

(Paths as of the 2026-11-13 refactor; see README.md for the layout.)

- `models/gene_decoder.py`: `GeneDecoder`, `RNAEncoder`, `LatentBridge`, `compute_latent_targets`
- `scripts/preprocessing/prepare_tcga_rnaseq.py`: download and harmonise TCGA
- `utils/data/tcga.py`: load the harmonised TCGA matrix (shared with `scripts/baseline.py`)
- `scripts/pretrain_gene_decoder.py`: Stage A
- Stage B:
  - `models/radiogenomics_transformer.py`: bridge, loading by gene name
  - `utils/data/preprocessing.py`: vocabulary restriction; `utils/experiment.py`: latent targets
  - `utils/training/losses.py`: alignment term
  - `utils/training/trainer.py`: decoder learning-rate group
  - `configs/config.yaml → gene_pretraining`

### Caveats

- Platform shift (Stanford RNA-seq vs the TCGA STAR pipeline) is handled only by per-dataset z-scoring and the detection floor.
- In GSE103584, per-patient column sums range from 4×10⁵ to 4×10⁹, with a maximum value of 2.2×10⁹. A few samples look badly scaled or contain outlier values. Check this before trusting any gene-level result.
- The comparison that matters is with vs without pretraining, on the same folds, using the pooled permutation test. See "Baselines" below.

## Baselines (`scripts/baseline.py`)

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
uv run python -m scripts.baseline --models ridge pls tcga_pca gse_pca                 # tokenizer features
uv run python -m scripts.baseline --feature-set clinical --models ridge tcga_pca gse_pca
uv run python -m scripts.baseline --feature-set imaging  --models ridge tcga_pca gse_pca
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
  - Run the imaging-shuffle control (`imaging.shuffle_control`, `utils/data/controls.py`).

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

**Config:** `enabled`, `feature_set` (clinical), `pca_components` (20), `inner_folds` (5), `tcga_path`, `n_bootstrap` (2000). (The `axes: gse` option was removed in the 2026-11-13 refactor; the axes are always TCGA's.)

**Files** (paths as of the 2026-11-13 refactor):

- `utils/residual.py`: `LowRankRidge`, `feature_idx`, `clinical_offsets`, `make_fold_axes_fn` (formerly `train.make_offset_fn`), `residual_gain`. `TCGAAxes` is in `utils/data/tcga.py`.
- `utils/data/datasets.py`: `offsets` / `fold_axes_fn`.
- `utils/training/engine.py`, `utils/evaluation/attention.py`: add the offset to the prediction.

**Run:** set `residual.enabled: true` and run `uv run python train.py`.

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

### Imaging-only network and imaging-shuffle control (2026-11-12)

Two new options:

- `residual.network_inputs: imaging` disables the `clinical_*` token groups for the network. The clinical columns are then used **only** by the offset.
- `imaging.shuffle_control: true` gives every patient another patient's CT patch **and** non-clinical feature columns (one random derangement over 149 columns). Clinical columns and expression stay paired. Shuffling the patch alone would not be enough, because the semantic and radiomic tokens come from the same scan.

**Two metrics, both pooled out-of-fold and within-fold centred:**

- **total r:** mean per-gene r of offset + network vs expression.
- **residual r:** mean per-gene r between the network's own output and what the offset misses (target − offset). Since `residual_gain` now reports this, it appears in `residual_gain.txt` and `residual_gain_per_gene.csv`.

| Run | Network inputs | Total r | Gain over offset | Residual r (95% CI) | Genes with residual r > 0 | Significant |
|---|---|---|---|---|---|---|
| `run_1794489791` | all tokens + CT | 0.228 | +0.011 (−0.030 to +0.054) | +0.103 (+0.054 to +0.149) | 79% | 331 |
| `run_1794491036` | imaging tokens + CT only | **0.233** | +0.015 (−0.022 to +0.055) | **+0.107 (+0.063 to +0.149)** | 80% | **358** |
| `run_1794491948` | imaging, **shuffled** | 0.104 | −0.113 (−0.155 to −0.073) | −0.077 (−0.123 to −0.033) | 23% | 105 |

Paired bootstrap, real minus shuffled imaging: residual r +0.18 (95% CI +0.12 to +0.25); total r +0.13 (95% CI +0.08 to +0.18).

What this shows:

- **The network's output, from imaging alone, tracks what the clinical model misses.** Residual r is about +0.11, positive for 80% of genes, and the CI excludes 0.
- With shuffled imaging the same pipeline gives **−0.08**, not 0: a network that memorises the training patients is anti-correlated out of fold. So the right null is the shuffled run, and real CT beats it by a wide margin.
- **Real CT carries expression information beyond the linear clinical model.** This is the first positive evidence for it.
- The total-r gain is still small and not significant. The network's output is noisy, so adding it at full weight mostly cancels its useful part.
- Caveats:
  - "Beyond the *linear* clinical model" is not the same as "beyond the clinical information". Imaging features such as tumour size and shape partly encode stage nonlinearly.
  - Per-gene significance of the residual r is untested.
  - Each condition was run once (one seed).
- Possible next steps:
  - A learned per-gene weight (gate) on the network output, initialised at 0, so noisy genes stay at the clinical prediction.
  - A per-gene permutation test of the residual r against the shuffled null.
  - Repeat with 2–3 seeds and shuffle derangements.

## Architecture switches (2026-11-12)

**Status:** implemented, and the ablation ladder has been run (results under "Ablation results" below). Best configuration: low-rank head + small preset + FMCIB token, gain +0.017 over the clinical offset (95% CI +0.002 to +0.034), one seed.

**Why:** about 93 training patients per fold against roughly 2 million trainable parameters, while the best model so far is a ridge regression onto 20 fixed gene axes. The switches move the network toward that prior and fix two wiring problems of the residual mode. Every default keeps the previous behaviour, with one exception (the alignment loss in residual mode, below).

| Switch | Default | What it does |
|---|---|---|
| `residual.alignment_weight` | `0.0` | Alignment loss weight **in residual mode**. It replaces `gene_pretraining.alignment_weight` there. |
| `model.residual_gate` | `false` | Decoder head, residual mode: the output is multiplied by a per-gene gate that starts at 0. |
| `training.gate_learning_rate` | `5e-3` | Learning rate of that gate. |
| `model.head` | `decoder` | `lowrank`: the network predicts scores on the fixed gene axes instead of one value per gene. |
| `tokenizer.projection` | `mlp` | `linear`: each token group is projected with Linear → LayerNorm. |
| `training.drop_last` | `true` | `false`: keep the last incomplete training batch when it holds at least half a batch. |
| `imaging.encoder` | `cnn` | `fmcib` / `ctfm`: the CT enters as frozen FMCIB / CT-FM features instead of the 64³ patch. |

### 1. Residual-mode wiring

- **Alignment loss off in residual mode.** Its targets are RNA-encoder latents of the *full* expression. In residual mode the offset already explains the clinical part, so the loss pushed the network to predict it again. `train.py` now uses `residual.alignment_weight` (default 0) when `residual.enabled` is true, and logs a warning that `gene_pretraining.alignment_weight` is ignored.
  - **This changes the default of residual runs.** The residual runs above (`run_1794489791`, `run_1794491036`, `run_1794491948`) had the alignment loss on; set `residual.alignment_weight: 1.0` to reproduce them.
- **Residual gate** (`model.residual_gate: true`). prediction = offset + gate ⊙ network, with one gate value per gene, initialised to 0. The model therefore starts exactly at the clinical offset, and a gene only moves away from it when the training loss supports that. This is the zero-initialised residual branch of ReZero [14].
  - The gate has its own learning rate. At the base rate (5e-5) a single scalar per gene would reach about 0.02 in the 750 steps of a run and the network would stay switched off.
  - Smoke test: after 2 epochs offset + network is 0.2174 against 0.2173 for the offset alone, so the start point is right.

### 2. Low-rank head (`model.head: lowrank`)

```
tokens ─► encoder ─► mean over tokens ─► LayerNorm ─► Linear(d, k) ─► scores s ─► (s ⊙ scale) @ W ─► genes
```

- W (k × G) are the **fixed** TCGA gene axes that the clinical offset uses: `residual.pca_components` (20), `residual.tcga_path`. These keys are read even when `residual.enabled` is false.
- `scale` is the train-set standard deviation of the target's scores on each axis (of target − offset in residual mode), so the linear layer works with unit-scale outputs.
- In residual mode the linear layer is zero-initialised: offset + network starts at the offset, as with the gate.
- It replaces the gene queries (G × d), the decoder and the latent bridge. It is the non-linear counterpart of the `tcga_pca` baseline: same axes, a transformer instead of ridge for the map from tokens to scores [1, 2].
- `gene_pretraining.checkpoint` is then used only for the gene vocabulary (`restrict_hvg_to_vocab`), so the gene set stays the same as in the decoder runs. No alignment loss.
- No gene→token attention maps: the attention analysis is skipped for this head.

### 3. Smaller input side

- `tokenizer.projection: linear` replaces the per-group MLP.
- With the low-rank head, `d_model` is no longer fixed by the pretrained decoder. The pretrained CT encoder keeps its own output width (256); when `d_model` differs, a trainable Linear + LayerNorm adapter maps it to `d_model`.
- Small preset: `d_model: 64`, `nhead: 4`, `dim_feedforward: 128`, `tokenizer.projection: linear`, `training.weight_decay: 1e-2`, `training.batch_size: 32`, `training.drop_last: false`.
  - `drop_last: false` matters with batch 32: of the 93–94 train patients, `drop_last: true` would leave 29–30 out of every epoch.

- **Open: learning rate.** One diagnostic run of the small preset (residual mode, imaging-only inputs, 150 epochs, `learning_rate` 5e-5) lowered the train loss only from about 0.88 to 0.80 in every fold. With 3 steps per epoch the network may still be under-trained at this rate. It reached total r 0.228 against 0.217 for the offset (gain +0.011, 95% CI −0.008 to +0.028 from 200 bootstraps; residual r +0.05). It has no shuffled twin, so this says nothing yet about CT.
  - There is no validation split, so a learning rate chosen by the pooled test r would be selected on the test folds. Fix it in advance, or choose it by inner cross-validation on the train patients.

Trainable parameters (2,000 HVGs, imaging-only network inputs, CT patch):

| Configuration | Trainable parameters |
|---|---|
| decoder head (frozen pretrained decoder) + gate | 2,277,328 |
| low-rank head, `d_model` 256 | 1,238,804 |
| low-rank head, small preset | 63,508 |
| low-rank head, small preset, FMCIB token | 48,148 |

### 4. FMCIB features as the CT input (`imaging.encoder: fmcib`)

**What:** FMCIB [13] is a 3D wide-ResNet50 foundation model pretrained on 11,467 CT lesions. It gives one 4096-d vector per tumour. Here it replaces the 64³ patch and the rotation-pretrained `CTImageEncoder`.

**Why:** the rotation pretext task mostly rewards orientation and shape cues, and the 64³ patch is a bounding box resized to a fixed grid, which removes the absolute size of the tumour.

**How:**

- **Crops** (`scripts/preprocessing/precompute_fmcib.py`, step 1): a 50 mm cube at 1 mm isotropic spacing around the centroid of the segmentation mask, (z, y, x) order, scaled (HU + 1024) / 3072, air outside the scan. This is FMCIB's own preprocessing; the absolute tumour size is kept.
  - Done: `data/fmcib_crops/` holds 117 crops, one for every patient in the modelling set. All seeds come from masks (69 3D Slicer, 48 ePAD); `seeds.csv` lists them.
  - The DICOM folders are packed in `R01-xxx.zip`. The script unpacks one patient's CT series and mask at a time into a temporary folder.
- **Features** (step 2): the network is rebuilt with `monai` exactly as the FMCIB package builds it, and the published weights are loaded with a check that every parameter is found.
  - Needs `uv pip install --no-deps "monai==1.4.0"` and `model_weights.torch` (738 MB, <https://zenodo.org/records/10528450>, kept in `pretrained_models/fmcib/`, which is git-ignored).
  - The FMCIB package itself is not used: installing it would downgrade numpy, pandas, scipy and pydicom in this environment.
  - Done: `data/fmcib_features.csv`, 117 patients × 4096. All 322 weight tensors were found in the checkpoint. No unit is constant, and 16 components explain about 80% of the variance.
  - Plausibility check: the first component correlates with log tumour volume (|r| = 0.74) and with the maximum 3D diameter (0.73), so the features do carry the size that the 64³ patch removes.
- **In the model:** per fold, the features are z-scored and reduced to `imaging.fmcib_pca` (16) principal components, both fitted on the train patients (`utils/data/fmcib.py`). The components are appended to the feature matrix and form one token group, `ct_fmcib`. No CT patches are loaded.
- `imaging.shuffle_control` deranges the FMCIB features together with the other imaging columns.

**Caveat:** a tumour larger than 50 mm fills the whole crop (seen for R01-054 and R01-112), so its outline is not visible to FMCIB.

### 5. CT-FM features as the CT input (`imaging.encoder: ctfm`)

**What:** CT-FM [huggingface.co/project-lighter/ct_fm_feature_extractor, Pai et al. 2025] is monai's `SegResEncoder` (77.8M parameters) pretrained with intra-sample SimCLR on 148k whole CT scans from IDC. It gives a 512-d vector. It replaces FMCIB in the best model; everything after the features is unchanged (same per-fold z-score + PCA to `imaging.fmcib_pca` = 16 components, same `ct_fmcib` token, same shuffle control).

**Why:** the FMCIB token adds nothing measurable in the occlusion attribution of `run_1794508104` (drop −0.0004, CI −0.0035 to +0.0026). CT-FM is newer, larger and trained on about 13× more scans.

**Input geometry** (from the CT-FM repository's `experiments/fm` configs):

| | FMCIB | CT-FM |
|---|---|---|
| Orientation | (z, y, x) | SPL. Our (z, row, col) arrays are already SPL: slices are sorted by ascending z (superior), rows go posterior, columns go to the patient's left |
| Spacing | 1 × 1 × 1 mm | 3 × 1 × 1 mm (z, y, x) |
| Crop | 50³ voxels (50 mm cube) | 32 × 128 × 128 voxels (96 × 128 × 128 mm), the pretraining patch; every axis divisible by 16 |
| Intensity | (HU + 1024) / 3072, clipped below | HU clipped to [−1024, 2048], scaled to [0, 1] (the same scale, also clipped above) |
| Output | 4096-d pooled | last stage (512, 2, 8, 8), averaged |

**How** (`scripts/preprocessing/precompute_ctfm.py`):

- **Crops** (step 1): one crop per patient at the pretraining geometry, centred on the tumour-mask centroid (same seeds as FMCIB, through the shared `load_ct_seed_and_mask`), plus the mask resampled onto the same grid (linear, thresholded at 0.5). → `data/ctfm_crops/<pid>.npy`, `<pid>_mask.npy`, `seeds.csv`.
- **Features** (step 2): the encoder is rebuilt from the repository's `config.json` with monai 1.4.0's `SegResEncoder`, and `model.safetensors` is loaded with a check that every parameter is found. `lighter_zoo` is not used. Needs `uv pip install safetensors` and the weights (311 MB, `--download`, kept in `pretrained_models/ctfm/`, git-ignored). Three feature sets come from the one crop:
  - `data/ctfm_ctx_features.csv`: full crop, global average of the 2 × 8 × 8 last stage (exactly the pretraining geometry).
  - `data/ctfm_tight_features.csv`: centre 16 × 64 × 64 voxels (48 × 64 × 64 mm), global average of the 1 × 4 × 4 last stage; a field of view close to FMCIB's.
  - `data/ctfm_maskpool_features.csv`: full crop, last stage averaged with weights equal to the fraction of tumour voxels in each cell (global average when a patient has no mask).
- **In the model:** `imaging.encoder: ctfm` reads `imaging.ctfm_features` (default `ctx`). Example config: `configs/examples/residual_lowrank_small_ctfm.yaml`.
- **No PCA** (`imaging.fmcib_pca: 0`, FMCIB or CT-FM): the full vector is z-scored on each fold's train patients and goes directly into the token's Linear → LayerNorm, as columns `fmcib_f0..D-1`. The token projection grows from 64 × 16 to 64 × 512 (CT-FM; 79,892 trainable parameters in total, against 48,148 with PCA) or 64 × 4096 (FMCIB; 309,268 in total).

**Caveats:**
- z is resampled to 3 mm, coarser than most of these scans (0.6–2.5 mm slices). This matches pretraining but blurs small tumours along z.
- With `ctx`, a 30 mm tumour covers only a few of the 128 last-stage cells, so the global average is mostly surrounding lung. `tight` and `maskpool` are there for that reason.
- All 161 weight tensors loaded. Unlike FMCIB (PC1 vs log tumour volume |r| 0.74), no CT-FM top-3 component tracks the mask volume (|r| ≤ 0.26).

**Results (2026-11-24),** same config as `run_1794508104` except the encoder (2,000 HVGs → 1,765 genes, same folds, seed 42). The offset alone gives r 0.2173. A rerun of the FMCIB config with the current code (`run_1795515979`) reproduces r 0.2345 exactly. Δ vs FMCIB and real − shuffled come from `scripts/compare_models.py` (2,000 paired within-fold patient bootstraps, `outputs/comparison_ctfm/`):

| CT token | Run (real / shuffled) | r, offset + net | Gain (95% CI) | Genes improved | Δ vs FMCIB (95% CI) | Real − shuffled (95% CI) |
|---|---|---|---|---|---|---|
| FMCIB | `run_1794508104` / `run_1794508270` | 0.2345 | +0.017 (+0.002, +0.034) | 64.5% | — | +0.048 (+0.028, +0.069) |
| CT-FM ctx | `run_1795515030` / `run_1795515185` | 0.2316 | +0.014 (−0.002, +0.030) | 62.0% | −0.003 (−0.007, +0.002) | +0.044 (+0.023, +0.065) |
| CT-FM tight | `run_1795515341` / `run_1795515501` | 0.2340 | +0.017 (+0.002, +0.032) | 64.9% | −0.001 (−0.006, +0.005) | +0.042 (+0.022, +0.063) |
| CT-FM maskpool | `run_1795515659` / `run_1795515820` | 0.2354 | +0.018 (+0.003, +0.034) | 66.5% | +0.001 (−0.004, +0.005) | +0.040 (+0.019, +0.062) |

**Reading:** CT-FM does not beat FMCIB. All three variants lie within ±0.003 of FMCIB, with CIs about ±0.005 around 0. Each beats its shuffled twin by about the same margin as FMCIB. Among the variants, maskpool is slightly ahead of ctx (+0.004, CI +0.000 to +0.008), so pooling over the tumour helps a little over the whole 96 × 128 × 128 mm window. The CT foundation model is not the bottleneck. With 117 patients, the 16-PC token carries about the same information whichever encoder produces it.

On the all-genes MSE setup of `configs/examples/residual_lowrank_small_fmcib.yaml` (`run_1795511994`–`run_1795513864`, FMCIB counterpart `run_1794575965`), no CT token beats the offset (gains −0.002 to −0.005).

```bash
uv pip install safetensors
uv run python -m scripts.preprocessing.precompute_ctfm --download        # crops, weights, 3 feature CSVs
uv run python -m scripts.config_sweep --base-config configs/examples/residual_lowrank_small_ctfm.yaml \
  --set imaging.ctfm_features=data/ctfm_ctx_features.csv,data/ctfm_tight_features.csv,data/ctfm_maskpool_features.csv \
  --set imaging.shuffle_control=false,true
```
Compare each real run with `run_1794508104` (FMCIB) using `scripts/compare_models.py`, and with its shuffled twin through `residual_gain.txt`.

### Run

```bash
uv run python -m scripts.preprocessing.precompute_fmcib --crops-only   # crops only
uv run python -m scripts.preprocessing.precompute_fmcib --download     # crops, weights, features (all done once)
```

Ablation ladder in residual mode with imaging-only network inputs, each step with its shuffled twin (`scripts/config_sweep.py` runs one training per combination):

```bash
BASE="--set residual.enabled=true --set residual.network_inputs=imaging --set imaging.shuffle_control=false,true"
SMALL="--set model.d_model=64 --set model.nhead=4 --set model.dim_feedforward=128 --set tokenizer.projection=linear --set training.weight_decay=0.01 --set training.batch_size=32 --set training.drop_last=false"

uv run python -m scripts.config_sweep $BASE                                   # step 1a: alignment loss off
uv run python -m scripts.config_sweep $BASE --set model.residual_gate=true    # step 1b: + gate
uv run python -m scripts.config_sweep $BASE --set model.head=lowrank          # step 2
uv run python -m scripts.config_sweep $BASE --set model.head=lowrank $SMALL   # step 3
uv run python -m scripts.config_sweep $BASE --set model.head=lowrank $SMALL --set imaging.encoder=fmcib   # step 4
```

Read each pair from `residual_gain.txt`: the real run counts only for what it gains over its shuffled twin.

### Ablation results (2026-11-12)

The setup is residual mode with imaging-only network inputs, 150 epochs, learning rate 5e-5, seed 42 and the same folds as `run_1794491036`. Each real run has a shuffled twin (`imaging.shuffle_control: true`). The scores are pooled out-of-fold over 117 patients and 1,765 genes, centred within folds. The offset alone gives mean per-gene r 0.2173. The CIs come from 2,000 paired patient bootstraps, resampled within folds. Configs are in `sweep_configs/ladder/`.

| Step | Run (real / shuffled) | r, offset + net | Gain (95% CI) | Genes improved | Residual r | Shuffled gain | Real − shuffled (95% CI) |
|---|---|---|---|---|---|---|---|
| earlier: decoder, alignment on | `run_1794491036` / `run_1794491948` | 0.2327 | +0.015 (−0.022, +0.055) | 52.6% | +0.107 | −0.113 | +0.129 (+0.076, +0.184) |
| 1a: alignment off | `run_1794503218` / `run_1794504146` | 0.2076 | −0.010 (−0.053, +0.033) | 44.9% | +0.087 | −0.114 | +0.105 (+0.053, +0.155) |
| 1b: + gate | `run_1794505058` / `run_1794505948` | 0.1790 | −0.038 (−0.080, +0.001) | 27.3% | +0.020 | −0.080 | +0.042 (−0.008, +0.089) |
| 2: low-rank head | `run_1794506843` / `run_1794507142` | 0.2176 | +0.000 (−0.040, +0.040) | 44.1% | +0.085 | −0.131 | +0.131 (+0.079, +0.177) |
| 3: + small preset | `run_1794507446` / `run_1794507771` | 0.2278 | +0.011 (−0.007, +0.028) | 57.6% | +0.053 | −0.036 | +0.047 (+0.022, +0.071) |
| **4: + FMCIB token** | `run_1794508104` / `run_1794508270` | **0.2345** | **+0.017 (+0.002, +0.034)** | **64.5%** | +0.069 | −0.031 | +0.048 (+0.027, +0.069) |

Paired differences between consecutive real runs, with the same bootstrap:

| Comparison | Δ gain (95% CI) |
|---|---|
| 1a − earlier (alignment off vs on) | −0.025 (−0.059, +0.008) |
| 1b − 1a (gate) | −0.029 (−0.062, +0.006) |
| 2 − 1b (low-rank head) | +0.039 (+0.004, +0.073) |
| 3 − 2 (small preset) | +0.010 (−0.021, +0.045) |
| 4 − 3 (FMCIB vs 64³ patch) | +0.007 (−0.002, +0.015) |

Non-residual check: the low-rank head (small preset) on clinical inputs only, with no offset and no imaging (`run_1794508435`), gives pooled r **0.184**. The `tcga_pca` ridge on the same inputs gives 0.217, so the network does not reach the linear model on the same axes.

**Reading:**

- **The shuffled twins are not a null at 0.** Every shuffled run has a clearly negative gain (−0.03 to −0.13): a network fed with random CT adds noise to the offset. How much noise depends on capacity. The large models lose 0.08–0.13, the small preset only 0.03. So "real − shuffled" partly measures how much a model can hurt itself, and it rewards high-capacity models (steps 1a and 2 have the largest real − shuffled values but gain nothing over the offset). The stricter test is the real run's gain against 0. Only step 4 passes it.
- **Residual-mode fixes did not help.** Turning off the alignment loss lowered the gain (−0.025, CI includes 0), and the gate lowered it further. The gate at 5e-3 moves every gene away from the offset, with only 27% of genes improved. `residual.alignment_weight: 1.0` is no worse, and the gate should stay off.
- **Low-rank head + small preset is the useful change.** The low-rank head beats the gated decoder (+0.039, CI excludes 0). The small preset cuts the shuffled-twin damage from −0.131 to −0.036 and moves the real gain to +0.011.
- **FMCIB is the best configuration, but not clearly better than the patch.** It gives a gain of +0.017, a CI that excludes 0 (just), 64.5% of genes improved and residual r +0.069. Against step 3 the difference is +0.007 (CI −0.002 to +0.015). It is also the cheapest model (48k parameters, about 3 minutes per run).
- **Caveats.** This is one seed. Five steps were tested, so the lower CI bound of step 4 (+0.002) would not survive a multiple-comparison correction. The learning rate was not tuned (see "Open: learning rate"), and the clinical-only check suggests the small network is under-trained. The next steps are to repeat steps 3 and 4 with 2–3 seeds and shuffle derangements, and to choose the learning rate by inner CV.

#### Does the attention matter? (2026-11-13)

Step 4 is called a transformer, but its only attention is one encoder layer over 11 tokens. This test compares it with three simpler models. All four use the same folds, seed 42, inputs, clinical offset and low-rank head on the 20 TCGA axes. The inputs are the 161 columns of the 10 imaging groups plus the 16 per-fold FMCIB PCs. The networks keep step 4's training: 150 epochs, learning rate 5e-5, weight decay 0.01, batch size 32. Nothing was tuned on the test folds.

- **Linear:** low-rank ridge (`utils/residual.LowRankRidge`) from the same scaled columns onto the same axes, predicting target − offset. Alpha is chosen per axis by leave-one-out on the train patients only. On the default grid (1e-2 to 1e5), most axes chose 1e5, the top of the grid. The run reported here uses a grid up to 1e8; the clinical offset keeps the default grid. That default-grid run (`run_1794573629`) gave a gain of −0.012 (−0.035, +0.013). Script: the scratchpad `ridge_residual.py`, which replaces only `run_fold` in `train.py`.
- **No attention** (`model.mixer: none`, or equivalently `model.num_encoder_layers: 0`): token projections (Linear → LayerNorm per group) → mean over tokens → low-rank head. 14.5k parameters.
- **MLP** (`model.mixer: mlp`, `model.mlp_hidden: 206`): the same 161 columns, concatenated → Linear(161, 206) → GELU → Dropout → Linear(206, 64) → low-rank head. 48.0k parameters, against 48.1k for step 4.

The default `model.mixer: transformer` leaves every existing config unchanged. Configs are in `sweep_configs/attn/`. Scores are pooled out-of-fold over 117 patients and 1,765 genes, centred within folds. CIs come from 2,000 paired patient bootstraps, resampled within folds. "Δ vs step 4" is the paired difference in gain.

| Model | Run (real / shuffled) | Params | r, offset + model | Gain (95% CI) | Residual r | Shuffled gain | Real − shuffled (95% CI) | Δ vs step 4 (95% CI) |
|---|---|---|---|---|---|---|---|---|
| Step 4: 1 encoder layer | `run_1794508104` / `run_1794508270` | 48.1k | 0.2345 | +0.017 (+0.001, +0.034) | +0.069 | −0.031 | +0.048 (+0.027, +0.069) | — |
| Linear (ridge) | `run_1794573687` / `run_1794573717` | 161 × 20 | 0.2167 | −0.001 (−0.021, +0.020) | +0.058 | −0.057 | +0.056 (−0.013, +0.107) | −0.018 (−0.042, +0.009) |
| No attention | `run_1794573742` / `run_1794573893` | 14.5k | 0.2339 | +0.017 (+0.005, +0.029) | +0.072 | −0.021 | +0.038 (+0.022, +0.053) | −0.001 (−0.006, +0.005) |
| MLP | `run_1794574062` / `run_1794574221` | 48.0k | **0.2427** | **+0.026 (+0.005, +0.045)** | **+0.087** | −0.029 | +0.054 (+0.025, +0.081) | +0.008 (−0.008, +0.022) |

**Reading:**

- **The attention layer adds nothing.** Removing it changes the gain by −0.0006 (CI −0.006 to +0.005). The no-attention model has the same gain (+0.017) with a tighter CI that excludes 0, and it uses 30% of the parameters. The step 4 model should not be described as a transformer that earns its keep. It works as a per-group linear embedding, averaged, then a low-rank linear readout.
- **An MLP of the same size does at least as well.** It gives the best gain so far, +0.026 (CI +0.005 to +0.045), and the best residual r, +0.087. Its edge over step 4 (+0.008) has a CI that includes 0, so the honest claim is "no worse", not "better".
- **The linear ridge does not match the networks.** It adds no gain (−0.001), even though its residual r (+0.058) is positive. It is 0.018 below step 4, with a CI that includes 0 (−0.042 to +0.009), so it is not clearly worse. Its shuffled twin is also badly negative (−0.057), so leave-one-out alpha leaves some axes under-regularised. What separates the networks from ridge is probably not the non-linearity as such. More likely it is the shared, heavily regularised path: zero-initialised head, weight decay and a fixed 150 epochs from 0, which acts like early stopping. That has not been tested.
- **Caveats.** Same as above: one seed and one shuffle derangement. Three more models were added to the comparison, so none of these CIs is corrected for multiple testing. The MLP and no-attention numbers are not tuned. They inherit step 4's learning rate and epochs, which favours step 4 if anything.

### Which tokens and axes carry the gain (occlusion, `run_1794508104`)

The low-rank head has no gene→token attention, so `scripts/lowrank_attribution.py` occludes instead. For each fold, each token group of the **test** patients is replaced by its train-set mean, and the trained model is re-run without retraining. The change in the 20 standardised scores maps exactly to genes through the fixed axes, (Δs ⊙ scale) @ W. The script also sets one score at a time to 0 to see which axes carry the gain.

Checks: the reproduced predictions match the saved ones to within 6e-7, and the full-model gain matches `residual_gain.txt` (+0.0172). Gains are pooled on the expression scale, like `residual_gain.txt`. The CIs come from 2,000 paired patient bootstraps.

```bash
uv run python -m scripts.lowrank_attribution outputs/run_1794508104   # → outputs/run_1794508104/attribution/
```

The network sees 11 tokens. These are the semantic CT groups (`nodule_location`, `nodule_morphology`, `associated_findings`, `internal_emphysema`), the six PyRadiomics groups and `ct_fmcib`. The clinical groups are off (`network_inputs: imaging`).

| Token occluded | Gain without it | Gain lost (95% CI) |
|---|---|---|
| `associated_findings` | +0.0135 | **+0.0037 (+0.0010, +0.0063)** |
| `nodule_morphology` | +0.0136 | **+0.0036 (+0.0004, +0.0070)** |
| `radiomics_ngtdm` | +0.0149 | +0.0023 (−0.0018, +0.0064) |
| `radiomics_glszm` / `radiomics_glcm` | +0.0160 | +0.0012 (CI includes 0) |
| `radiomics_glrlm` | +0.0168 | +0.0004 |
| `ct_fmcib` | +0.0176 | −0.0004 (−0.0035, +0.0026) |
| `radiomics_shape`, `radiomics_firstorder`, `internal_emphysema`, `nodule_location` | +0.0177 to +0.0190 | −0.0005 to −0.0018 (CIs include 0) |

| Axis set to 0 | Gain lost (95% CI) | Top genes (+ / −), fold 0 |
|---|---|---|
| axis 1 | +0.0046 (+0.0004, +0.0091) | + FOXM1, TTK, KIF23, SLC2A1, GAPDH (proliferation, glycolysis) / − NAPSA, SFTA3, SLC34A2, FBP1 (alveolar / LUAD differentiation) |
| axis 3 | +0.0042 (+0.0007, +0.0078) | + CCNB1, CKS2, UBE2T, CXCL10, CCL4 (cell cycle, interferon / T-cell chemokines) / − FGFR2, DUOX1, PTPN13 |
| axis 2 | +0.0041 (−0.0057, +0.0144) | + COL3A1, MMP2, POSTN, PRRX1, THBS2 (stroma / ECM) / − EPCAM, CLDN7, ESRP2, ERBB3 (epithelial) |
| axis 5 | +0.0040 (+0.0012, +0.0067) | + SFN, S100A6, TACSTD2, ANXA1, SLPI (squamous-like epithelium) / − SOX4, VCAN, COL4A1/2 |
| all other axes | ≤ +0.0009 each | |

The axes are the same in every fold (|cosine| ≥ 0.96 between folds for axes 1–5).

**Reading:**

- **The gain comes mainly from the radiologist's semantic features**, `associated_findings` and `nodule_morphology`. They are the only tokens whose removal costs gain with a CI that excludes 0.
- **The FMCIB token moves the predictions but does not carry the gain.** Occluding it changes the scores about as much as the texture groups do (mean |Δs| summed over axes: 0.40, against 0.52–0.58 for shape, GLRLM and NGTDM), but it costs no gain (−0.0004, CI −0.0035 to +0.0026). So the step 3 → 4 improvement (+0.007, CI includes 0) cannot be credited to FMCIB information. A smaller, differently trained model is an equally likely explanation.
- **What CT moves is mostly the stroma axis.** The genes moved most by almost every token are fibroblast / ECM genes (THY1, COL3A1, COL6A2/3, ADAMTS2, HTRA3, ISLR, SPARC), which is axis 2. GLRLM and NGTDM also move interferon genes (ISG15, IFIT3, IFI27, MX1). Moving a gene is not the same as predicting it, though: axis 2 carries a gain with a wide CI that includes 0.
- **Where the gain is: axes 1, 3 and 5.** These are proliferation versus alveolar differentiation, cell cycle with interferon chemokines, and a squamous-like epithelial programme.
- **Limits.** Occlusion removes one token at a time, so information shared by several tokens is under-counted. All of this comes from one seed, and the per-token effects are small (0.004 of a 0.017 gain).

### Example configs

`configs/examples/` holds one complete config per model. Each is generated from `configs/config.yaml`, and its header lists the changed keys and the result it reproduces. Set `imaging.shuffle_control: true` in any of them for the shuffled-CT twin.

| File | Model |
|---|---|
| `transformer_decoder.yaml` | original model, no offset: a token per feature group + CNN patch token → gene decoder (2,000 gene queries). Same as `configs/config.yaml` |
| `residual_decoder_imaging.yaml` | offset + decoder head, 64³ patch, alignment on (`run_1794491036`) |
| `residual_lowrank_imaging.yaml` | offset + low-rank head, `d_model` 256, 64³ patch (ablation step 2) |
| `residual_lowrank_small_patch.yaml` | offset + low-rank head, small preset, 64³ patch (step 3) |
| `residual_lowrank_small_fmcib.yaml` | offset + low-rank head, small preset, FMCIB token (step 4, best) |
| `residual_lowrank_small_ctfm.yaml` | the `run_1794508104` config with the CT-FM token (`imaging.ctfm_features` picks ctx / tight / maskpool) |
| `lowrank_small_clinical.yaml` | no offset: low-rank head, small preset, clinical tokens only (r 0.184) |
| `mlp.yaml` | offset + low-rank head, small preset, FMCIB, all genes, tokens + attention replaced by an MLP (`model.mixer: mlp`, see "Does the attention matter?") |

### Number of TCGA axes k (2026-11-13)

`residual.pca_components: 20` was inherited from the `scripts/baseline.py` default and had never been tested.

- **Scree on TCGA alone** (1,017 patients, each fold's 2,000 genes, z-scored as in `TCGAAxes`): there is no sharp elbow. Cumulative variance is 43% at 5 axes, 53% at 10, 62% at 20, 67% at 30 and 80% at 100. The broken-stick rule keeps 30–32 axes. A knee detector gives 12, 20 or 32 depending on its window (50, 100 or 200 components), so TCGA alone does not pick k.
- **Nested CV on the clinical `tcga_pca` ridge (the offset).** For each outer fold, k ∈ {5, 10, 15, 20, 25, 30, 40, 50} was chosen by 3 × 5-fold inner CV on the outer-train patients only. Gene selection and scaling were done once per outer fold.
  - The inner curves are flat: per fold, every k lies within 0.005 r of the best. The chosen k jumps between folds (5, 40, 15, 10, 5).
  - Outer test (1,765 genes): nested selection gives 0.2173 and fixed k = 20 gives 0.2178. The difference from k = 20 is at most +0.004 for any fixed k (k = 5: +0.0043, 95% CI −0.003 to +0.011), and every CI includes 0.
  - **Reading:** ridge chooses its penalty separately for each axis, so axes that the clinical features cannot predict shrink to about 0, and adding them changes little. k does not matter for the offset, and 20 stays. The network head's k was not tested. There k sets the output capacity rather than the number of predictable axes, so the flat result may not carry over.

### All genes, low-rank head + small preset + FMCIB (2026-11-13)

- **Setup:** step 4 with `data.n_hvg: -1` (new: all genes that pass the filters) and `gene_pretraining.restrict_hvg_to_vocab: false`. That leaves about 10,700 genes per fold: detected in ≥ 70% of train patients and present in TCGA, which the axes need. 10,595 genes are selected in all 5 folds. The TCGA axes (k = 20) are computed over these genes.
- **Permutations** were raised to `n_permutations(_pooled): 2,200,000`, following the config rule n ≈ 10·G/α for G ≈ 10,700. With adaptive stopping the pooled test takes about 1 minute.
- Configs: `sweep_configs/ladder/s5_lowrank_small_fmcib_allgenes{,_shuffled}.yaml`. Runs: `run_1794571681` (real) and `run_1794572163` (shuffled).

| 10,595 genes | Real | Shuffled |
|---|---|---|
| r, offset alone | 0.1300 | 0.1300 |
| r, offset + network | 0.1319 | 0.0979 |
| Gain (95% CI) | +0.002 (−0.017, +0.021) | −0.032 (−0.049, −0.015) |
| Genes improved | 50.0% | 20.7% |
| Residual r | +0.027 (−0.017, +0.070) | −0.069 |
| Significant genes (Holm–Šidák, pooled permutation test) | 421 | 283 |

- Real − shuffled gain: +0.034 (+0.010, +0.059).
- **Split by gene set:** on the 1,765 genes of the 2,000-gene run, the all-genes model gains +0.018 (+0.001, +0.034), the same as step 4 (+0.017; difference +0.0005, CI −0.006 to +0.006). On the other 8,830 genes the gain is −0.001 (−0.022, +0.019).
- **Reading:** CT adds something only for the high-variance genes. Adding the low-variance genes neither helps nor hurts the network, but it dilutes the mean: mean r drops to 0.13 because those genes are harder to predict, even for the clinical offset. The offset r on the 1,765 common genes also falls (0.218 → 0.211), because axes computed over 10,600 genes fit them less closely. 421 significant genes is more than the 361 of step 4, but that count comes from testing more genes, not from better prediction of the same genes.

### Files

(Paths as of the 2026-11-13 refactor.)

- `models/radiogenomics_transformer.py`: low-rank head, residual gate, image adapter, `model.mixer`
- `models/tokenizer.py`: `projection`
- `utils/training/trainer.py`: learning-rate group of the gate
- `utils/data/datasets.py`: `drop_last`; the gene axes are passed to the model through `meta`
- `utils/data/fmcib.py`: load the features, per-fold PCA
- `scripts/preprocessing/precompute_fmcib.py`: crops and features
- `scripts/preprocessing/precompute_ctfm.py`: CT-FM crops, masks and the three feature sets
- `utils/residual.py`: `make_fold_axes_fn` returns the gene axes, the offsets and the score scale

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
13. Pai S. et al. Foundation model for cancer imaging biomarkers. *Nat. Mach. Intell.* 6:354–367 (2024). <https://doi.org/10.1038/s42256-024-00807-9>
14. Bachlechner T. et al. ReZero is all you need: fast convergence at large depth. *UAI* (2021). <https://arxiv.org/abs/2003.04887>
