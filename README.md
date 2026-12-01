# Radiogenomics

Predicting tumour gene expression (GSE103584 RNA-seq) from CT: semantic CT features,
clinical variables, PyRadiomics features and the CT patch / FMCIB features, with a
cross-modal transformer, a clinical-residual model and linear baselines. Method notes,
results and references are in [FEATURES.md](FEATURES.md); the final model comparison
(and the comparison with HE2RNA) is in [results.md](results.md).

## Layout

```
train.py                     main entry point: K-fold training + pooled evaluation
configs/
  config.yaml                master config (every key is commented)
  examples/                  one complete config per model in FEATURES.md
models/
  radiogenomics_transformer.py  tokens (+ CT token) → encoder → gene decoder or low-rank head
  tokenizer.py               feature groups → tokens
  gene_decoder.py            gene decoder, RNA encoder, latent bridge (TCGA pretraining)
  image_encoder.py           3D CNN for the CT patch
utils/
  config.py                  config loading/validation, seeding, device, logging
  experiment.py              data → splits → CT input → gene vocabulary → offsets (shared setup)
  residual.py                low-rank ridge, clinical offsets, residual gain
  data/                      loading, splits, per-fold preprocessing, datasets, FMCIB, TCGA, shuffle control
  imaging/                   DICOM I/O, TCIA folder lookup, tumour patch extraction
  training/                  trainer, epoch loop, losses, early stopping, SSL pretraining loop
  evaluation/                metrics, pooled cross-validation test, attention analysis
scripts/                     run from the repository root with `uv run python -m scripts.<name>`
  baseline.py                linear baselines on the same folds
  compare_models.py          side-by-side evaluation of finished runs (see results.md)
  pretrain_gene_decoder.py   TCGA masked-expression pretraining of the gene decoder
  lowrank_attribution.py     occlusion attribution of a low-rank-head run
  check_imaging.py           CT patch pipeline diagnostic
  config_sweep.py            Cartesian config sweeps (one train.py run per combination)
  ssl_pretraining/           rotation / RPL / CPC pretraining of the CT encoder
  preprocessing/             CT patches, FMCIB / CT-FM features, TCGA matrix, PyRadiomics, SSL patches
notebooks/                   exploration notebooks
data/, outputs/, pretrained_models/   inputs, run outputs and weights (not code)
```

## Running

All commands run from the repository root. Paths in the configs are relative to it.

```bash
uv run python train.py --config configs/config.yaml
```

```bash
uv run python -m scripts.baseline --feature-set clinical --models ridge tcga_pca
```

```bash
uv run python -m scripts.lowrank_attribution outputs/run_<timestamp>
```

```bash
uv run python -m scripts.config_sweep --set training.learning_rate=1e-5,5e-5 --dry-run
```

One-time preprocessing:

```bash
uv run python -m scripts.preprocessing.precompute_patches
```

```bash
uv run python -m scripts.preprocessing.precompute_fmcib --download
```

```bash
uv run python -m scripts.preprocessing.precompute_ctfm --download   # needs: uv pip install safetensors
```

```bash
uv run python -m scripts.preprocessing.prepare_tcga_rnaseq --download
```

```bash
uv run python -m scripts.pretrain_gene_decoder
```

```bash
uv run python -m scripts.ssl_pretraining.rotation
```

Each training run writes `outputs/run_<timestamp>/` with a copy of the config, one
`fold_<i>/` per fold (checkpoint, test predictions, metrics, attention maps), the CV
summaries (`cv_summary.csv`, `cv_metrics.txt`, `cv_per_gene.csv`), the pooled
significance test (`pooled/`) and, in residual mode, `residual_gain.txt`.
