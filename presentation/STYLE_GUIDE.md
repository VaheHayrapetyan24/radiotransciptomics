# Slide style guide

A living reference for the figures and slides in `presentation.odp`. Edit freely as the
style evolves. The values in sections 1–5 are also the constants in
[`scripts/figures/style.py`](../scripts/figures/style.py); change them in both places.

## Figure slides

| Output (`../outputs/`, PNG + SVG) | Script | Content |
|---|---|---|
| `intro_title_slide` | `scripts/figures/intro_title_slide.py` | Slide 1: thesis title, one-line description, student, supervisors; CT / clinical / RNA-seq hue rule |
| `intro_nsclc_slide` | `scripts/figures/intro_nsclc_slide.py` | Slide 2: GLOBOCAN 2022 numbers, NSCLC ≈ 85% vs SCLC bar |
| `intro_tissue_vs_ct_slide` | `scripts/figures/intro_tissue_vs_ct_slide.py` | Slide 3: molecular analysis needs tissue (biopsy risk, heterogeneity) vs CT (routine, NLST), the thesis question |
| `intro_fields_slide` | `scripts/figures/intro_fields_slide.py` | Slide 4: radiomics ↔ radiogenomics (⊃ radiotranscriptomics, this thesis) ↔ transcriptomics |
| `intro_rnaseq_slide` | `scripts/figures/intro_rnaseq_slide.py` | Slide 5: DNA → RNA → protein, RNA-seq steps, why expression helps |
| `intro_dataset_slide` | `scripts/figures/intro_dataset_slide.py` | Slide 6: NSCLC Radiogenomics contents + patients 211 → 130 RNA-seq → 117 modelling cohort |
| `methods_statistics_slide` | `scripts/figures/methods_statistics_slide.py` | Formulas: per-gene Pearson r, within-fold permutation p, Holm–Šidák, t approximation of the r needed (ours 0.37, HE2RNA 0.14) |
| `outro_thanks_slide` | `scripts/figures/outro_thanks_slide.py` | Closing slide: Thank you / Questions?, student, supervisors, AUA logo |

Intro slides are text-led, so they use bigger text than the figure slides (`scripts/figures/intro.py`: lead 13 pt bold, detail 11 pt, big numbers 34 pt) and an 8-pt sources line at the bottom.

| Output | Script | Content |
|---|---|---|
| `dataset_features_slide` | `scripts/figures/dataset_features_slide.py` | The 70 per-patient features (CT semantic + clinical), as % of patients; the tissue-derived groups (histology & stage, invasion, mutations) in grey, since no model uses them |
| `dataset_overview_slide` | `scripts/figures/dataset_overview_slide.py` | What the dataset contains: CT + tumor mask (R01-003) and tumor RNA-seq |
| `he2rna_slide` | `scripts/figures/he2rna_slide.py` | HE2RNA related work: architecture, TCGA results, their Fig. 5d (`assets/he2rna_fig5d.png`, CC BY 4.0). Section rules use a histology magenta `#c2417a` |
| `additional_datasets_slide` | `scripts/figures/additional_datasets_slide.py` | Other public datasets: LIDC-IDRI + NSCLC-Radiomics (CT, encoder pretraining), TCGA LUAD + LUSC (RNA-seq, decoder pretraining; TCGA axes tested but not used) |
| `models_baseline_axes_slide` | `scripts/figures/models_baseline_axes_slide.py` | Low-rank baseline step 1: 20 gene axes by PCA of the fold's training expression (recomputed for fold 1), variance per axis, training patients on axes 1–2 colored by histology; TCGA axes as the rejected alternative |
| `models_baseline_model_slide` | `scripts/figures/models_baseline_model_slide.py` | Low-rank baseline step 2: diagram (57 pre-op features: 5 demographics + 52 semantic CT → ridge per axis → scores × Wᵀ → genes), no results |
| `models_transformer_decoder_pretrain_slide` | `scripts/figures/models_transformer_decoder_pretrain_slide.py` | Transformer pretraining 1: masked-expression autoencoder on TCGA, training facts, reconstruction R² / r, what is kept |
| `models_transformer_encoder_pretrain_slide` | `scripts/figures/models_transformer_encoder_pretrain_slide.py` | Transformer pretraining 2: 3D rotation prediction, example patch (LIDC-IDRI-0146) in 4 rotations, encoder + ResBlock3D diagram as in thesis Fig. 4, accuracy |
| `models_transformer_diagram_slide` | `scripts/figures/models_transformer_diagram_slide.py` | Full transformer diagram (from `paper/figures/transformer_preop.tex`: 12 tokens, two-stage training), box legend shared via `scripts/figures/diagram.py`, no results |
| `models_transformer_details_slide` | `scripts/figures/models_transformer_details_slide.py` | Transformer components, settings table, tokenizer MLP diagram |
| `models_lowrank_fmcib_slide` | `scripts/figures/models_lowrank_fmcib_slide.py` | FMCIB low rank 1: the FMCIB foundation model (facts + crop → FMCIB → PCA 16 flow) and our crop preprocessing, with R01-003's 50 mm crop in 3 planes |
| `models_lowrank_fmcib_diagram_slide` | `scripts/figures/models_lowrank_fmcib_diagram_slide.py` | FMCIB low rank 2: low-rank residual model diagram (from `paper/figures/residual_preop.tex`: offset on demographics + semantic CT, network on PyRadiomics + FMCIB), laid out left to right, formula, 3 notes, no results |
| `results_transformer_vs_baseline_slide` | `scripts/figures/results_transformer_vs_baseline_slide.py` | Transformer vs baseline on the pre-op 2,000-HVG runs (1,765 shared genes, `outputs/comparison_preop/slides`): per-gene r scatter, metrics table, paired bootstrap Δr. model colors from §4 |
| `results_three_models_slide` | `scripts/figures/results_three_models_slide.py` | All three models on the same runs: 3 pairwise per-gene r scatters, metrics side by side (best in bold), the 3 paired bootstrap Δr. shuffled-imaging controls of both imaging models from the same report |
| `results_shared_genes_slide` | `scripts/figures/results_shared_genes_slide.py` | Genes significant in all three models (73 of 1,765): heatmap of per-gene r for the top 25 (models × genes, sequential green, 0.35–0.55), metrics on the shared genes, overlap counts |
| `results_he2rna_slide` | `scripts/figures/results_he2rna_slide.py` | Best model (FMCIB low rank) vs HE2RNA on TCGA lung, as in the thesis comparison: side-by-side table (1,765 HVGs + 10,595 all genes), the four reasons every difference favors HE2RNA, r needed for significance (recomputed), takeaway at the shared r > 0.20 cutoff. HE2RNA magenta `#c2417a` + model lilac |

Re-render:

```bash
uv run python -m scripts.figures.dataset_features_slide
uv run python -m scripts.figures.dataset_overview_slide
```

Both take `--no-title` to leave out the title and subtitle (see §8).

---

## 1. Canvas

| | Value |
|---|---|
| Slide size | 28 × 15.75 cm (16:9) = 11.02 × 6.20 in |
| Figure size | **Same as the slide**, so a font size in pt is the size the audience sees |
| PNG resolution | 220 dpi → ~2425 × 1364 px |
| Background | White `#ffffff` (figure and slide) |
| Margins | Content starts at 3% of the width from the left and ends 3% from the right |
| Placement | Insert the **SVG** full-slide (sharp at any zoom; text stays editable). PNG as fallback |

## 2. Typography

| | Value |
|---|---|
| Font | **Liberation Sans**, the same as the deck |
| Numbers in tables | DejaVu Sans Mono, so digits line up |
| Gene symbols | *Italic* (HGNC convention) |
| Spelling | US English: **tumor**, color, normalize |

## 3. Text sizes (pt, as seen on the slide)

| Role | pt | Weight | Color |
|---|---|---|---|
| Slide title | 22 | bold | text |
| Subtitle (one line: scope / example) | 11 | regular | text-secondary |
| Section heading, with a 3-pt colored rule under it | 13 | bold | text |
| Panel title above an image | 9.5 | regular | text |
| Body: row labels, facts, table text | 9 | regular | text |
| Values next to bars | 8.5 | regular | text |
| Captions, axis labels, footnotes | 8 | regular | text-secondary |
| Group label (e.g. "LUNG BACKGROUND") | 7.5, UPPERCASE | bold | text-secondary |
| Label inside a stacked-bar segment | 7.5 | regular | text, or white on the two darkest shades |
| Smallest: heatmap gene labels, colorbar ticks | 7 | regular | text |

For comparison, text slides in `presentation.odp` use 44 / 32 / 28 / 24 / 20 / 18 / 14 pt.
Figure slides are denser, so 9 pt body is the floor there; don't go below 7 pt for anything.

Rules:
- Title states what the slide shows; the subtitle gives the scope in one line.
- No numbering on section headings ("CT + tumor segmentation", not "1  CT …"); the
  sections are not exhaustive.
- A patient count always names its modality (see §7). Don't put one count on a slide that
  mixes modalities.

## 4. Color

### Neutrals

| Token | Hex | Use |
|---|---|---|
| text | `#191919` | Titles, labels, values |
| text-secondary | `#666666` | Subtitles, group labels, captions, footnotes, fact labels |
| track | `#f3f3f3` | Empty part of a bar (the 0–100% track) |
| mid | `#f2f2f2` | Neutral midpoint of the heatmap scale |
| bg | `#ffffff` | Everything |

### One hue per data source

| Data source | Main | Ramp, light → dark (ordinal / stacked bars) |
|---|---|---|
| CT / imaging | blue `#257de0` | `#bcd7f6` `#7fb2ec` `#257de0` `#165296` |
| Clinical, pathology & mutations | orange `#f47230` | `#fbd0b8` `#f7a275` `#f47230` `#b04a14` |
| RNA-seq | green `#008a17` | — (add a ramp when a chart needs one) |

The data-source hue is used for the section rule and for bar fills. Text never takes it.

### Fixed meanings (same color on every slide)

| Meaning | Color |
|---|---|
| Tumor mask | lime `#00ff00`: fill at 45% opacity + 1-pt contour |
| Example patient (R01-003) | amber `#f2a600`: 1.5-pt box on images, 0.8-pt outline on a heatmap column, 18% fill behind a table row |
| Histology: adenocarcinoma | aqua `#00b894` |
| Histology: squamous cell | violet `#6a4ce2` |
| Histology: NSCLC NOS | grey `#c8c8c8` |
| Heatmap low → high | blue `#257de0` → `#f2f2f2` → red `#ec4647`, z-scores clipped to ±2.5 |

Don't reuse these for anything else (no amber data series, no lime category). The RNA-seq
green and the mask lime never share a panel; keep it that way.

### Models (results slides)

| Model | Color | Token |
|---|---|---|
| Clinical low-rank baseline | orange `#f47230` (the clinical hue) | `m_baseline` |
| Transformer | warm yellow `#f2c80f` | `m_transformer` |
| Low-rank residual model with FMCIB | lilac `#c474f9` | `m_lowrank` |

A model keeps its color on every slide, whatever it is compared with. Every "Models: …" slide has a 3-pt line in the
model's color under the title, exactly as long as the title text
(`slide_title(..., underline=COLOR["m_transformer"])`); the subtitle moves down slightly to make room. The baseline takes the
clinical orange because clinical features are its only input. Yellow vs orange: normal-vision
ΔE 21, CVD ΔE 15 (dataviz validator). Yellow is close to the example-patient amber (ΔE 8),
so the two never share a slide; results slides don't show the example patient. Yellow (1.6:1)
and lilac (2.9:1) are low-contrast on white: always give them a legend or label, never use
them for text or thin lines. Per-gene scatters also use `sig_both` `#191919` (significant
in both) and `sig_neither` `#d6d6d6`.

## 5. Marks

| Element | Spec |
|---|---|
| Horizontal bar | 62% of the row pitch tall, slightly rounded, on a `#f3f3f3` track that shows 100% |
| Bar value | Percent right of the track, no decimals (`62%`) |
| Multi-level feature | One 100% stacked bar, ramp light → dark in level order, thin white gap between segments; label inside only if the segment is wide enough (`G2 56%`, or `G1`) |
| Section rule | 3-pt line in the data-source hue, full column width, under the heading |
| Row spacing | Computed so the tallest column fits; ¼ row extra after each group |
| Constant features | Leave out; list them in a footnote |
| Heatmap | Nearest-neighbour cells, no grid, colorbar with ticks at −2 / 0 / 2 |

## 6. CT images

| | Value |
|---|---|
| Window | Lung, W 1500 / L −700 HU (same as Weasis) |
| Display | Grayscale, nearest-neighbour, radiological orientation as stored |
| Zoom inset | ±36 px square around the mask centroid, marked on the full slice with an amber box |
| Facts next to the image | Label in text-secondary, value in text (Modality / Slices / Voxel size / Mask) |
| Caption | One line explaining the overlays |
| SEG ↔ CT matching | By slice position (z). The SEG's Frame of Reference UID differs from the CT's in this dataset, which is also why Weasis doesn't draw it |

## 7. Data facts to keep consistent

| Fact | Value |
|---|---|
| Example patient | R01-003, CT slice 146 / 288 |
| Patients with CT in the R01 archive | 162 |
| … with a tumor segmentation | 96 |
| … with RNA-seq | 130 (all also have CT) |
| **… with RNA-seq + CT + tumor annotation (the modelling cohort)** | **117** (not yet shown on any slide) |
| … of those, with a DICOM SEG mask | 69; the tumor location for the rest comes from the AIM annotations (`data/aim_nodule_coords.csv`) |
| Semantic + clinical feature table | 70 features (47 CT semantic + 23 clinical), 130 patients |
| RNA-seq | 22,126 genes, GEO GSE103584; 41% of values NA (below detection), **we set NA = 0**; shown as log10(x+1) |
| Heatmap genes | Detected in every patient, median ≥ 10, small RNAs dropped, top 25 by 90th−10th percentile spread |
| Heatmap order | Hierarchical clustering, average linkage, distance = 1 − Pearson r; caption says "ordered by expression similarity" |
| CT pretraining patches | 1,296 (64³): 875 LIDC-IDRI + 421 NSCLC-Radiomics (1 of 422 excluded) |
| TCGA lung RNA-seq | 1,017 primary tumors (516 LUAD + 501 LUSC), 18,623 genes; 20 PCA axes; decoder vocabulary 4,000 genes |
| Attenuation coding (assumed) | 1 = ground-glass, 2 = part-solid, 3 = solid; not confirmed by a source |

## 8. Open questions

- **Title placement.** Figures carry their own title. Either keep that and use a blank
  slide layout, or render with `--no-title` and use the deck's title placeholder (22 pt
  bold Liberation Sans to match). Pick one for the whole deck.
- **Heatmap batch split.** The patients fall into two blocks driven largely by ribosomal
  genes (RPL/RPS), which looks like a processing batch effect. Be ready to say so.

## 9. Slides not yet made in this style

- Cohort / data availability (162 CT → 130 with RNA-seq → 117 modelling cohort) as a small
  flow or table.
- PET/CT example (only mentioned as "also" so far).
- Model architecture (CT encoder → gene decoder), using the CT-blue and RNA-green hues.
- Results: per-gene / per-fold metric charts, baseline comparison.
- Shared footer: data credit (TCIA NSCLC Radiogenomics; GEO GSE103584) and slide number.

New figure scripts go in `scripts/figures/` and start with:

```python
from scripts.figures.style import COLOR, SIZE, new_slide, save, section_heading, slide_title

fig = new_slide()  # 11.02 x 6.20 in, Liberation Sans, white
top = slide_title(fig, "Title", "One-line subtitle")
section_heading(fig, 0.03, 0.47, top - 0.005, "Section", COLOR["ct"])
...
save(fig, "outputs/my_slide")  # writes .png and .svg
```
