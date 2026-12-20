# Second pre-submission review: journal.tex / supplementary.tex (EJRAI)

Checked 2026-12-20 against commit 6568c2f. j. = `paper/journal.tex`, s. = `paper/supplementary.tex`. Status markers: **[DONE]** = applied, **[SKIPPED]** = decided not to apply; unmarked items are still open. Full per-task reports (every item checked) are in the session scratchpad: `report_task1_citations.md`, `report_task2_refs.md`, `report_task3_results.md`, `report_task4_methods.md`, `report_task5_7_guide.md`, `report_task6_provenance.md`.

## Must fix: all 3 [DONE] 2026-12-20

| # | Where | Problem | Fix | Status |
|---|---|---|---|---|
| 1 | j.147 | The FMCIB sentences ("Each tumor yields a 4,096-dimensional vector … 16 principal components … about 80% of the variance … \|r\| = 0.74") are on the same line as `% crop coverage: …`, so they are commented out and **missing from journal.pdf**. Nowhere else in the paper's text does it say how the 16 FMCIB components are obtained. The numbers are correct (80.4–81.2% per fold, \|r\| 0.74 on all 117). Found by tasks 2, 3, 4 and 5. | Move the comment to its own line and rebuild. | **[DONE]** Comment moved to its own line; the sentence is in journal.pdf again. |
| 2 | s.291 (Table S5) | "Demographics + PyRadiomics", Ridge: 0.034. Full precision is 0.03349 → **0.033**. Same double-rounding bug as the four cells fixed earlier, in a cell that was not on that list. `scripts/ablation_tables.py` still double-rounds. | 0.033 (41). Fix the script to read full precision before any regeneration. | **[DONE]** Cell is 0.033. `scripts/ablation_tables.py` now takes baseline means from `pooled_per_gene.csv` and recomputes residual gains/CIs from the saved fold predictions, asserting agreement with the 4-decimal files. Regenerated into the scratchpad: every cell of Tables S4–S8 matches the paper (incl. the 4 earlier hand fixes). `outputs/comparison_ablation_preop/` was not overwritten. |
| 3 | Word limit | Guide p. 2: Research Papers "maximum 4,000 words including abstract, legends and up to 40 references". Unlike Review articles, there is no "excluding table content". About 3,800 words without table content, **about 4,190 with it**. | Trim about 200 words (Literature Review, or the Results/Discussion sentences that repeat Table 2/3 values), or confirm with the editorial office that tables are excluded. | **[DONE]** About 280 words cut (texcount): the Lit. Review NSCLC paragraph that repeated the Introduction, duplicated biopsy/excluded-variable sentences in the Introduction and Discussion, the Results paragraph that only pointed to Tables 2–3 (Table 3 is now cited in the first Results sentence), Discussion repeats of Results CIs, and tightened Introduction/FMCIB/SSL wording (SSL now defined; "usual way" → "a common way"). Now abstract 249 + body 2,856 + headings 57 + captions 346 + table content ~428 ≈ **3,940** (≈3,510 without tables). Pre-trim copy: scratchpad `journal.before_trim.tex`. |

## Should fix

### Methods vs implementation (task 4)
- **j.119, CT crop.** The code (`utils/imaging/patches.py:40-69`) builds a cube in *voxel-index* space: shorter sides padded to the longest, **+4 voxels per side**, clamped at the scan border, resized per axis to 64³ (CT linear, mask nearest), HU window applied after resizing. The text implies a physical cube. Suggested: "…the largest extent of the mask in voxels along the three axes, plus 4 voxels on each side, defined a cube in voxel space centered on the mask's bounding box (clamped at the scan border). The CT (linear) and mask (nearest neighbour) were resized to 64³…"
- **j.142.** "Radiomic features were scaled with a robust scaler…": in the code *every* input column (demographics, semantic, PyRadiomics, FMCIB components, including the baseline's inputs) is median-imputed and robust-scaled per fold (`utils/data/preprocessing.py`). Write "All input features…".
- **Supplement wording:** [DONE] 2026-12-20 except the two [SKIPPED] items
  - **[DONE]** s.72 and Fig. 2: the latent bridge also has a feed-forward block (256→512→GELU→256). Added to s.72 and to the Fig. 2 bridge box (Figure_2.pdf rebuilt).
  - **[DONE]** s.76 and Fig. 2: L_align is an MSE (mean over elements), not ‖ẑ−z‖². s.76 now ‖ẑ−z‖²/(K d_model) averaged over the batch; Fig. 2 label now MSE(ẑ, z).
  - **[DONE]** s.129: R² is on the masked genes, but the mean per-gene r (0.783/0.746) is on the full reconstruction.
  - **[DONE]** s.127: 81.3% / 0.55 are running training-mode values at epoch 52, not an evaluation of the saved weights (the 62.1% / 1.06 validation values are).
  - **[DONE]** s.219: p = b/m with b ≥ 20 (stopping is checked every 4,000 permutations), not exactly 20/m.
  - **[DONE]** Table S4: no dropout in stage 2 (whole model in eval mode). (The table is actually Table S2, `tab:training_specs`.)
  - **[DONE]** s.70: pre-LN encoder layers with a final LayerNorm, not "standard". Also stated for the residual network (Section S1.4).
  - **[DONE]** Fig. S3 caption says the decoder is "frozen", but the gene queries stay trainable (contradicts Fig. S1).
  - Not reported: the ridge alpha grid (15 log-spaced values, 1e-2 to 1e5, leave-one-out) **[SKIPPED]** and the cosine schedule's floor of 1e-6 **[DONE]** (Table S2 schedule rows).
  - **[SKIPPED]** Figs. 2 and 3 omit, as simplifications: decoder self-attention and FFN, the residual network's positional embedding and token dropout, and the LayerNorm→Dropout→Linear score head.

### Citations (task 1): [DONE] 2026-12-20 (removal preferred)
- **[DONE: removed]** **j.93, Brennecke2013hvg:** a single-cell, spike-in method; it does not support bulk HVG selection by variance. Reword ("…standard practice in single-cell analysis, and variance filtering is common for bulk data") or drop the citation.
- **[DONE: sentence and reference removed]** **j.279, Grinsztajn2022tabular:** that paper shows *tree-based* models beat deep networks on ~10k-sample tabular data. It does not show that "simpler models" do. Reword accordingly.
- **[PARTLY DONE]** **Missing data references:** GEO GSE103584 and TCGA via UCSC Xena have no `[dataset]` reference in the main text. At 40 references, adding one means dropping farooq2024 or katrib2016. → UCSC Xena (Goldman2020xena, already in main_revised and the supplement) is now cited at j.127. **GEO GSE103584 not added**: the GEO page is behind a reCAPTCHA, so its metadata could not be verified; the TCIA collection reference covers the dataset. Add it by hand if wanted (39 → 40).
- **Nits:**
  - **[DONE]** j.83: TCGA "defined" subtypes → "characterized".
  - **[DONE]** j.97: "the usual way" → "a common way".
  - **[DONE]** j.109: MAE "brought" masked modeling to vision → it "showed it works" (BEiT and iGPT came first).
  - **[DONE]** j.89: Leek covers platforms, not pipelines.
  - **[DONE]** j.125: the filter is "adapted from" Zhou (theirs is ≥5 reads in ≥70% of samples).
  - **[DONE: Zhou removed from that sentence]** s.58: Zhou built a correlation map, not a linear predictor.
  - **[DONE]** s.226: also cite nsclcradiogenomicsdataset.
  - **[DONE]** s.129: the TCGA sentence has no citation.
- **Bib formatting:** [DONE] all five
  - `[dataset]` sits in the title field, so it prints after the authors rather than at the start of the reference. → Now prints first (first author written as `Bakr, {\relax[dataset]~S}.`).
  - The farooq title is unprotected, and it prints both URL and DOI.
  - The he2rna entry is formatted differently from the rest.
  - The Aerts co-author name differs between two entries.
  - Some author lists are full and others are truncated with "et al.". → Rule: more than 6 authors → first 3 + et al. Also added: j.146 MONAI now points to Supplementary Section S6.

All 52 unique references exist and their metadata (authors, title, venue, year, volume, pages, DOI) is correct. No key is undefined or unused in either file. The only bibtex warning is Gidaris (ICLR has no pages).

### Guide compliance: main text (task 5): [DONE] 2026-12-20 except Ethics [SKIPPED]
- **[DONE]** **Undefined abbreviations:** (also CT, H&E, RNA-seq, GEO, TCGA, FMCIB, CI defined at first body use; CI spelled out in the abstract)
  - In the body: SSL, PCA, CNN, MLP, HU, GEO, H&E, MSE, FPKM.
  - Defined only after first use: TCGA, FMCIB, RNA-seq.
  - NGTDM and GLSZM appear in the Discussion, but the PyRadiomics list gives only the full names.
- **[DONE]** **Caption abbreviations:** (also Tables 2 and 3) the guide asks for every symbol and abbreviation to be explained in the caption.
  - Fig. 1: α, β.
  - Fig. 2: MLP, GELU, MSE, PCS, PCG.
  - Fig. 3: SD, PCA, σ, ⊙.
  - Table 1: PCA, MLP, CNN, MSE.
- **[SKIPPED by decision]** **Ethics statement:** it says why approval was not needed, but not who decided that, and it does not confirm that the TCIA/GEO data-use terms were followed.
- **[DONE]** **SAGER:** (j.111: 88 male / 29 female, age 46–85, median 69; 17 never / 76 former / 24 current smokers) there is no sex / age / smoking breakdown of the 117 patients anywhere (a cohort-description sentence or a supplementary table would cover it).
- **[DONE]** **Generative AI:** ("Figure code generated with Claude Code (Anthropic)." in Figs 1–4 and S1–S5; general declaration now names the figure code) if Claude Code drafted the TikZ or plotting code for Figs 1–4 and S1–S5, the guide also wants a note in each affected caption.
- **At submission (yours to do):**
  - Declarations .docx from the Elsevier tool.
  - Editor/board COI check.
  - Upload the .bbl with the .tex.
  - Make the GitHub repository public.
  - Mention the thesis in the cover letter; supplementary tables copied from it will be flagged by the similarity check.

### Guide compliance: supplementary (task 7): [DONE] 2026-12-20
- **[DONE]** **Title block differs from the main title page:**
  - "Computational Biomedicine" vs "Computational BioMedicine".
  - The FORTH line lacks "Institute of Computer Science", N. Plastira 100, Vassilika Vouton, and Crete.
  - Supplements are published as received, so match them exactly.
- **[DONE]** **PDF heading:** it says "Supplementary Material". Use "Supplementary File 1" to match the main-text citation.
- **[DONE]** **Spelling:** s.365 "analyses" used as a verb → "analyzes" (American English).
- **[DONE]** **Gene symbols:** (Table S9 italic; Fig. S5 regenerated with italic labels as `figures/shared_genes_heatmap_journal.pdf`, the shared `_preop` file untouched) upright in Table S9 and Fig. S5, italic in the main text and Fig. 4d.
- **[DONE]** **Fig. S1 and S2 captions:** (titles, color key, abbreviations; also Conv3D/ReLU/MaxPool in S2, BN/ReLU/GELU/MSE in S3, CI in S4) no title line; Fig. S1 has no color legend; MLP, GELU and BN are not explained.
- **[DONE]** **Fig. S5 placement:** it floats past the Section S6 heading. Add `\clearpage` before S6.

### Cross-references (task 2)
Every `\ref` and every hard-coded inter-file reference resolves and points to the right content, and the values quoted beside them match. There are no "??" in either PDF.

Minor points:
- j.222: also point to Fig. 4d, which shows the top 20 of the 73 shared genes.
- The main text uses "Figure"; the supplement, and the main text when citing it, use "Fig.".
- Supplementary File 2 orders the model columns baseline / FMCIB / transformer, while Table 2 orders them baseline / transformer / FMCIB.

### Results (task 3)
- j.195 and s.186: "about 94 training / 23 test". The actual splits are 93/93/94/94/94 train and 24/24/23/23/23 test. Write "93–94 / 23–24".
- The four PyRadiomics "tokenizer" baseline runs used in Table S5 have no saved config. Their folder names show pathology and genomics switched off, but the input groups could not be confirmed from files.

## Citations not in main_revised (task 6)

| Key | Used at | Status |
|---|---|---|
| nsclcradiogenomicsdataset (TCIA NSCLC Radiogenomics v4, doi 10.7937/K9/TCIA.2017.7hs46erv) | j.71, j.292 | **New**: not in refs.bib or main_revised. |
| Holm1979 | j.210, s.219 | In refs.bib, but main_revised cites it only in a commented-out paragraph (main_revised.tex:235), so it is **not in main_revised's reference list**. |
| Sidak1967 | j.210, s.219 | Same as Holm1979. |
| Efron1979bootstrap | j.211, s.221 | Same as Holm1979. |

All other keys (37 in journal.tex, 28 in supplementary.tex) are cited in main_revised. Several entries have the same work with corrected metadata (DOIs and pages added; Taleb and Hara moved from arXiv to their published versions; LIDC-IDRI changed to @misc [dataset] v4). Those are not additions.

## Verified correct
- **Numbers:** every number in the abstract, Tables 1–3, Results, Discussion and Tables S4–S9. The model comparison was re-run, and the bootstrap recomputed at full precision with seed 42 and 2,000 resamples (+0.012 [−0.004, +0.029]; −0.045 [−0.091, −0.003]; −0.057 [−0.096, −0.020]). The fold SDs, gene overlaps and the four hand-corrected cells also match.
- **Supplementary File 2:** consistent with Table 2, Table 3 and Fig. 4.
- **Inputs:** all 21 residual and transformer run configs use only pre-operative inputs (clinical_pathology, clinical_genomics and other_features are disabled), and the baseline uses exactly 57 features.
- **Parameter counts** rebuilt from the run configs: 6,805,953 total (1,831,424 / 512,000 / 3,638,208 / 824,321) and 43,796.
- **Preprocessing, models, pretraining, evaluation and diagrams** match the code apart from the points above. The Fig. S1 panel labels are now correct.
- **Guide items that comply:**
  - Title page.
  - Structured abstract of 246 words with no references.
  - 8 keywords.
  - 40 references, exactly at the limit.
  - Tables: booktabs, no vertical rules, in citation order.
  - Figure_1–4.pdf with embedded fonts, cited in order.
  - Funding and GenAI declarations in the required wording and position.
  - American spelling in the main text.
  - Supplementary items numbered S1… in citation order; File 2 has a README sheet.
- **Not required by this journal:** highlights, CRediT, CLAIM/TRIPOD-AI checklists, line numbers.

## Count review (2026-12-20, after all fixes above)

| Requirement (guide p. 2) | Limit | Now | Status |
|---|---|---|---|
| Abstract | ≤ 250 words, structured, no refs | 249 (texcount); 246 tokens with numbers | OK |
| Keywords | 6–10 | 8 | OK |
| References (main) | ≤ 40 | **39** (−Brennecke, −Grinsztajn, +Xena) | OK, one slot free |
| Words | ≤ 4,000 incl. abstract and legends | abstract 249 + body 2,749 + headings 57 + legends 463 = **3,518**; with table content (383) **3,901** | OK either way |

Body = Introduction 405, Literature Review 434, Methods 1,055, Results 241, Discussion 614 (texcount, inline math not counted). Not counted: title page, keywords, declarations (~270), references. Cross-check from the PDF text (numbers counted, figure-internal text and line numbers removed) gives about 3,750.
Supplement: 33 references (no limit stated); it now also cites nsclcradiogenomicsdataset and TCGA2014luad/TCGA2012lusc, and no longer cites Zhou2018map.

### Citation provenance update (task 6)
New relative to main_revised: still only **nsclcradiogenomicsdataset** (now in both files). Holm1979, Sidak1967 and Efron1979bootstrap remain (in refs.bib, but commented out in main_revised). Goldman2020xena, TCGA2014luad and TCGA2012lusc are cited in main_revised.

