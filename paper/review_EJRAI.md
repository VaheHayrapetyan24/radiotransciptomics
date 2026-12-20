# Pre-submission review — journal.tex / supplementary.tex (EJR AI)

Checked 2026-12-19. Line numbers refer to `paper/journal.tex` (j.) and `paper/supplementary.tex` (s.).
Task 4 (methods and diagrams vs code) was **not completed**: the subagent was stopped by a safety filter. Only the
gene-selection mismatch below was confirmed against the code.

## Must fix — all 8 applied 2026-12-20

Item 1 was recounted from the tumor masks (`outputs/fmcib_crop_coverage/`): 49 of 117 masks extend beyond the crop, 18 with more than 10% of the tumor outside; j.145 now says so. Item 6 uses section references for early forward references; tables are now first cited in order S1–S9. Item 8 is the new Table S9 (cited at j.214 and j.274). Item 7 added the TCIA dataset only, so the reference list is exactly 40.

| # | Where | Problem | Fix |
|---|---|---|---|
| 1 | j.145 | "two of the 117 tumors were larger than the [50 mm] crop". PyRadiomics shape features: 49/117 have Maximum3DDiameter > 50 mm, 27/117 MajorAxisLength > 50, 4/117 even LeastAxisLength > 50. The "2" came from a visual note in FEATURES.md (R01-054, R01-112). | Recount with the masks' extents along the crop axes, or write e.g. "the maximum diameter of 49 of 117 tumors exceeds 50 mm". Also affects the Future-work sentence (j.282), which then becomes a stronger point. |
| 2 | Fig. S1 (`figures/tokenizer_decoder_journal.tex:55,85`) | Panel labels swapped: drawing says (a) Gene decoder / (b) Radiomic Tokenizer; caption (s.110) and text (s.66 "S1a" tokenizer, s.74 "S1b" decoder) say the opposite. | Swap the labels (and ideally the panel positions). |
| 3 | j.124 | HVGs "\cite{Brennecke2013hvg}" implies Brennecke's CV²/spike-in method; code ranks by plain variance of log10 expression (`utils/data/preprocessing.py:33`). | "the 2,000 genes with the highest variance of log expression"; keep Brennecke only at j.92 as concept. |
| 4 | j.66 | Trivizakis 2023 predicts survival / chemotherapy response from radiomics + RNA-seq + clinical, not gene expression. | Reword ("combining imaging with transcriptomics for outcome prediction") or cite a different study. |
| 5 | j.70, j.114 | "87 semantic image features…" is from Zhou 2018, not Bakr 2018. Bakr describes 211 subjects with CT, 130 with RNA-seq; GSE103584 is only the GEO RNA-seq series, CT/segmentations/AIM are on TCIA. | Add `\cite{Zhou2018map}` to the 87-feature clause; call the source "the NSCLC Radiogenomics collection (TCIA; RNA-seq in GEO GSE103584)". |
| 6 | Supplementary tables | Not numbered in order of first citation (first cited: S4, S3, S5, S1, S6, S7, S8, S2). Elsevier asks for citation order. | Replace early forward refs at s.48/50/58/60/164/166 with section refs, cite S1+S2 together at s.64, cite S4–S5 at s.250 and S6–S8 at s.299. Keeps the S3–S6 numbers used by journal.tex. |
| 7 | Dataset citations | TCIA NSCLC Radiogenomics (doi 10.7937/K9/TCIA.2017.7hs46erv), GEO GSE103584 and UCSC Xena are used but not cited; Data availability says "sources cited above". Guide asks for data references tagged [dataset]. | Add at least the TCIA collection. Reference cap: currently 39/40 — adding TCIA + statsmodels = 41, so drop one weak one (katrib2016 or the farooq2024 preprint). |
| 8 | j.214, j.274 | Residual correlation +0.045 (CI +0.001 to +0.089), occlusion drops (NGTDM/GLSZM/FMCIB), and "gain on axis 2" have no table/figure in either file (values are correct — see below). | Add a short supplementary table (cited last, e.g. S9) or cite the supplement section. |

## Should fix — applied 2026-12-20

No citations were added to the main text (still exactly 40). Unsupported claims were rewritten instead: j.68 now cites Vaswani (already in the list), the single-cell foundation-model clause at j.108 was replaced, Taleb and Grinsztajn wording softened. MONAI, Xena and GENCODE are cited in Supplementary Section S6 (no reference limit there), and the main text points to S6 for them and statsmodels. All bib fixes applied and DOIs re-resolved; He 2022 MAE pages are 15979–15988 (IEEE pagination, matches the DOI), not 16000–16009. Jaegle removed from journal.bib (unused). MONAI 1.4.0 added to the S6 package list. Only remaining bibtex warning: Gidaris 2018 (ICLR, no page numbers). `scripts/ablation_tables.py` still double-rounds; the four table cells were corrected by hand, so regenerating the tables would reintroduce them unless the script reads full-precision values.


- **Grinsztajn 2022 (j.276)** compares tree models with deep nets on ~10k-sample tabular data; not "simple/linear models on small cohorts". Soften the wording.
- **Taleb 2020 (j.100)**: "good results across all segmentation experiments" overstates it (rotation was below RPL/CPC on BraTS) → "competitive results".
- **Missing citations**: single-cell foundation models (j.108; e.g. Geneformer doi 10.1038/s41586-023-06139-9, scGPT doi 10.1038/s41592-024-02201-0); "transformer has revolutionized" (j.68; cite Vaswani or tone down); statsmodels, MONAI, GENCODE, Xena named in Methods but not cited in the main text.
- **Published versions instead of preprints**: Taleb (NeurIPS 2020, pp. 18158–18172); Hara 3D ResNet (ICCVW 2017, doi 10.1109/ICCVW.2017.373, supplement only).
- **Missing DOIs/pages**: Bakr (10.1038/sdata.2018.202), Lambin (10.1016/j.ejca.2011.11.036), van Griethuysen (10.1158/0008-5472.CAN-17-0339), Sukhadia (10.1002/cam4.70509), Trivizakis (10.1186/s12938-023-01190-z), He MAE (pp. 16000–16009, 10.1109/CVPR52688.2022.01553), Grinsztajn (vol 35, pp. 507–520), Vaswani (NeurIPS 30, pp. 5998–6008), Pizurica (15(1):9886); supplement: statsmodels, Gorishniy, Paszke, Jaegle, Carion, Bachlechner. Clears the 13 bibtex "empty pages" warnings.
- **Bib formatting**: protect {3D}, {CT}, {Python}; Sukhadia title case and "Sad{\'e}e"; katrib quotes render as ”…”; mixed abbreviated/full journal names; `lungidridataset` should be @misc with version 4. `journal.bib:1` comment says 40 entries (it is 39).
- **Rounding in supplementary tables** (`scripts/ablation_tables.py` rounds already-4-decimal values): tab:abl_ladder s3 shuffled gain −0.025→−0.024, s3 real CI low −0.018→−0.017, s1a shuffled CI low −0.115→−0.114; tab:abl_offset row 1 and its text 0.128→0.127. Regenerate from full precision.
- **Feature group name**: j.116 "internal features (6)" vs Table S3 "Internal Emphysema" (contains fibrosis, necrosis, cavitation, reticulation too). Also "52 one-hot encoded" — attenuation and emphysema severity look ordinal → "52 semantic CT features (categorical ones one-hot encoded)".
- **Parameter split** (s.78): 1.8+0.5+3.6+0.8 = 6.7M vs 6.8M total. Exact: 1.83+0.512+3.64+0.82 = 6.806M — give one more decimal (1.83M, 0.51M, 3.64M, 0.82M).

## Guide compliance (Research Paper)

Applied 2026-12-20: FORTH address (ICS-FORTH, N. Plastira 100, Vassilika Vouton, Heraklion, Crete, 70013); Figure 4 redrawn (`--journal 5.95`: scatters in one row, stats and legend below each, transposed heatmap with readable values; legend says Holm–Šidák); Figure 1 legend enlarged; Figure 3 "centered"; Fig. S4 axis "baseline offset" in the journal-only copy `figures/ablation_gain_journal.pdf` (the shared `_preop` copy is untouched); sex-stratification sentence added to Limitations.

| Rule | Status |
|---|---|
| ≤ 4,000 words incl. abstract & legends | ~3,770 (abstract + body + captions/tables, without declarations); ~4,050 with declarations. OK, but little room for the additions above. |
| Abstract ≤ 250 words, structured, no refs | ~245 words, Purpose/Methods/Results/Conclusion. OK. |
| 6–10 keywords | 8. OK. |
| ≤ 40 references | 39. OK (see item 7). |
| Title page: full postal address for every affiliation, corresponding e-mail | **FORTH affiliation has no street address** (N. Plastira 100, Vassilika Vouton). E-mail present. |
| Tables editable, no vertical rules, cited, in order | Main: OK. Supplement: order — item 6. |
| Figures as separate files, Figure_N naming, cited in order, vector with embedded fonts | OK (Figure_1–4.pdf, fonts embedded). |
| Figure legibility | **Fig. 4b legend "Transformer only (19)" clipped at right edge**; Fig. 4d heatmap cell values too small to read; large empty gap between rows. |
| Consistent American/British English | Text is American; **Fig. 3 says "centred"** (`figures/residual_journal.tex:5`). |
| Terminology consistency | Fig. 4 legend "Holm-significant" vs Holm–Šidák in captions; Fig. S4 x-axis "pre-op offset" vs "baseline offset". |
| Ethics / funding / competing interests / CRediT / data availability | Present and in the required wording. Optionally add that TCIA data-use policies were followed. |
| Sex and gender (SAGER) | Definition given (j.116); add one line to Limitations that no sex-stratified analysis was done. |
| GenAI declaration before references, guide's title | OK. If the TikZ diagrams (Figs 1–3, S1–S3) were drafted with Claude Code, the guide also requires a disclosure **in each affected caption**. |
| Supplementary files cited, each with a caption | OK. Supplementary_File_1.pdf matches the current build. Fig. S5 floats past its section (add `\clearpage`). Supplementary File 2 column order differs from Table 2 (cosmetic). |
| Code link | Matches the git remote ("radiotransciptomics"); make sure the repo is public before submission. |

Editorial, not a rule: the title promises "Transformer Architectures", but the transformer is the weakest model and the main finding is the semantic-feature baseline. Reviewers may read the title as misleading.

## Verified correct

- **Every number in the abstract, Tables 2–3, Results and Discussion** matches the saved outputs (`outputs/comparison_preop/two_stage_vs_semantic_offset`, runs `run_1797076356`, `run_1797079795`, `baseline_preop_demo_semantic_1797081580/gse_pca`), several recomputed from pooled predictions. Bootstrap CIs reproduce with seed 42. Parameter counts: 6,805,953 and 43,796.
- All 21 runs behind the paper use only pre-operative inputs (no clinical_pathology / clinical_genomics / other_features).
- Methods counts (117 patients, 5 + 52 features, 93 PyRadiomics, 1,017 TCGA, 1,765 genes, ~80% FMCIB variance, |r| = 0.74, folds 93–94/23–24, 400,000 permutations, 2,000 resamples) and pretraining metrics match.
- Supplementary File 2: 1,765 genes; 178/202/93 significant; 73 shared; Holm–Šidák adjusted p recomputes; matches Fig. 4 counts in every panel.
- All `\ref`/`\cite` resolve; all hard-coded "Supplementary Section/Table/Fig. S…" references in journal.tex point to the right item with the right numbers; reverse references from the supplement are correct.
- All DOIs resolve; no fabricated references; the remaining 30+ citations support their claims.
- Not verifiable from outputs: "87 semantic features" (dataset description), GENCODE v36 mapping.
- `results_new.md` has two stale numbers (0.9%/1.3%, 59.6%); the paper is right.
