"""
Slide figure: the 70 per-patient features of the semantic + clinical feature table, as the
share of patients that have each feature. Binary features are bars; features with more
than two levels are 100% stacked bars. Features that are constant in the cohort are left
out and listed in a footnote.

    uv run python -m scripts.figures.dataset_features_slide
    uv run python -m scripts.figures.dataset_features_slide --no-title   # for a deck title placeholder

Writes outputs/dataset_features_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from scripts.figures.style import COLOR, MARGIN_X, SIZE, SLIDE_H_IN, SLIDE_W_IN, new_slide, save, section_heading, slide_title


def B(col, label):
    return ("bin", col, label)


def O(col, label, levels):
    return ("ord", col, label, levels)


# Attenuation coding is assumed (1 = ground-glass, 2 = part-solid, 3 = solid); see STYLE_GUIDE.md.
COLUMNS = [
    ("CT semantic features (AIM)", "ct", [
        ("Lung background", [B("emphysema", "Emphysema"), B("emphysema_severity", "Emphysema (severe)"),
                             B("fibrosis", "Fibrosis"), B("centrilobular_nodules___diffuse_rb_type_nodules", "Centrilobular nodules")]),
        ("Location", [B("axial_peripheral", "Peripheral (axial)"), B("lobe_rul", "RUL"), B("lobe_rml", "RML"), B("lobe_rll", "RLL"),
                      B("lobe_lul", "LUL"), B("lobe_lingula", "Lingula"), B("lobe_lll", "LLL")]),
        ("Shape", [B("shape_round", "Round"), B("shape_oval", "Oval"), B("shape_complex", "Complex"), B("shape_polygonal", "Polygonal")]),
        ("Attenuation", [O("nodule_attenuation_ordinal", "Attenuation", {1: "GG", 2: "Part-solid", 3: "Solid"})]),
        ("Periphery", [B("periphery_normal", "Normal"), B("periphery_emphysema", "Emphysema"), B("periphery_fibrosis", "Fibrosis")]),
    ]),
    ("CT semantic features (cont.)", "ct", [
        ("Margin (primary)", [B("margin_primary_smooth", "Smooth"), B("margin_primary_irregular", "Irregular"),
                              B("margin_primary_lobulated", "Lobulated"), B("margin_primary_spiculated", "Spiculated"),
                              B("margin_primary_poorly_defined", "Poorly defined")]),
        ("Margin (secondary)", [B("margin_secondary_smooth", "Smooth"), B("margin_secondary_irregular", "Irregular"),
                                B("margin_secondary_lobulated", "Lobulated"), B("margin_secondary_spiculated", "Spiculated"),
                                B("margin_secondary_poorly_defined", "Poorly defined")]),
        ("Internal features", [B("calcification_present", "Calcification"), B("internal_air_bronchogram", "Air bronchogram"),
                               B("internal_necrosis", "Necrosis"), B("internal_reticulation", "Reticulation")]),
        ("Associated findings", [B("satellite_nodules", "Satellite nodules"), B("nodules_same_lung", "Nodules, same lung"),
                                 B("nodules_contralateral", "Nodules, contralateral"), B("finding_pleural_attachment", "Pleural attachment"),
                                 B("finding_pleural_retraction", "Pleural retraction"), B("finding_vessel_attachment", "Vessel attachment"),
                                 B("finding_bronchus_attachment", "Bronchus attachment"), B("finding_vascular_convergence", "Vascular convergence"),
                                 B("finding_septal_thickening", "Septal thickening"),
                                 O("finding_entering_airway", "Entering airway", {0: "No", 0.5: "½", 1: "Yes"})]),
    ]),
    ("Clinical, pathology & molecular", "clinical", [
        ("Demographics", [B("gender_male", "Male"), B("smoking_never", "Never smoker"), B("smoking_former", "Former smoker"),
                          B("smoking_current", "Current smoker")]),
        ("Histology & stage", [B("histology_adeno", "Adenocarcinoma"), B("histology_squamous", "Squamous cell"),
                               O("histo_grade", "Grade", {1: "G1", 2: "G2", 3: "G3"}),
                               O("t_stage", "T stage", {1: "T1", 2: "T2", 3: "T3", 4: "T4"}),
                               O("n_stage", "N stage", {0: "N0", 1: "N1", 2: "N2"})]),
        ("Invasion", [B("lymphovascular_invasion", "Lymphovascular"), B("pleural_invasion", "Pleural")]),
        ("Mutations", [B("egfr_mutant", "EGFR mutant"), B("kras_mutant", "KRAS mutant")]),
        ("Tumor location (clinical)", [B("tumor_loc_rul", "RUL"), B("tumor_loc_rml", "RML"), B("tumor_loc_rll", "RLL"),
                                       B("tumor_loc_lul", "LUL"), B("tumor_loc_l_lingula", "Lingula"), B("tumor_loc_lll", "LLL")]),
    ]),
]

# measured on the tumor tissue (pathology report, molecular testing): not used by any model (thesis
# paragraph "Excluded clinical variables"); drawn in grey
EXCLUDED = {"Histology & stage", "Invasion", "Mutations"}
GREY, GREY_RAMP = "#a8a8a8", ["#e3e3e3", "#cdcdcd", "#a8a8a8", "#8c8c8c"]

OMITTED = ("periphery scarring, bronchovascular thickening, centrilobular finding, cavitation, "
           "large-cell histology, ALK translocation, % ground-glass")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/ct_semantic_clinical_features.csv")
    ap.add_argument("--out", default="outputs/dataset_features_slide")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    d = pd.read_csv(args.features)
    n = len(d)

    fig = new_slide()
    top = slide_title(
        fig, "NSCLC Radiogenomics: per-patient features",
        "47 radiologist-annotated CT semantic features (AIM) + 23 clinical labels · bars = % of patients"
        " · grey = measured on tumor tissue, not used",
        show=not args.no_title,
    )
    # Row pitch from the tallest column so everything fits between the heading and the footnote.
    lines = max(sum(1 + len(rows) + 0.25 for _, rows in groups) for _, _, groups in COLUMNS)
    line = (top - 0.035 - 0.07) / (lines + 0.3)

    col_w = (1 - 2 * MARGIN_X - 2 * 0.035) / 3
    lab_w = 0.128
    for c, (title, theme, groups) in enumerate(COLUMNS):
        x0 = MARGIN_X + c * (col_w + 0.035)
        color, ramp = COLOR[theme], COLOR[f"{theme}_ramp"]
        section_heading(fig, x0, x0 + col_w, top - 0.005, title, color)
        bx0, bw = x0 + lab_w, col_w - lab_w - 0.04
        y = top - 0.02
        for gname, rows in groups:
            y -= line
            excluded = gname in EXCLUDED
            color, ramp = (GREY, GREY_RAMP) if excluded else (COLOR[theme], COLOR[f"{theme}_ramp"])
            fig.text(x0, y, gname.upper() + (" · not used (tissue)" if excluded else ""), fontsize=SIZE["group"],
                     weight="bold", color=COLOR["text2"], va="center")
            for r in rows:
                y -= line
                fig.text(x0 + 0.006, y, r[2], fontsize=SIZE["body"], va="center",
                         color=COLOR["text2"] if excluded else COLOR["text"])
                h = line * 0.62
                fig.add_artist(plt.Rectangle((bx0, y - h / 2), bw, h, color=COLOR["track"], lw=0, transform=fig.transFigure))
                if r[0] == "bin":
                    p = (d[r[1]] > 0).sum() / n
                    if p > 0:
                        fig.add_artist(FancyBboxPatch(
                            (bx0, y - h / 2), bw * p, h, boxstyle="round,pad=0,rounding_size=0.0015",
                            mutation_aspect=SLIDE_W_IN / SLIDE_H_IN, color=color, lw=0, transform=fig.transFigure))
                    fig.text(bx0 + bw + 0.005, y, f"{p * 100:.0f}%", fontsize=SIZE["value"], va="center")
                else:
                    counts = d[r[1]].value_counts()
                    levels = list(r[3].items())
                    shades = ramp if len(levels) == 4 else ramp[:3]
                    cx = bx0
                    for (k, lab), shade in zip(levels, shades):
                        p = counts.get(k, 0) / n
                        if p == 0:
                            continue
                        fig.add_artist(plt.Rectangle((cx, y - h / 2), bw * p - 0.001, h, color=shade, lw=0, transform=fig.transFigure))
                        if bw * p > 0.02:
                            text = f"{lab} {p * 100:.0f}%" if bw * p > 0.045 else lab
                            fig.text(cx + bw * p / 2, y, text, fontsize=SIZE["segment"], ha="center", va="center",
                                     color="white" if shade in ramp[2:] else COLOR["text"])
                        cx += bw * p
            y -= line * 0.25
        if theme == "clinical":
            fig.text(x0, y - line, f"Age: median {d.age.median():.0f} y (range {d.age.min()}–{d.age.max()})",
                     fontsize=SIZE["body"], va="center")

    fig.text(MARGIN_X, 0.03, f"{n} patients. Omitted (constant in this cohort): {OMITTED}."
             "  GG = ground-glass.", fontsize=SIZE["caption"], color=COLOR["text2"], va="center")
    save(fig, args.out)


if __name__ == "__main__":
    main()
