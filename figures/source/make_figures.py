"""Redesigned figures for the SupportScope paper.

Empirical values are loaded from validated output CSVs in the DATA section.
The constructed example retains the manuscript values.
Outputs vector PDFs for LaTeX and PNG previews.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.lines import Line2D
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.0,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})
# Okabe-Ito palette (colour-blind safe)
GREEN = "#009E73"
GREY = "#8C8C8C"
LIGHT = "#C8C8C8"
ORANGE = "#E69F00"
VERMIL = "#D55E00"
BLUE = "#0072B2"
SKY = "#56B4E9"
INK = "#222222"

MODELS = ["DETRPose-S", "Keypoint R-CNN", "ViTPose+ Small", "YOLO11n-Pose"]

# ---------------------------------------------------------------- DATA
# Empirical values come from the validated result files, not rounded figure labels.
import csv
DATA_DIR = OUT / "data"
MODEL_KEYS = dict(zip(MODELS, ["detrpose_s", "torchvision_keypointrcnn", "vitpose_plus_small", "yolo11n_pose"]))
with (DATA_DIR / "record_model_results.csv").open(encoding="utf-8-sig") as f:
    DATA = {(r["setting"], r["model"], r["format"]): r for r in csv.DictReader(f)}
def result_data(setting):
    out = {}
    for name, key in MODEL_KEYS.items():
        r0, r1 = DATA[setting, key, "OKS record"], DATA[setting, key, "sensitivity record"]
        out[name] = tuple(float(x) for x in [r1["source_AP"], r1["official_target_AP"], r0["AP_lower"], r0["AP_upper"], r1["AP_lower"], r1["AP_upper"]])
    return out
COCO_053 = result_data("COCO053")
COCO_FULL = result_data("COCOFULL")
OCH_053 = result_data("OCH053")
with (DATA_DIR / "oracle_results.csv").open(encoding="utf-8-sig") as f:
    ORACLE_DATA = {(r["model"], r["mode"]): r for r in csv.DictReader(f)}
WIDTHS = {name: tuple(float(ORACLE_DATA[key, mode]["width_AP_points"]) for mode in ["b1", "preference", "threshold", "threshold_preference", "SupportScope"]) for name, key in MODEL_KEYS.items()}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None, "ModDate": None, "Author": "", "Creator": "Matplotlib"})
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=220)
    plt.close(fig)


# ================================================================ Figure 1
def figure1():
    """Teaser: raising every OKS can lower AP under greedy matching."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.75))
    fig.subplots_adjust(wspace=0.55, left=0.02, right=0.98, top=0.86, bottom=0.14)
    D = {"d1": (0.0, 1.0), "d2": (0.0, 0.0)}
    G = {"g1": (1.0, 1.0), "g2": (1.0, 0.0)}
    panels = [
        dict(title="Original area $A$",
             oks={("d1", "g1"): 0.541, ("d1", "g2"): 0.497,
                  ("d2", "g1"): 0.050, ("d2", "g2"): 0.905},
             match={("d1", "g1"), ("d2", "g2")}, unmatched=set(),
             ap="AP@0.5 = 1.00"),
        dict(title="Area $1.5A$ (every OKS rises)",
             oks={("d1", "g1"): 0.594, ("d1", "g2"): 0.627,
                  ("d2", "g1"): 0.135, ("d2", "g2"): 0.936},
             match={("d1", "g2")}, unmatched={"d2"},
             ap="AP@0.5 = 0.50"),
    ]
    tau = 0.5
    for ax, p in zip(axes, panels):
        ax.set_xlim(-0.42, 1.30)
        ax.set_ylim(-0.56, 1.30)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(p["title"], pad=4)
        # edges
        for (d, g), v in p["oks"].items():
            (x0, y0), (x1, y1) = D[d], G[g]
            if (d, g) in p["match"]:
                ax.plot([x0, x1], [y0, y1], color=GREEN, lw=3.2, zorder=1,
                        solid_capstyle="round")
            elif v >= tau:
                ax.plot([x0, x1], [y0, y1], color=GREY, lw=1.1, zorder=1)
            else:
                ax.plot([x0, x1], [y0, y1], color=LIGHT, lw=1.0, ls=(0, (3, 2)),
                        zorder=1)
            # label position: horizontals at middle, diagonals near detections
            t = 0.5 if y0 == y1 else 0.30
            lx, ly = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            if y0 == y1:
                ly += 0.11
            bold = (d, g) in p["match"]
            ax.text(lx, ly, f"{v:.3f}", ha="center", va="center",
                    fontsize=8.5, fontweight="bold" if bold else "normal",
                    color=INK if v >= tau else GREY, zorder=3,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
        # detection nodes
        for name, (x, y) in D.items():
            un = name in p["unmatched"]
            box = FancyBboxPatch((x - 0.14, y - 0.12), 0.28, 0.24,
                                 boxstyle="round,pad=0.02,rounding_size=0.05",
                                 fc="#FCE9C8" if un else "white",
                                 ec=VERMIL if un else INK, lw=1.4 if un else 0.9,
                                 zorder=4)
            ax.add_patch(box)
            ax.text(x, y, f"$d_{name[1]}$", ha="center", va="center", zorder=5,
                    fontsize=9.5)
            score = "0.9" if name == "d1" else "0.8"
            ax.text(x - 0.20, y, f"score\n{score}", ha="right", va="center",
                    fontsize=7, color=GREY, linespacing=1.0)
            if un:
                ax.text(x, y - 0.16, "unmatched", ha="center", va="top",
                        fontsize=7.5, color=VERMIL, fontweight="bold")
        # GT nodes
        for name, (x, y) in G.items():
            ax.add_patch(Circle((x, y), 0.13, fc="white", ec=INK, lw=0.9, zorder=4))
            ax.text(x, y, f"$g_{name[1]}$", ha="center", va="center", zorder=5,
                    fontsize=9.5)
        ax.text(0.5, -0.55, p["ap"], ha="center", va="bottom", fontsize=9,
                fontweight="bold", color=INK)
    # arrow between panels
    fig.text(0.5, 0.60, "enlarge both\nnormalizing areas", ha="center", va="bottom",
             fontsize=7.5, color=GREY, linespacing=1.15)
    fig.patches.append(FancyArrowPatch((0.455, 0.55), (0.545, 0.55),
                                       transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=12,
                                       lw=1.0, color=INK))
    # legend
    handles = [Line2D([], [], color=GREEN, lw=3.0, label="greedy match"),
               Line2D([], [], color=GREY, lw=1.1, label="OKS ≥ 0.5, not chosen"),
               Line2D([], [], color=LIGHT, lw=1.0, ls=(0, (3, 2)), label="OKS < 0.5")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02), handlelength=2.2, columnspacing=1.6)
    save(fig, "fig1_nonmonotone")


# ================================================================ Figure 2
def figure2():
    """Pipeline: the record separates certification from the predictions."""
    fig = plt.figure(figsize=(6.5, 2.45))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.05, 0.05), 6.35, 4.75,
                                boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#F3F3F3", ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((6.6, 0.05), 6.35, 4.75,
                                boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#E8F4EF", ec="none", zorder=0))
    ax.text(0.3, 4.48, "At evaluation time: predictions available", fontsize=8.5,
            fontweight="bold", color=INK, va="center")
    ax.text(6.85, 4.48, "Later: only the record is kept", fontsize=8.5,
            fontweight="bold", color=GREEN, va="center")

    def box(x, y, w, h, text, ec=INK, lw=0.9, fs=8, weight="normal", fc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight=weight, zorder=3, linespacing=1.25)

    def arrow(p0, p1, color=INK):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9,
                                     lw=0.9, color=color, zorder=1,
                                     shrinkA=0, shrinkB=0))

    # evaluation time
    box(0.3, 2.55, 2.2, 1.35, "Predicted\nkeypoints and\nannotations")
    box(3.3, 3.3, 2.6, 0.75, "Official evaluator\n→ source AP")
    box(3.3, 2.25, 2.6, 0.65, "Prediction holder")
    arrow((2.5, 3.45), (3.3, 3.62))
    arrow((2.5, 2.95), (3.3, 2.6))
    ax.text(0.3, 1.05, "Predicted coordinates\nare not stored", fontsize=7.8,
            color=VERMIL, va="center", linespacing=1.2)

    # record bridges the two phases
    ax.add_patch(FancyBboxPatch((4.2, 0.3), 4.6, 1.5,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=GREEN, lw=1.4, zorder=2))
    ax.text(4.4, 1.55, "Evaluation record", fontsize=8, fontweight="bold",
            va="center", zorder=3)
    lines = [r"$\bullet$  per pair: OKS $\hat{Q} \pm \epsilon_s$ and",
             r"    sensitivity interval $[D^-, D^+]$",
             r"$\bullet$  detection IDs, scores and areas",
             r"$\bullet$  ground-truth metadata"]
    for i, ln in enumerate(lines):
        ax.text(4.4, 1.22 - i * 0.255, ln, fontsize=7.6, va="center", zorder=3)
    arrow((4.6, 2.25), (4.6, 1.8))

    # later
    box(8.85, 3.3, 2.1, 0.7, "New area rule")
    box(8.35, 1.95, 3.1, 0.95, "SupportScope\n", ec=GREEN, lw=1.4, weight="bold")
    ax.text(9.9, 2.2, "OKS bounds → matching → AP", ha="center", va="center",
            fontsize=6.9, color=GREY, zorder=3)
    box(11.65, 2.08, 1.22, 0.7, "AP interval\n$[L, U]$", ec=GREEN, lw=1.2,
        fc="#D5EEE5")
    arrow((9.9, 3.3), (9.9, 2.9))
    arrow((8.8, 1.45), (9.2, 1.95))
    arrow((11.45, 2.43), (11.65, 2.43))
    ax.text(10.95, 0.95, "Guarantee: for every prediction set\nconsistent with the record,\n"
            r"$L \leq$ AP under the new rule $\leq U$", ha="center", va="center",
            fontsize=7.6, color=INK, linespacing=1.3)
    save(fig, "fig2_pipeline")


# ================================================================ results figure
def figure_results():
    """Certified AP change under three rules (replaces Fig. 1b and Tables 2/4/5)."""
    settings = [("COCO, 0.53 × box", COCO_053),
                ("COCO, full box", COCO_FULL),
                ("OCHuman, 0.53 × box", OCH_053)]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.15), sharey=True)
    fig.subplots_adjust(wspace=0.12, left=0.155, right=0.99, top=0.84, bottom=0.30)
    ys = list(range(len(MODELS)))[::-1]
    for ax, (title, data) in zip(axes, settings):
        for y, m in zip(ys, MODELS):
            s, t, ol, oh, sl, sh = data[m]
            ax.plot([ol - s, oh - s], [y, y], color=LIGHT, lw=6.5,
                    solid_capstyle="butt", zorder=1)
            ax.plot([sl - s, sh - s], [y, y], color=GREEN, lw=3.2,
                    solid_capstyle="butt", zorder=2)
            ax.plot(t - s, y, marker="o", ms=4.2, color=INK, zorder=3)
        ax.axvline(0, color=VERMIL, lw=0.9, ls=(0, (4, 2)), zorder=2.5)
        ax.set_axisbelow(True)
        ax.set_title(title, pad=4)
        ax.set_yticks(ys)
        ax.set_yticklabels(MODELS)
        ax.set_ylim(-0.6, len(MODELS) - 0.4)
        ax.grid(axis="x", color="#EEEEEE", lw=0.6, zorder=-1)
        ax.set_xlabel("AP change (points)")
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlim(-2.2, 4.2)
    axes[1].set_xlim(-1.0, 19.0)
    axes[2].set_xlim(-14.5, 1.5)
    handles = [Line2D([], [], color=LIGHT, lw=6.5, label="OKS-only bound"),
               Line2D([], [], color=GREEN, lw=3.2, label="SupportScope bound"),
               Line2D([], [], color=INK, marker="o", ms=4.2, lw=0,
                      label="true change"),
               Line2D([], [], color=VERMIL, lw=0.9, ls=(0, (4, 2)),
                      label="no change")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.57, -0.03), handlelength=2.0, columnspacing=1.6)
    save(fig, "fig_results_three_rules")


# ================================================================ Figure 3
def figure3():
    """Where the OKS-only uncertainty comes from (oracle analysis)."""
    conds = [  # index into WIDTHS tuple, label, colour, marker, size, filled
        (1, "oracle: matching preferences", GREY, "s", 34, True),
        (4, "SupportScope (no oracle)", GREEN, "D", 34, True),
        (2, "oracle: threshold decisions", BLUE, "o", 34, True),
        (3, "oracle: both", SKY, "o", 95, False),
    ]
    fig, ax = plt.subplots(figsize=(5.4, 2.0))
    fig.subplots_adjust(left=0.20, right=0.98, top=0.95, bottom=0.36)
    ys = list(range(len(MODELS)))[::-1]
    for y, m in zip(ys, MODELS):
        w = WIDTHS[m]
        ax.plot([0, 100], [y, y], color="#EEEEEE", lw=1.0, zorder=0)
        for idx, lab, col, mk, sz, filled in conds:
            pct = 100 * w[idx] / w[0]
            ax.scatter(pct, y, s=sz, marker=mk, zorder=3 if filled else 2,
                       facecolor=col if filled else "none", edgecolor=col,
                       linewidth=1.3)
    ax.axvline(100, color=INK, lw=0.8)
    ax.text(98.5, len(MODELS) - 0.45, "OKS-only = 100%", ha="right",
            va="center", fontsize=7.5, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels(MODELS)
    ax.set_ylim(-0.6, len(MODELS) - 0.2)
    ax.set_xlim(0, 104)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Remaining interval width, relative to OKS-only")
    handles = [Line2D([], [], lw=0, marker=mk, ms=(sz ** 0.5) * 0.95,
                      markerfacecolor=col if filled else "none",
                      markeredgecolor=col, markeredgewidth=1.3, label=lab)
               for _, lab, col, mk, sz, filled in conds]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.58, -0.04), columnspacing=1.4, handletextpad=0.4)
    save(fig, "fig3_uncertainty_sources")


if __name__ == "__main__":
    figure1()
    figure2()
    figure_results()
    figure3()
    print("done")
