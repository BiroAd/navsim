"""navtest vs navhard for the selection rules of the RL model over the 4 full-pipeline runs (the runs of the stage chart,
plot_stage_scores.py: rl3_b0.005 and rl3_b0.005_pipe_s1-3, each from its own stage 2 / stage 3 seed and scored with
its own start model's heads): x = navtest v2 EPDMS, y = navhard EPDMS, one point per rule (mean over the 4 runs) with
error bars = SD over the runs. "Score heads" = the 4 runs' scorers alone (stage 2 heads selection, p3_aux ep 5 and
p3_aux_s1-3); "+ consistency" = the consistency rule (ec_aware_selection.py) on each base. The score-heads rules lie
far left (navtest 0.81-0.85), so the x-axis is broken: a narrow left panel for them and the main panel for the rest,
each with its own x-scale, one shared y-axis. A thin grey line joins each base rule to its consistency version.
Colours as in the trajectory figures. Latest timestamped CSV per output folder.
  python scripts/visualization/plot_rule_scatter.py --out <png>
"""
import argparse
import glob
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

E = Path(os.environ["NAVSIM_EXP_ROOT"])
SEEDS = ["rl3_b0.005_ep01"] + [f"rl3_b0.005_pipe_s{s}_ep01" for s in (1, 2, 3)]
HEADS = ["p3_aux_ep05", "p3_aux_s1_ep06", "p3_aux_s2_ep05", "p3_aux_s3_ep06"]
RULES = [  # key, label, navtest folders, navhard folders, colour (plot_qualitative STYLE); legend order as the tables
    ("argmax", "Policy (argmax)", [f"{s}_argmax" for s in SEEDS], [f"{s}_argmax" for s in SEEDS], "#1f77b4"),
    ("heads", "Score heads", [f"{h}_score_heads" for h in HEADS], [f"{h}_score_heads" for h in HEADS], "#ff7f0e"),
    ("short", "Shortlist (k = 256)", [f"{s}_shortlist_k256" for s in SEEDS], [f"{s}_shortlist_k256" for s in SEEDS],
     "#2ca02c"),
    ("mix", "Mixture (λ = 10)", [f"{s}_mixture_lam10" for s in SEEDS], [f"{s}_mixture_lam10" for s in SEEDS], "#9467bd"),
    ("argmax_ec", "Policy + consistency", [f"{s}_own_ecseq_argmax_n64_argmax" for s in SEEDS],
     [f"{s}_own_ec_argmax_n64_argmax" for s in SEEDS], "#17becf"),
    ("heads_ec", "Score heads + consistency", [f"{s}_own_ecseq_heads_n64_argmax" for s in SEEDS],
     [f"{s}_own_ec_heads_n64_argmax" for s in SEEDS], "#a6540a"),
    ("short_ec", "Shortlist + consistency", [f"{s}_own_ecseq_short256_n64_argmax" for s in SEEDS],
     [f"{s}_own_ec_short256_n64_argmax" for s in SEEDS], "#006d2c"),
    ("mix_ec", "Mixture + consistency", [f"{s}_own_ecseq_mix10_n64_argmax" for s in SEEDS],
     [f"{s}_own_ec_mix10_n64_argmax" for s in SEEDS], "#d62728"),
]
LEFT = ("heads", "heads_ec")  # drawn in the narrow left panel
GREY = "#52514e"


def latest(folder):
    fs = [f for f in glob.glob(f"{folder}/*/*.csv") if re.search(r"/\d{4}(\.\d{2}){5}\.csv$", f)]
    return max(fs, key=os.path.getmtime) if fs else None


def navtest(name):
    f = latest(E / "pdm_navtest" / f"{name}_non_reactive_split")
    if f is None:
        return np.nan
    d = pd.read_csv(f)
    return float(d[d.token.astype(str) == "average_all_frames"].iloc[-1].score)


def navhard(name):
    f = latest(E / "pdm_navhard_two_stage" / f"{name}_reactive_split")
    if f is None:
        return np.nan
    return float(pd.read_csv(f).set_index("token").loc["extended_pdm_score_combined", "score"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plt.rcParams.update({"font.size": 8})
    pts = {}
    for key, lab, nt, nh, col in RULES:
        x, y = np.array([navtest(f) for f in nt]), np.array([navhard(f) for f in nh])
        assert not (np.isnan(x).any() or np.isnan(y).any()), f"{lab}: missing values {x} {y}"
        pts[key] = (x.mean(), y.mean(), x.std(ddof=1), y.std(ddof=1))
        print(f"{lab}: navtest {x.mean():.4f} ± {x.std(ddof=1):.4f}, navhard {y.mean():.4f} ± {y.std(ddof=1):.4f}")
    fig, (axl, axr) = plt.subplots(1, 2, sharey=True, figsize=(4.6, 3.9), gridspec_kw=dict(width_ratios=[1, 3.2],
                                                                                           wspace=0.06))
    for ax, keys in ((axl, LEFT), (axr, [r[0] for r in RULES if r[0] not in LEFT])):
        for base in [k for k in keys if not k.endswith("_ec")]:  # base rule -> its consistency version
            if base + "_ec" in keys:
                ax.plot([pts[base][0], pts[base + "_ec"][0]], [pts[base][1], pts[base + "_ec"][1]], color="#c9c8c3",
                        linewidth=0.8, zorder=1)
        for key, lab, _, _, col in RULES:
            if key in keys:
                x, y, sx, sy = pts[key]
                ax.errorbar(x, y, xerr=sx, yerr=sy, color=col, marker="o", markersize=4.5, capsize=2, elinewidth=0.9,
                            markeredgecolor="white", markeredgewidth=0.6, label=lab, zorder=3)
        ax.grid(True, color="#e6e5e1", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=GREY, labelsize=7)
        ax.spines["top"].set_visible(False)
    lo = min(pts[k][0] - pts[k][2] for k in LEFT)
    hi = max(pts[k][0] + pts[k][2] for k in LEFT)
    axl.set_xlim(lo - 0.006, hi + 0.006)
    axl.set_xticks([t for t in (0.81, 0.83, 0.85) if lo - 0.006 < t < hi + 0.006])
    rx = [pts[r[0]][0] + s * pts[r[0]][2] for r in RULES if r[0] not in LEFT for s in (-1, 1)]
    axr.set_xlim(min(rx) - 0.004, max(rx) + 0.004)
    # the break: the facing spines hidden, two short diagonals on each side of the gap (same angle in both panels)
    axl.spines["right"].set_visible(False)
    axr.spines["left"].set_visible(False)
    axr.spines["right"].set_visible(False)
    axr.tick_params(axis="y", left=False)
    d = dict(marker=[(-1, -1.6), (1, 1.6)], markersize=7, linestyle="none", color=GREY, mec=GREY, mew=0.9, clip_on=False)
    axl.plot([1, 1], [0, 1], transform=axl.transAxes, **d)
    axr.plot([0, 0], [0, 1], transform=axr.transAxes, **d)
    axl.set_ylabel("navhard EPDMS", fontsize=8, color=GREY)
    fig.supxlabel("navtest v2 EPDMS", fontsize=8, color=GREY, y=0.205)
    h, l = [], []
    for a in (axl, axr):
        hh, ll = a.get_legend_handles_labels()
        h += hh
        l += ll
    order = [r[1] for r in RULES]  # legend in table order: the four bases, then their consistency versions
    hl = sorted(zip(h, l), key=lambda t: order.index(t[1]))
    fig.legend([t[0] for t in hl], [t[1] for t in hl], loc="lower center", ncol=2, fontsize=6.8, frameon=False,
               handletextpad=0.4, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.98, bottom=0.30)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(args.out)


if __name__ == "__main__":
    main()
