"""Official benchmark scores per training stage (the per-stage table of docs/final_evaluation.md, finding 70) as small
multiples: navtest v2 EPDMS, navtest v1 PDMS (v1 comfort), navhard EPDMS; x = training stage, one line for the path
with auxiliary losses and one without (mean +- SD over 4 seeds; stage 1 is the shared start, one run), and the
imitation-only phase 3 (same start) as a reference point. Rule per stage on the line:
  stage 1 phase 1: policy argmax (v2), heads (v1, navhard)     stage 2 phase 3: heads selection
  stage 3 policy head: shortlist k 256 (v1: shortlist_v1)      stage 4 RL: mixture lambda 10 (navtest, v1:
  mixture_v1), shortlist k 256 (navhard)
The final rules with the consistency rule (stage 4: mixture + consistency on navtest, shortlist + consistency on
navhard; mean +- SD over the same 4 runs) are drawn as a separate hollow marker at stage 4, joined to the line by a
dotted segment. navtest v1 has none: its final rule is the mixture itself.
Latest timestamped CSV per output folder.
  python scripts/visualization/plot_stage_scores.py --out <png>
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
AUX, HEADS, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"


def latest(folder, suffix=""):
    fs = [f for f in glob.glob(f"{folder}/*/*.csv") if re.search(rf"/\d{{4}}(\.\d{{2}}){{5}}{suffix}\.csv$", f)]
    return max(fs, key=os.path.getmtime)


def v2(name):
    d = pd.read_csv(latest(E / "pdm_navtest" / f"{name}_non_reactive_split"))
    return float(d[d.token.astype(str) == "average_all_frames"].iloc[-1].score)


def v1(name):
    d = pd.read_csv(latest(E / "pdm_navtest" / f"{name}_non_reactive_split", "_v1_comfort"))
    return float(d[~d.token.astype(str).str.startswith("average")].v1_pdms.mean())


def hard(name):
    try:
        f = latest(E / "pdm_navhard_two_stage" / f"{name}_reactive_split")
    except ValueError:  # p3_aux_policy_ep03 shortlist k256: 2026-11-08 re-evaluation folder (as collect_seed_study.py)
        f = latest(E / "pdm_navhard_two_stage" / f"{name}_reactive_split_cpu4_fastload")
    d = pd.read_csv(f).set_index("token")
    return float(d.loc["extended_pdm_score_combined", "score"])


S1 = {"v2": v2("p1d_total_ep10_argmax"), "v1": v1("p1d_total_ep10_score_heads_v1"),
      "hard": hard("p1d_total_ep10_score_heads")}
IMIT = {"v2": v2("p3_imitation_ep07_argmax"), "v1": v1("p3_imitation_ep07_argmax"),
        "hard": hard("p3_imitation_ep07_argmax")}  # stage 2 trained by imitation only (no score losses), same start
PATHS = {
    "aux": {2: ["p3_aux_ep05", "p3_aux_s1_ep06", "p3_aux_s2_ep05", "p3_aux_s3_ep06"],
            3: ["p3_aux_policy_ep03", "p3_aux_policy_s1_ep01", "p3_aux_policy_s2_ep02", "p3_aux_policy_s3_ep02"],
            4: ["rl3_b0.005_ep01"] + [f"rl3_b0.005_pipe_s{s}_ep01" for s in (1, 2, 3)]},
    "heads": {2: ["p3_heads_ep05", "p3_heads_s1_ep06", "p3_heads_s2_ep05", "p3_heads_s3_ep04"],
              3: ["p3_heads_policy_ep02", "p3_heads_policy_s1_ep03", "p3_heads_policy_s2_ep02",
                  "p3_heads_policy_s3_ep03"],
              4: ["rl3_heads_b0.005_ep01"] + [f"rl3_heads_b0.005_pipe_s{s}_ep01" for s in (1, 2, 3)]},
}
RULE = {2: {"v2": lambda n: v2(f"{n}_score_heads"), "v1": lambda n: v1(f"{n}_score_heads_v1"),
            "hard": lambda n: hard(f"{n}_score_heads")},
        3: {"v2": lambda n: v2(f"{n}_shortlist_k256"), "v1": lambda n: v1(f"{n}_shortlist_v1_k256"),
            "hard": lambda n: hard(f"{n}_shortlist_k256")},
        4: {"v2": lambda n: v2(f"{n}_mixture_lam10"), "v1": lambda n: v1(f"{n}_mixture_v1_lam10"),
            "hard": lambda n: hard(f"{n}_shortlist_k256")}}
# Stage 4 final rules with the consistency rule (hollow markers); none for v1 (the PDMS final rule is the mixture).
RULE_EC = {"v2": lambda n: v2(f"{n}_own_ecseq_mix10_n64_argmax"),
           "hard": lambda n: hard(f"{n}_own_ec_short256_n64_argmax")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    bench = [("v2", "navtest v2 (EPDMS)"), ("v1", "navtest v1 (PDMS)"), ("hard", "navhard (EPDMS)")]
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.6))
    rows = []
    for ax, (b, title) in zip(axes, bench):
        for path, col, lab, dx in [("aux", AUX, "with auxiliary losses", -0.06), ("heads", HEADS, "without auxiliary losses", 0.06)]:
            m, sd = [S1[b]], [0.0]
            for st in (2, 3, 4):
                vals = np.array([RULE[st][b](n) for n in PATHS[path][st]])
                m.append(vals.mean())
                sd.append(vals.std(ddof=1))
                rows.append((b, path, st, vals.mean(), vals.std(ddof=1)))
            x = np.array([1, 2, 3, 4]) + np.r_[0, [dx] * 3]
            ax.errorbar(x, m, yerr=sd, color=col, linewidth=1.4, marker="o", markersize=3.5, capsize=2, elinewidth=0.9,
                        markeredgecolor="white", label=lab)
            if b in RULE_EC:
                ec = np.array([RULE_EC[b](n) for n in PATHS[path][4]])
                rows.append((b, path, "4+EC", ec.mean(), ec.std(ddof=1)))
                ax.plot([x[-1], x[-1]], [m[-1], ec.mean()], color=col, linewidth=0.8, linestyle=":")
                ax.errorbar([x[-1]], [ec.mean()], yerr=[ec.std(ddof=1)], color=col, linestyle="", marker="o",
                            markersize=3.8, markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.0,
                            capsize=2, elinewidth=0.9, zorder=4)
        ax.plot([2], [IMIT[b]], marker="D", markersize=4.5, color="white", markeredgecolor=MUTED, markeredgewidth=1.1,
                linestyle="", label="imitation only (stage 2 without score losses)")
        ax.set_xticks([1, 2, 3, 4], ["1", "2", "3", "4"], fontsize=7)
        ax.set_xlabel("training stage", fontsize=7, color=MUTED)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.grid(True, axis="y", color="#e6e5e1", linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=6.5)
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index("with auxiliary losses"), l.index("without auxiliary losses"),
             l.index("imitation only (stage 2 without score losses)")]
    ec_proxy = plt.Line2D([], [], color=MUTED, linestyle="", marker="o", markersize=3.8, markerfacecolor="white",
                          markeredgecolor=MUTED, markeredgewidth=1.0)
    fig.legend([h[i] for i in order] + [ec_proxy], [l[i] for i in order] + ["+ consistency rule (stage 4)"],
               loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.5, 0.015, "training stage: 1 frozen backbone · 2 LoRA fine-tuning · 3 policy head · 4 RL fine-tuning",
             ha="center", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(args.out)
    print(f"stage 1: {S1}; imitation only: {IMIT}")
    for r in rows:
        print(f"{r[0]:4s} {r[1]:5s} stage {str(r[2]):4s}: {r[3]:.4f} ± {r[4]:.4f}")


if __name__ == "__main__":
    main()
