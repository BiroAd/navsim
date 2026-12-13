"""
Thesis figure: architecture of the vision_llm_lora agent (block diagram, no data needed).

Boxes are functional blocks, plain italic labels are data (tensors passed between blocks), bold labels are the model's
inputs and output. Blue: modules taken over from Qwen3.5-4B (frozen, adapted with LoRA where marked); green: modules
added in this work; purple dashed: the auxiliary decoder, used only in training. The LLM is drawn large because it holds
most of the parameters and compute. Both candidate heads take the scene representation h (Query Fusion) and the
candidate embeddings e_k (Trajectory Embedding MLP). A rule-based selection combines the policy probabilities pi(k|s)
and the predicted scores S_k into the chosen candidate k* (the rule itself is described in the text).

  python scripts/visualization/plot_architecture.py --out-dir $NAVSIM_EXP_ROOT/thesis_figures/architecture
Writes <out-dir>/model_architecture.{pdf,png} (thesis: figures/model_architecture.pdf).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

W, H = 6.3, 5.95  # inches; data coordinates are inches too
STYLES = {  # fill, edge (draw.io palette of the earlier version of the figure)
    "module": ("#d5e8d4", "#82b366"),  # added in this work
    "llm": ("#dae8fc", "#6c8ebf"),  # taken over from Qwen3.5-4B
    "io": ("#f8cecc", "#b85450"),
    "aux": ("#e1d5e7", "#9673a6"),
}
INK = "#222222"
DATA = "#000000"
AUX_INK = "#7a5a8c"
FS = 9  # box text
FS_DATA = 9.5  # data labels


def box(ax, x, y, w, h, text, style="module", fs=FS, dashed=False, weight="normal"):
    """Rounded box centred at (x, y); returns (left, bottom, right, top)."""
    fill, edge = STYLES[style]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=fill, edgecolor=edge, lw=0.9, ls=(0, (4, 2)) if dashed else "-", zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight, zorder=3, linespacing=1.15)
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def data(ax, x, y, text, color=DATA, ha="center", fs=FS_DATA):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color, style="italic", zorder=3, linespacing=1.15)


def label(ax, x, y, text, fs=FS_DATA):
    """Model input or output: bold label without a box."""
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=DATA, weight="bold", zorder=3, linespacing=1.15)


def arrow(ax, p0, p1, color="#444444", head=True):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=4,head_width=2.2" if head else "-",
                                 mutation_scale=1, lw=0.8, color=color, shrinkA=0, shrinkB=0, zorder=1))


def line(ax, xs, ys, color="#444444"):
    ax.plot(xs, ys, color=color, lw=0.8, solid_capstyle="butt", solid_joinstyle="miter", zorder=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    bh = 0.30  # box height
    gap = 0.04  # arrow clearance from a data label

    # ── inputs and encoders (columns c1..c4) ──
    c1, c2, c3, c4 = 0.95, 2.45, 3.95, 5.35
    y_in, y_enc, y_tok, y_bus = 0.2, 0.7, 1.2, 1.54
    label(ax, c1, y_in, "Camera images")
    label(ax, c2, y_in, "Text prompt with\nnavigation command")
    label(ax, c3, y_in, "Ego state")
    y_in_top = y_in + 0.19  # above the two-line label
    box(ax, c1, y_enc, 1.55, bh, "Vision Encoder (+ LoRA)", "llm")
    box(ax, c1, y_tok, 1.55, bh, "Vision Merger (+ LoRA)", "llm")
    box(ax, c2, y_tok, 1.3, bh, "Tokenizer", "llm")
    box(ax, c3, y_tok, 1.3, bh, "Ego-State Encoder")
    data(ax, c4, y_tok, "planner queries\n(learned)")
    arrow(ax, (c1, y_in_top), (c1, y_enc - bh / 2))
    arrow(ax, (c1, y_enc + bh / 2), (c1, y_tok - bh / 2))
    arrow(ax, (c2, y_in_top), (c2, y_tok - bh / 2))
    arrow(ax, (c3, y_in_top), (c3, y_tok - bh / 2))

    # ── prompt assembly: the four streams join into one embedding sequence ──
    for c, top in [(c1, y_tok + bh / 2), (c2, y_tok + bh / 2), (c3, y_tok + bh / 2), (c4, y_tok + 0.19)]:
        line(ax, [c, c], [top, y_bus])
    line(ax, [c1 - 0.004, c4 + 0.004], [y_bus, y_bus])

    # ── LLM ──
    llm_bottom, llm_top = 1.84, 2.64
    x_bus = (c2 + c3) / 2
    arrow(ax, (x_bus, y_bus), (x_bus, llm_bottom))
    data(ax, x_bus + 0.07, (y_bus + llm_bottom) / 2, "input embeddings", ha="left")
    box(ax, (0.2 + 6.1) / 2, (llm_bottom + llm_top) / 2, 5.9, llm_top - llm_bottom, "", "llm")
    ax.text(W / 2, (llm_bottom + llm_top) / 2 + 0.1, "LLM Backbone (+ LoRA)", ha="center", va="center", fontsize=12,
            weight="bold", color=INK, zorder=3)
    ax.text(W / 2, (llm_bottom + llm_top) / 2 - 0.16, "Qwen3.5-4B, 32 layers", ha="center", va="center", fontsize=8.5,
            color=INK, zorder=3)

    # ── planner branch (columns a, b) ──
    a, b, c = 1.25, 3.05, 5.05
    y_mlp, y_heads, y_sel, y_out = 3.3, 4.22, 5.15, 5.72
    arrow(ax, (a, llm_top), (a, y_mlp - bh / 2))
    data(ax, a + 0.07, (llm_top + y_mlp - bh / 2) / 2, "planner query\nstates", ha="left")
    box(ax, a, y_mlp, 1.4, bh, "Query Fusion")
    y_cb = 2.8
    data(ax, b, y_cb, "trajectory vocabulary\n(GTRS)")
    arrow(ax, (b, y_cb + 0.15 + gap), (b, y_mlp - bh / 2))
    box(ax, b, y_mlp, 1.7, bh, "Trajectory Embedding MLP")

    g_left, g_right, g_bottom, g_top = a - 0.85, b + 0.95, y_heads - 0.25, y_heads + 0.36
    ax.add_patch(FancyBboxPatch((g_left, g_bottom), g_right - g_left, g_top - g_bottom,
                                boxstyle="round,pad=0,rounding_size=0.06", facecolor="white", edgecolor="#9a9a9a",
                                lw=0.8, zorder=1.5))
    ax.text((g_left + g_right) / 2, g_top - 0.1, "Candidate Heads", ha="center", va="center", fontsize=8.5,
            color=INK, zorder=3)
    box(ax, a, y_heads - 0.04, 1.2, bh, "Policy Head")
    box(ax, b, y_heads - 0.04, 1.2, bh, "Score Heads")
    # h and e_k join into one arrow into the centre of the Candidate Heads box: both heads use both
    mid = (a + b) / 2
    y_join = y_mlp + bh / 2 + 0.24
    line(ax, [a, a], [y_mlp + bh / 2, y_join])
    line(ax, [b, b], [y_mlp + bh / 2, y_join])
    line(ax, [a - 0.004, b + 0.004], [y_join, y_join])
    arrow(ax, (mid, y_join), (mid, g_bottom))
    ax.text(a + 0.07, (y_mlp + bh / 2 + y_join) / 2, r"$\mathbf{h}$", ha="left", va="center", fontsize=10, color=DATA)
    ax.text(b + 0.07, (y_mlp + bh / 2 + y_join) / 2, r"$\mathbf{e}_k$", ha="left", va="center", fontsize=10,
            color=DATA)
    # the selection is a fixed rule on the heads' outputs (no learned parameters)
    arrow(ax, (mid, g_top), (mid, y_sel - bh / 2))
    data(ax, mid - 0.07, (g_top + y_sel - bh / 2) / 2, r"$\pi(k \mid s)$ and $\hat{S}_k$" + "\nfor 16,384 candidates",
         ha="right")
    box(ax, mid, y_sel, 2.05, bh, "Rule-Based Trajectory Selection")
    arrow(ax, (mid, y_sel + bh / 2), (mid, y_out - 0.19))
    data(ax, mid - 0.07, (y_sel + bh / 2 + y_out - 0.19) / 2, r"selected candidate $k^*$", ha="right")
    label(ax, mid, y_out, "Planned trajectory\n(8 poses from the vocabulary)")

    # ── auxiliary branch (training only) ──
    arrow(ax, (c, llm_top), (c, y_mlp - bh / 2), color=AUX_INK)
    data(ax, c + 0.07, (llm_top + y_mlp - bh / 2) / 2, "image token\nstates", ha="left")
    box(ax, c, y_mlp, 1.55, 0.42, "Auxiliary Decoder\n(training only)", "aux", dashed=True)
    y_aux = 4.12
    arrow(ax, (c, y_mlp + 0.21), (c, y_aux - 0.28), color=AUX_INK)
    data(ax, c, y_aux, "BEV semantics\ndrivable area\nlane heading")

    # ── legend (top right) ──
    lx, ly = 3.55, 5.68
    for k, (style, dashed, text) in enumerate([
        ("llm", False, "taken over from Qwen3.5-4B, frozen"),
        ("module", False, "added in this work"),
        ("aux", True, "added, used only in training"),
    ]):
        y = ly - k * 0.28
        fill, edge = STYLES[style]
        ax.add_patch(Rectangle((lx, y - 0.07), 0.3, 0.14, facecolor=fill, edgecolor=edge, lw=0.9,
                               ls=(0, (3, 1.5)) if dashed else "-", zorder=2))
        ax.text(lx + 0.4, y, text, ha="left", va="center", fontsize=8, color=INK, linespacing=1.1, zorder=3)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"model_architecture.{ext}", bbox_inches="tight", pad_inches=0.03)
        print(args.out_dir / f"model_architecture.{ext}")


if __name__ == "__main__":
    main()
