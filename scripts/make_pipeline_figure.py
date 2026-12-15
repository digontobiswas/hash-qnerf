"""Figure 2: how Hash-QNeRF computes radiance. Needs no data or checkpoints.

Drawn from the code in hashqnerf/, so the block names match the modules and the
symbols match the manuscript. The encoder block is the only one that differs
between Hash-QNeRF and the QNeRF baseline, and is drawn as the focal element.
"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PAGE, BASE, ANNO, TICK = 7.2, 9, 8, 7
FOCAL, CLASSICAL, QUANTUM, META = "#1F6FB4", "#C9C9C9", "#8C8C8C", "#6B6B6B"


def box(ax, x, y, w, h, title, sub, face, edge, text="black", subcol=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                facecolor=face, edgecolor=edge, linewidth=1.0, zorder=2))
    ax.text(x + w/2, y + h*0.62, title, ha="center", va="center",
            fontsize=ANNO, color=text, zorder=3)
    if sub:
        ax.text(x + w/2, y + h*0.26, sub, ha="center", va="center",
                fontsize=TICK, color=subcol or META, zorder=3)


def arrow(ax, x0, y0, x1, y1, label=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=9, color=META, lw=0.9, zorder=1))
    if label:
        ax.text((x0+x1)/2, max(y0, y1) + 0.055, label, ha="center", va="bottom",
                fontsize=TICK, color=META, zorder=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    plt.rcParams.update({"font.size": BASE, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, ax = plt.subplots(figsize=(PAGE, 2.0))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y, h = 0.42, 0.30
    w1, w2, w3, w4, w5 = 0.148, 0.178, 0.162, 0.178, 0.158
    g = 0.040
    x1 = 0.004
    x2 = x1 + w1 + g; x3 = x2 + w2 + g; x4 = x3 + w3 + g; x5 = x4 + w4 + g

    box(ax, x1, y, w1, h, "Ray samples", r"$\mathbf{x},\,\mathbf{d}$",
        "white", META)
    box(ax, x2, y, w2, h, "Spatial encoder", r"hash grid, $L\!\cdot\!F$",
        FOCAL, FOCAL, text="white", subcol="#DCE9F5")
    box(ax, x3, y, w3, h, "Amplitude MLP", r"$L_2$-norm, $2^{n}$",
        CLASSICAL, META)
    box(ax, x4, y, w4, h, "Quantum circuit", r"$R_Y$+CNOT, $\ell$",
        QUANTUM, QUANTUM, text="white", subcol="#F0F0F0")
    box(ax, x5, y, w5, h, "Rendering", r"$\hat{C}(\mathbf{r})$",
        "white", META)

    for xa, wa, xb, lab in ((x1, w1, x2, None), (x2, w2, x3, None),
                            (x3, w3, x4, r"$\mathbf{a}$"),
                            (x4, w4, x5, r"$(\mathbf{c},\sigma)$")):
        arrow(ax, xa+wa, y+h/2, xb, y+h/2, lab)

    # direction branch
    ax.text(x2 + w2/2, y - 0.10, r"$\gamma(\mathbf{d})$ unchanged",
            ha="center", va="top", fontsize=TICK, color=META)
    arrow(ax, x2 + w2/2, y - 0.125, x3 + w3/2, y)

    ax.plot([x2 - 0.012, x2 + w2 + 0.012], [y + h + 0.055]*2, color=FOCAL, lw=1.2)
    ax.text(x2 + w2/2, y + h + 0.075, "the only component that changes",
            ha="center", va="bottom", fontsize=ANNO, color=FOCAL)

    ax.plot([x4 - 0.012, x4 + w4 + 0.012], [y - 0.20]*2, color=QUANTUM, lw=1.2)
    ax.text(x4 + w4/2, y - 0.225, "the only quantum component",
            ha="center", va="top", fontsize=ANNO, color=QUANTUM)

    ax.text(0.0, 1.0, "Hash-QNeRF: classical encoding, quantum radiance, classical rendering",
            ha="left", va="top", fontsize=BASE)
    fig.savefig(os.path.join(a.out, "fig_pipeline.png"))
    plt.close(fig)
    print("  fig_pipeline.png")


if __name__ == "__main__":
    main()
