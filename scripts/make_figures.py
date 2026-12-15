"""Paper figures from runs.csv and curves/.

Plain matplotlib only -- no plugin helpers -- so this runs unchanged on Kaggle,
Colab or a laptop. Style is set by hand to publication rules: three font sizes
mapped to role, open frame, outward ticks, frameless legends, 400 dpi, Type 42
fonts, and no group distinguished by colour alone.

    python scripts/make_figures.py --runs results/runs.csv --out figures/
"""
import argparse, glob, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL, PAGE = 3.5, 7.2          # journal column and page width, inches
BASE, ANNO, TICK = 9, 8, 7    # one size per role; never a fourth

# Focal series saturated; comparators desaturated. Marker and hatch differ too,
# so the groups survive greyscale and colour-vision deficiency.
STYLE = {
    "hash-quantum":                    dict(color="#1F6FB4", marker="o", hatch=None, label="Hash-QNeRF"),
    "sinusoidal-quantum-matchedparams":dict(color="#7A7A7A", marker="s", hatch="//", label="matched params"),
    "sinusoidal-quantum-matcheddim":   dict(color="#A5A5A5", marker="v", hatch="\\\\", label="matched dim."),
    "hash-classical":                  dict(color="#C2C2C2", marker="^", hatch="..", label="classical head"),
    "hash-quantum-frozen":             dict(color="#5A5A5A", marker="D", hatch="xx", label="frozen circuit"),
}
META = "#6B6B6B"

SHORT = {"hash-quantum": "Hash-QNeRF",
         "sinusoidal-quantum-matchedparams": "sinusoidal\n(matched params)",
         "sinusoidal-quantum-matcheddim": "sinusoidal\n(matched dim.)",
         "hash-classical": "classical head"}

# Full names for the legend; the short ones label lines directly.
LONG = {"hash-quantum": "Hash-QNeRF",
        "sinusoidal-quantum-matchedparams": "QNeRF, matched params",
        "sinusoidal-quantum-matcheddim": "QNeRF, matched dim.",
        "hash-classical": "Classical control",
        "hash-quantum-frozen": "Frozen circuit"}


def style():
    plt.rcParams.update({
        "font.size": BASE, "axes.labelsize": BASE, "axes.titlesize": BASE,
        "legend.fontsize": ANNO, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.autolayout": False,
    })


def goodness(ax, text="higher = better"):
    # Top-right: the title is left-aligned, so this corner is always free.
    ax.text(1.0, 1.0, "↑ " + text, transform=ax.transAxes, ha="right",
            va="bottom", fontsize=ANNO, color=META)


def spread_labels(ys, min_gap):
    """Push overlapping end-of-line labels apart, keeping their order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for k in range(1, len(order)):
        a, b = order[k-1], order[k]
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out


# --------------------------------------------------------------------------
def fig_main(df, out):
    """Test PSNR per model, one panel per scene, points per seed.

    Tier A ONLY. The B ablations carry model="hash-quantum" and scene="lego"
    too, so filtering by model alone silently averages them into the headline
    bar -- which is what the first version of this figure did.
    """
    tierA = df[df.run_id.str.match(r"A[1-4]_")]
    models = [m for m in STYLE if m in set(tierA.model)]
    scenes = sorted(tierA.scene.unique(), key=lambda s: (s != "lego", s))

    fig, axes = plt.subplots(1, len(scenes), figsize=(COL * len(scenes) + 0.9, 2.7))
    axes = np.atleast_1d(axes)

    for ax, sc in zip(axes, scenes):
        for i, m in enumerate(models):
            st = STYLE[m]
            v = tierA[(tierA.model == m) & (tierA.scene == sc)].psnr_test.values
            if not len(v):
                continue
            ax.scatter(i + np.random.uniform(-0.08, 0.08, len(v)), v, s=14,
                       color=st["color"], marker=st["marker"], alpha=0.55,
                       linewidths=0, zorder=2)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0,
                        fmt=st["marker"], ms=6, color=st["color"], capsize=3,
                        lw=1.2, zorder=3)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([SHORT.get(m, STYLE[m]["label"]) for m in models],
                           rotation=20, ha="right")
        ax.set_title(sc)
        ax.margins(x=0.14, y=0.22)
        if ax is axes[0]:
            ax.set_ylabel("Test PSNR (dB)")
            goodness(ax)

    n = int(tierA.groupby(["model", "scene"]).size().max())
    fig.tight_layout()
    # Below the rotated tick labels, in figure coordinates -- axes coordinates
    # put it straight on top of them.
    fig.text(0.99, -0.02, f"mean \u00b1 s.d. over {n} seeds; points are individual seeds",
             ha="right", va="top", fontsize=ANNO, color=META)
    fig.savefig(os.path.join(out, "fig_main.png"), bbox_inches="tight")
    plt.close(fig)


def fig_convergence(curve_dir, out, scene="lego"):
    """Validation PSNR against wall-clock, mean over seeds with a spread band."""
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    drawn, ends = 0, []
    for tag, m in (("A1", "hash-quantum"),
                   ("A2", "sinusoidal-quantum-matchedparams"),
                   ("A3", "sinusoidal-quantum-matcheddim"),
                   ("A4", "hash-classical"),
                   ("B8", "hash-quantum-frozen")):
        fs = sorted(glob.glob(os.path.join(curve_dir, f"{tag}_{scene}_s*.csv")))
        if not fs:
            continue
        ds = [pd.read_csv(f) for f in fs]
        n = min(len(d) for d in ds)
        t = ds[0].wallclock_s.values[:n] / 3600.0
        y = np.stack([d.val_psnr.values[:n] for d in ds])
        st = STYLE[m]
        ax.plot(t, y.mean(0), color=st["color"], lw=1.6, marker=st["marker"],
                markevery=max(n//6, 1), ms=3.5, zorder=3)
        if len(ds) > 1:
            ax.fill_between(t, y.min(0), y.max(0), color=st["color"],
                            alpha=0.15, lw=0, zorder=2)
        ends.append((t[-1], float(y.mean(0)[-1]), st))
        drawn += 1
    if not drawn:
        plt.close(fig); return False
    # Stagger the end labels so none overlaps another.
    span = max(abs(ax.get_ylim()[1] - ax.get_ylim()[0]), 1e-6)
    ys = spread_labels([e[1] for e in ends], span * 0.075)
    for (x, _, st), yy in zip(ends, ys):
        ax.annotate(st["label"], xy=(x, _), xytext=(x + span*0.02, yy),
                    color=st["color"], fontsize=ANNO, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color=st["color"],
                                    lw=0.5, shrinkA=0, shrinkB=2))
    ax.set_xlabel("Wall-clock training time (h)")
    ax.set_ylabel("Validation PSNR (dB)")
    ax.set_title(f"Convergence on {scene}")
    goodness(ax)
    ax.margins(0.04)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.42)  # room for the staggered labels
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.10)  # headroom under the title
    fig.savefig(os.path.join(out, "fig_convergence.png"))
    plt.close(fig)
    return True


def fig_ablations(df, out):
    """Change in PSNR from the default, encoder factors against circuit factors.

    One run per ablation, so each is a lollipop (a single observation is not a
    distribution and must not be drawn as a bar with an implied spread).
    """
    base = df[(df.run_id == "A1_lego_s0")].psnr_test
    if not len(base):
        return False
    base = float(base.iloc[0])
    spec = [("B1", "$T=2^{12}$", "encoder"),
            ("B2", "$T=2^{16}$", "encoder"),
            ("B3", "$L=8$", "encoder"),
            ("B4", "$L=12$", "encoder"),
            ("B5", "$F=4$", "encoder"),
            ("B6", "$n=4$ qubits", "circuit"),
            ("B7", "depth $\\ell=2$", "circuit"),
            ("B8", "circuit frozen",           "circuit")]
    rows = []
    for tag, lab, grp in spec:
        r = df[df.run_id == f"{tag}_lego_s0"].psnr_test
        if len(r):
            rows.append((lab, float(r.iloc[0]) - base, grp))
    if not rows:
        return False
    rows.sort(key=lambda r: (r[2] != "encoder", r[1]))

    fig, ax = plt.subplots(figsize=(COL, 0.34*len(rows) + 1.5))
    for i, (lab, d, grp) in enumerate(rows):
        c = STYLE["hash-quantum"]["color"] if grp == "encoder" else "#8C8C8C"
        mk = "o" if grp == "encoder" else "s"
        ax.plot([0, d], [i, i], color=c, lw=1.0, alpha=0.6, zorder=2)
        ax.plot(d, i, marker=mk, ms=5, color=c, zorder=3)
        ax.text(d + (0.06 if d >= 0 else -0.06), i, f"{d:+.2f}",
                va="center", ha="left" if d >= 0 else "right",
                fontsize=ANNO, color=c)
    ax.axvline(0, color=META, lw=0.8, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Change in test PSNR from the default (dB)")
    ax.set_title("Encoder (circles) vs circuit (squares)")
    ax.text(1.0, -0.16, "one run each, lego, seed 0",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=ANNO, color=META)
    ax.margins(x=0.22, y=0.06)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(os.path.join(out, "fig_ablations.png"))
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--curves", default="curves")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--scene", default="lego")
    a = ap.parse_args()

    style()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.runs)
    df = df[df.psnr_test.notna()]
    if not len(df):
        print("no finished runs in", a.runs); return
    print(f"{len(df)} finished runs")

    fig_main(df, a.out); print("  fig_main.png")
    if fig_convergence(a.curves, a.out, a.scene): print("  fig_convergence.png")
    else: print("  fig_convergence.png skipped (no curves/ yet)")
    if fig_ablations(df, a.out): print("  fig_ablations.png")
    else: print("  fig_ablations.png skipped (needs A1_lego_s0 and B runs)")


if __name__ == "__main__":
    main()
