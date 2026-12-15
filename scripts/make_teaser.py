"""Figure 1, the teaser: the paper's one sentence, rendered as data.

Panel a shows what the models produce on a held-out view; panel b shows which
factor actually moves the metric. Needs renders/ (scripts/render_views.py) and
a runs.csv with the A1 default and the B ablations.

    python scripts/make_teaser.py --runs results/runs.csv --renders renders/ --out figures/
"""
import argparse, glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from PIL import Image

PAGE, BASE, ANNO, TICK = 7.2, 9, 8, 7
FOCAL, GREY, META = "#1F6FB4", "#8C8C8C", "#6B6B6B"
PANELS = [("gt", "Ground truth"), ("A1", "Hash-QNeRF"),
          ("A3", "QNeRF (sinusoidal)"), ("A4", "Classical control")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--renders", default="renders")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--scene", default="lego")
    ap.add_argument("--view", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.size": BASE, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.titlelocation": "left",
                         "axes.titleweight": "regular",
                         "axes.spines.top": False, "axes.spines.right": False})
    df = pd.read_csv(a.runs); df = df[df.psnr_test.notna()]

    imgs = []
    for tag, lab in PANELS:
        hits = ([f"{a.renders}/{a.scene}_v{a.view}_gt.png"] if tag == "gt"
                else sorted(glob.glob(f"{a.renders}/{a.scene}_v{a.view}_{tag}_*.png")))
        hits = [h for h in hits if os.path.exists(h)]
        if hits:
            r = df[df.run_id.str.startswith(f"{tag}_{a.scene}")].psnr_test
            imgs.append((Image.open(hits[0]), lab,
                         None if tag == "gt" or not len(r) else float(r.mean())))

    base = df[df.run_id == f"A1_{a.scene}_s0"].psnr_test
    spec = [("B1", r"$T=2^{12}$", "enc"), ("B2", r"$T=2^{16}$", "enc"),
            ("B3", r"$L=8$", "enc"),      ("B5", r"$F=4$", "enc"),
            ("B6", r"$n=4$", "cir"),      ("B7", r"$\ell=2$", "cir"),
            ("B8", "frozen", "cir")]
    abl = []
    if len(base):
        b = float(base.iloc[0])
        for tag, lab, grp in spec:
            r = df[df.run_id == f"{tag}_{a.scene}_s0"].psnr_test
            if len(r):
                abl.append((lab, float(r.iloc[0]) - b, grp))

    ncol = max(len(imgs), 1)
    fig = plt.figure(figsize=(PAGE, 2.5))
    gs = fig.add_gridspec(1, ncol + 2, width_ratios=[1]*ncol + [0.16, 1.5],
                          wspace=0.07)

    for j, (im, lab, p) in enumerate(imgs):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color("#DDDDDD")
        ax.set_xlabel(lab + ("" if p is None else f"\n{p:.1f} dB"),
                      fontsize=ANNO, color=FOCAL if lab == "Hash-QNeRF" else META)
        if j == 0:
            ax.text(0.0, 1.04, "a", transform=ax.transAxes, fontweight="bold",
                    fontsize=BASE+1, va="bottom", ha="left")

    ax = fig.add_subplot(gs[0, ncol + 1])
    if abl:
        abl.sort(key=lambda r: (r[2] != "enc", r[1]))
        for i, (lab, d, grp) in enumerate(abl):
            c, mk = (FOCAL, "o") if grp == "enc" else (GREY, "s")
            ax.plot([0, d], [i, i], color=c, lw=1.0, alpha=0.6)
            ax.plot(d, i, marker=mk, ms=4.5, color=c)
        ax.axvline(0, color=META, lw=0.8)
        ax.set_yticks(range(len(abl)))
        ax.set_yticklabels([r[0] for r in abl], fontsize=TICK)
        ax.set_xlabel("Δ test PSNR from default (dB)", fontsize=ANNO)
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
        ax.tick_params(labelsize=TICK)
        ax.margins(x=0.18, y=0.08)
    else:
        ax.axis("off"); ax.text(0.5, 0.5, "ablations not run yet",
                                ha="center", va="center", color=META, fontsize=ANNO)
    ax.text(0.0, 1.04, "b", transform=ax.transAxes, fontweight="bold",
            fontsize=BASE+1, va="bottom", ha="left")
    ax.text(1.0, -0.26, "encoder (circles) vs circuit (squares)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=ANNO, color=META)

    fig.savefig(os.path.join(a.out, "fig_teaser.png"))
    plt.close(fig)
    print("  fig_teaser.png")


if __name__ == "__main__":
    main()
