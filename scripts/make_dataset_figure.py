"""Dataset figure: what the models are trained on. Needs the dataset only.

    python scripts/make_dataset_figure.py --data_root data/nerf_synthetic --out figures/
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from hashqnerf.data import BlenderScene

PAGE, BASE, ANNO, TICK = 7.2, 9, 8, 7
META = "#6B6B6B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--scenes", nargs="+", default=["lego", "chair", "drums"])
    ap.add_argument("--resolution", type=int, default=200)
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.size": BASE, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.titlelocation": "left",
                         "axes.titleweight": "regular"})

    n = len(a.scenes)
    fig = plt.figure(figsize=(PAGE, 1.1 + 1.45*n/3*2))
    gs = fig.add_gridspec(n, 5, width_ratios=[1,1,1,0.18,1.5],
                          hspace=0.12, wspace=0.06)

    counts = {}
    for i, sc in enumerate(a.scenes):
        tr = BlenderScene(a.data_root, sc, "train", a.resolution)
        counts[sc] = {}
        for sp in ("train", "val", "test"):
            try:
                counts[sc][sp] = len(BlenderScene(a.data_root, sc, sp, 32))
            except Exception:
                counts[sc][sp] = None
        idx = np.linspace(0, len(tr)-1, 3).round().astype(int)
        for j, k in enumerate(idx):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(tr.images[k].numpy()); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_color("#DDDDDD")
            if j == 0:
                ax.set_ylabel(sc, fontsize=BASE)
            if i == 0 and j == 1:
                ax.set_title("Three of 100 training views per scene",
                             fontsize=BASE, loc="center")

        # camera centres, side elevation
        axc = fig.add_subplot(gs[i, 4])
        P = tr.poses[:, :3, 3].numpy()
        r = np.linalg.norm(P, axis=1)
        axc.scatter(np.hypot(P[:,0], P[:,1]), P[:,2], s=5, color="#1F6FB4",
                    alpha=0.65, linewidths=0)
        axc.scatter([0],[0], marker="x", s=22, color="#B03A2E")
        axc.set_aspect("equal", adjustable="box")
        axc.spines["top"].set_visible(False); axc.spines["right"].set_visible(False)
        axc.tick_params(labelsize=TICK, direction="out")
        axc.set_xlabel("horizontal distance" if i == n-1 else "", fontsize=ANNO)
        axc.set_ylabel("height", fontsize=ANNO)
        if i == 0:
            axc.set_title("Camera centres (object at ×)", fontsize=BASE)
        axc.text(0.98, 0.04, f"r = {r.mean():.2f}", transform=axc.transAxes,
                 ha="right", va="bottom", fontsize=TICK, color=META)

    split = "  ".join(f"{s}: {c['train']}/{c['val']}/{c['test']}"
                      for s, c in counts.items())
    fig.text(0.0, -0.02, f"train/val/test views per scene — {split}. "
                         f"White background, {a.resolution}×{a.resolution}.",
             fontsize=ANNO, color=META, ha="left", va="top")
    fig.savefig(os.path.join(a.out, "fig_dataset.png"))
    plt.close(fig)
    print("  fig_dataset.png")


if __name__ == "__main__":
    main()
