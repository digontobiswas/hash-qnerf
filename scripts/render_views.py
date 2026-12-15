"""Render held-out test views from trained checkpoints, for the qualitative
and teaser figures.

    python scripts/render_views.py --data_root data/nerf_synthetic \
        --checkpoints checkpoints/A1_lego_s0.pt checkpoints/A3_lego_s0.pt \
        --view 0 --out renders/
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from PIL import Image
from hashqnerf.data import BlenderScene
from hashqnerf.model import RadianceField
from hashqnerf.metrics import psnr


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    m = RadianceField(encoder=cfg["encoder"], head=cfg["head"],
                      n_qubits=cfg["n_qubits"], depth=cfg["depth"],
                      hash_cfg=cfg.get("hash_cfg") or {},
                      mlp_width=cfg.get("mlp_width", 64))
    m.load_state_dict(ck["state"]); m.eval()
    return m.to(device), cfg


@torch.no_grad()
def render(model, scene, i, cfg, device, chunk=4096):
    o, d = scene.rays_for_image(i)
    o = o.reshape(-1,3).to(device); d = d.reshape(-1,3).to(device)
    out = []
    for s in range(0, o.shape[0], chunk):
        c,_,_ = model(o[s:s+chunk], d[s:s+chunk], cfg["near"], cfg["far"],
                      cfg["n_samples"], perturb=False)
        out.append(c)
    return torch.cat(out).clamp(0,1).reshape(scene.H, scene.W, 3).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--scene", default="lego")
    ap.add_argument("--view", type=int, default=0)
    ap.add_argument("--out", default="renders")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device(a.device)

    first = torch.load(a.checkpoints[0], map_location="cpu", weights_only=False)["cfg"]
    sc = BlenderScene(a.data_root, a.scene, "test", first["resolution"],
                      max_images=first["n_test_views"])
    gt = sc.images[a.view]
    Image.fromarray((gt.numpy()*255).astype(np.uint8)).save(
        f"{a.out}/{a.scene}_v{a.view}_gt.png")
    print(f"  ground truth -> {a.scene}_v{a.view}_gt.png")

    for ck in a.checkpoints:
        m, cfg = load(ck, device)
        img = render(m, sc, a.view, cfg, device)
        tag = os.path.splitext(os.path.basename(ck))[0]
        Image.fromarray((img.numpy()*255).astype(np.uint8)).save(
            f"{a.out}/{a.scene}_v{a.view}_{tag}.png")
        print(f"  {tag}: PSNR {psnr(img, gt):.2f} dB")


if __name__ == "__main__":
    main()
