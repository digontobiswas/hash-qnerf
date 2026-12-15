"""Run BEFORE the grid. Catches the failures that train quietly to wrong numbers."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from hashqnerf.data import BlenderScene, AABB
from hashqnerf.model import RadianceField

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--scene", default="lego")
    ap.add_argument("--resolution", type=int, default=200)
    a = ap.parse_args()
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
        ok = ok and cond

    print("== dataset ==")
    ds = BlenderScene(a.data_root, a.scene, "train", a.resolution)
    check("train split loaded", len(ds) == 100, f"{len(ds)} images (expect 100)")
    te = BlenderScene(a.data_root, a.scene, "test", a.resolution)
    check("test split loaded", len(te) == 200, f"{len(te)} images (expect 200)")
    mean = float(ds.images.mean())
    check("white background composited", mean > 0.5,
          f"mean pixel {mean:.3f} (white-bg Blender scenes sit well above 0.5)")
    check("images in [0,1]", float(ds.images.min()) >= 0 and float(ds.images.max()) <= 1)

    print("== geometry ==")
    o, d, c = ds.all_rays()
    cam_r = float(o[0].norm())
    check("camera distance plausible", 3.0 < cam_r < 5.0, f"radius {cam_r:.2f}")
    m = RadianceField(encoder="hash", head="quantum", aabb=AABB)
    idx = torch.randperm(o.shape[0])[:512]
    m(o[idx], d[idx], 2.0, 6.0, 32, track_active=True)
    oob = m.spatial.last_oob_fraction
    check("AABB sane", 0.05 < oob < 0.95,
          f"out-of-bounds sample fraction {oob:.2f} (near 0 or 1 means a wrong AABB)")

    print("== model ==")
    col, acc, w = m(o[idx], d[idx], 2.0, 6.0, 32)
    check("acc in [0,1]", float(acc.min()) >= -1e-5 and float(acc.max()) <= 1 + 1e-5)
    col.sum().backward()
    tr = [p for p in m.parameters() if p.requires_grad]
    got = sum(1 for p in tr if p.grad is not None and p.grad.abs().sum() > 0)
    check("all params receive gradient", got == len(tr), f"{got}/{len(tr)}")
    check("amplitude norm not collapsing", m.amp_mlp.last_min_norm > 1e-4,
          f"min norm {m.amp_mlp.last_min_norm:.2e}")

    print("== seeds ==")
    def final(seed):
        torch.manual_seed(seed)
        mm = RadianceField(encoder="hash", head="quantum")
        return float(sum(p.sum() for p in mm.parameters()))
    check("seeds change initialisation", abs(final(0) - final(1)) > 1e-9)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED -- fix before running the grid"))
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
