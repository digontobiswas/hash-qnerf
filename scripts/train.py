"""Train one configuration and append a row to runs.csv."""
import argparse, csv, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

from hashqnerf.data import BlenderScene
from hashqnerf.matching import build_matched_sinusoidal, matched_dim_n_freq
from hashqnerf.metrics import lpips, psnr, ssim
from hashqnerf.model import RadianceField

RUNS_COLS = ["run_id","model","scene","seed","encoder","n_qubits","pqc_depth","L","F","T",
             "mlp_width","total_params","active_params_per_step","lr","steps_trained",
             "psnr_test","ssim_test","lpips_test","psnr_val_best","train_mse_final",
             "wallclock_hours","peak_mem_gb"]


def build(cfg, device):
    """Returns (model, mlp_width). Handles both matching regimes."""
    hash_cfg = cfg.get("hash_cfg") or {}
    if cfg["encoder"] == "hash":
        m = RadianceField(encoder="hash", head=cfg["head"], n_qubits=cfg["n_qubits"],
                          depth=cfg["depth"], hash_cfg=hash_cfg,
                          freeze_circuit=cfg.get("freeze_circuit", False),
                          mlp_width=cfg.get("mlp_width", 64))
        return m.to(device), cfg.get("mlp_width", 64)

    # Sinusoidal baselines are sized against the hash reference.
    ref = RadianceField(encoder="hash", head="quantum", n_qubits=cfg["n_qubits"],
                        depth=cfg["depth"], hash_cfg=hash_cfg)
    nf = matched_dim_n_freq(ref.spatial.out_dim)
    if cfg.get("match") == "params":
        m, width, got, target = build_matched_sinusoidal(ref, cfg["n_qubits"],
                                                         cfg["depth"], sin_n_freq=nf)
        print(f"  matched-params: width={width} total={got} target={target}")
        return m.to(device), width
    m = RadianceField(encoder="sinusoidal", head=cfg["head"], n_qubits=cfg["n_qubits"],
                      depth=cfg["depth"], sin_n_freq=nf, mlp_width=cfg.get("mlp_width", 64))
    print(f"  matched-dim: n_freq={nf} width={cfg.get('mlp_width',64)}")
    return m.to(device), cfg.get("mlp_width", 64)


@torch.no_grad()
def render_image(model, o, d, cfg, chunk=4096):
    out = []
    for i in range(0, o.shape[0], chunk):
        c, _, _ = model(o[i:i+chunk], d[i:i+chunk], cfg["near"], cfg["far"],
                        cfg["n_samples"], perturb=False)
        out.append(c)
    return torch.cat(out).clamp(0, 1)


@torch.no_grad()
def evaluate(model, split, cfg, device, with_lpips=False):
    ps, ss, lp = [], [], []
    for i in range(len(split)):
        o, d = split.rays_for_image(i)
        H, W = split.H, split.W
        pred = render_image(model, o.reshape(-1,3).to(device),
                            d.reshape(-1,3).to(device), cfg).reshape(H, W, 3)
        tgt = split.images[i].to(device)
        ps.append(psnr(pred, tgt)); ss.append(ssim(pred.cpu(), tgt.cpu()))
        if with_lpips:
            v = lpips(pred.cpu(), tgt.cpu())
            if v is not None: lp.append(v)
    mean = lambda x: sum(x)/len(x) if x else None
    return mean(ps), mean(ss), mean(lp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON dict for one run")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="runs.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--iterations", type=int, default=None)
    a = ap.parse_args()

    cfg = json.loads(a.config)
    from configs.grid import COMMON
    cfg = {**COMMON, **cfg}
    if a.iterations: cfg["iterations"] = a.iterations
    device = torch.device(a.device)
    torch.manual_seed(cfg["seed"])

    print(f"[{cfg['run_id']}] {cfg['encoder']}+{cfg['head']} "
          f"n={cfg['n_qubits']} depth={cfg['depth']} scene={cfg['scene']} seed={cfg['seed']}")

    tr = BlenderScene(a.data_root, cfg["scene"], "train", cfg["resolution"])
    va = BlenderScene(a.data_root, cfg["scene"], "val", cfg["resolution"], max_images=10)
    te = BlenderScene(a.data_root, cfg["scene"], "test", cfg["resolution"],
                      max_images=cfg["n_test_views"])

    model, width = build(cfg, device)
    pc = model.param_counts()
    print(f"  params: total={pc['total']:,} enc={pc['encoder']:,} "
          f"mlp={pc['amp_mlp']:,} head={pc['head']:,}")

    # Separate Adam group for hash tables (eps=1e-15, per Instant-NGP).
    hash_ids = {id(p) for p in model.spatial.parameters()} if cfg["encoder"]=="hash" else set()
    groups = [
        {"params": [p for p in model.parameters() if id(p) in hash_ids], "eps": 1e-15},
        {"params": [p for p in model.parameters() if id(p) not in hash_ids], "eps": 1e-8},
    ]
    groups = [g for g in groups if g["params"]]
    lr = cfg.get("lr", 1e-2 if cfg["encoder"] == "hash" else 3e-3)
    opt = torch.optim.Adam(groups, lr=lr)

    o_all, d_all, c_all = tr.all_rays()
    o_all, d_all, c_all = o_all.to(device), d_all.to(device), c_all.to(device)
    n_rays, B = o_all.shape[0], cfg["batch_rays"]

    best_val, best_state, since, active, last_mse = -1.0, None, 0, 0, 0.0
    # Per-run convergence log. Without this the convergence figure cannot be
    # made without re-running the whole grid, so it is written as we go.
    os.makedirs("curves", exist_ok=True)
    curve_path = f"curves/{cfg['run_id']}.csv"
    curve = open(curve_path, "w", newline="")
    curve_w = csv.writer(curve)
    curve_w.writerow(["step", "wallclock_s", "train_mse", "val_psnr"])
    t0 = time.time()
    for step in range(1, cfg["iterations"] + 1):
        idx = torch.randint(0, n_rays, (B,), device=device)
        col, _, _ = model(o_all[idx], d_all[idx], cfg["near"], cfg["far"],
                          cfg["n_samples"], track_active=(step == 1))
        loss = torch.nn.functional.mse_loss(col, c_all[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        last_mse = float(loss.detach())
        if step == 1 and cfg["encoder"] == "hash":
            active = model.spatial.last_active_entries

        if step % 500 == 0 or step == cfg["iterations"]:
            vp, _, _ = evaluate(model, va, cfg, device)
            print(f"  step {step:>6}  mse {last_mse:.5f}  val PSNR {vp:.2f}  "
                  f"({(time.time()-t0)/60:.1f} min)")
            curve_w.writerow([step, round(time.time()-t0, 2),
                              round(last_mse, 8), round(vp, 4)])
            curve.flush()
            if vp > best_val:
                best_val, since = vp, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                since += 500
                if since >= cfg["patience"]:
                    print(f"  early stop at {step} (patience {cfg['patience']})")
                    break
    curve.close()
    steps_done = step
    hours = (time.time() - t0) / 3600

    if best_state: model.load_state_dict(best_state)
    tp, ts_, tl = evaluate(model, te, cfg, device, with_lpips=True)
    print(f"  TEST  PSNR {tp:.3f}  SSIM {ts_:.4f}  LPIPS {tl if tl else 'n/a'}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict()},
               f"checkpoints/{cfg['run_id']}.pt")

    hc = cfg.get("hash_cfg") or {}
    row = {c: "" for c in RUNS_COLS}
    # The matching regime MUST appear in the model name: A2 (matched params) and
    # A3 (matched dim) are different models and would otherwise be merged.
    suffix = ""
    if cfg.get("match") == "params":
        suffix = "-matchedparams"
    elif cfg.get("match") == "dim":
        suffix = "-matcheddim"
    if cfg.get("freeze_circuit"):
        suffix += "-frozen"
    row.update(run_id=cfg["run_id"],
               model=f"{cfg['encoder']}-{cfg['head']}" + suffix,
               scene=cfg["scene"], seed=cfg["seed"], encoder=cfg["encoder"],
               n_qubits=cfg["n_qubits"] if cfg["head"]=="quantum" else "",
               pqc_depth=cfg["depth"] if cfg["head"]=="quantum" else "",
               L=hc.get("L",""), F=hc.get("F",""),
               T=2**hc["log2_T"] if "log2_T" in hc else "",
               mlp_width=width, total_params=pc["total"],
               active_params_per_step=active * (hc.get("F",0) or 0),
               lr=lr, steps_trained=steps_done,
               psnr_test=round(tp,4), ssim_test=round(ts_,5),
               lpips_test=round(tl,5) if tl else "",
               psnr_val_best=round(best_val,4), train_mse_final=round(last_mse,8),
               wallclock_hours=round(hours,4), peak_mem_gb="")

    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUNS_COLS)
        if new: w.writeheader()
        w.writerow(row)
    print(f"  -> appended to {a.out}")

if __name__ == "__main__":
    main()
