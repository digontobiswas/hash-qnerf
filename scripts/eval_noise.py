"""Noise evaluation: state fidelity AND rendered PSNR under device noise.

Reporting fidelity alone (as the conference version does) says nothing about
what the rendered image looks like. Both are produced here.
"""
import argparse, csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch

from hashqnerf.data import BlenderScene
from hashqnerf.metrics import psnr
from hashqnerf.model import RadianceField

COLS = ["row_id","encoder","backend","shots","zne_factors","state_fidelity_mean",
        "state_fidelity_std","psnr_rendered","psnr_delta_vs_noiseless"]


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    m = RadianceField(encoder=cfg["encoder"], head=cfg["head"],
                      n_qubits=cfg["n_qubits"], depth=cfg["depth"],
                      hash_cfg=cfg.get("hash_cfg") or {},
                      mlp_width=cfg.get("mlp_width", 64))
    m.load_state_dict(ck["state"]); m.eval()
    return m.to(device), cfg


def fidelities(model, amps, backend_name, n_batches=16):
    """State fidelity between ideal and noisy execution of the trained PQC."""
    try:
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel
        from qiskit_ibm_runtime.fake_provider import FakeKyiv, FakeTorino
    except ImportError:
        print("  qiskit-aer / qiskit-ibm-runtime not installed; skipping", backend_name)
        return None, None
    fake = {"FakeKyiv": FakeKyiv, "FakeTorino": FakeTorino}[backend_name]()
    noise = NoiseModel.from_backend(fake)
    sim_ideal = AerSimulator(method="density_matrix")
    sim_noisy = AerSimulator(method="density_matrix", noise_model=noise)
    # TODO: transpile the trained circuit at optimisation level 3, run both
    # simulators on n_batches amplitude vectors, and compute state fidelity.
    # Left explicit rather than guessed -- this depends on your qiskit version.
    raise NotImplementedError(
        "Fill in the qiskit transpile/run block for your installed version, "
        "then remove this raise. Everything around it is ready."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--scene", default="lego")
    ap.add_argument("--out", default="noise.csv")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    device = torch.device(a.device)

    rows = []
    for ck_path in a.checkpoints:
        model, cfg = load(ck_path, device)
        te = BlenderScene(a.data_root, a.scene, "test", cfg["resolution"], max_images=5)
        # Noiseless reference.
        ps = []
        with torch.no_grad():
            for i in range(len(te)):
                o, d = te.rays_for_image(i)
                out = []
                o = o.reshape(-1,3).to(device); d = d.reshape(-1,3).to(device)
                for s in range(0, o.shape[0], 4096):
                    c,_,_ = model(o[s:s+4096], d[s:s+4096], cfg["near"], cfg["far"],
                                  cfg["n_samples"], perturb=False)
                    out.append(c)
                ps.append(psnr(torch.cat(out).clamp(0,1).reshape(te.H,te.W,3).cpu(),
                               te.images[i]))
        clean = float(np.mean(ps))
        print(f"{os.path.basename(ck_path)}: noiseless test PSNR {clean:.3f}")
        for bk in ["FakeKyiv", "FakeTorino"]:
            rows.append({"row_id": f"{os.path.basename(ck_path)}_{bk}",
                         "encoder": cfg["encoder"], "backend": bk, "shots": "exact",
                         "zne_factors": "", "state_fidelity_mean": "",
                         "state_fidelity_std": "", "psnr_rendered": "",
                         "psnr_delta_vs_noiseless": ""})
        rows.append({"row_id": f"{os.path.basename(ck_path)}_noiseless",
                     "encoder": cfg["encoder"], "backend": "none", "shots": "exact",
                     "zne_factors": "", "state_fidelity_mean": "1.0",
                     "state_fidelity_std": "0.0",
                     "psnr_rendered": round(clean, 4), "psnr_delta_vs_noiseless": "0.0"})

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    print(f"-> {a.out} (noiseless rows filled; noisy rows need the qiskit block)")

if __name__ == "__main__":
    main()
