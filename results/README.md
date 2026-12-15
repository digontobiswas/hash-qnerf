# Results

Output of the 32-run grid reported in the paper. Reproduce with:

```bash
python scripts/run_grid.py --data_root data/nerf_synthetic --out results/runs.csv
python scripts/make_figures.py --runs results/runs.csv --curves results/curves --out results/figures
```

## Protocol

| | |
|---|---|
| Scenes | lego, chair (NeRF synthetic, Blender) |
| Seeds | 0, 1, 2 |
| Budget | 5000 steps, 256 rays/step, 32 samples/ray |
| Resolution | 200x200, white background |
| Test views | 10, fixed evenly spaced indices, identical for every model |
| Hardware | Kaggle, NVIDIA Tesla T4 |

Every model received an identical budget. Nothing was trained to convergence:
validation PSNR was still rising at the cut-off, so these are fixed-budget
comparisons and the absolute values should not be read as converged quality.

## Files

- `runs.csv` — one row per run: configuration, test PSNR/SSIM/LPIPS, wall-clock.
- `curves/<run_id>.csv` — validation PSNR against step and wall-clock, logged
  every 500 steps during training.
- `figures/` — the six figures in the paper.
- `renders/` — held-out test view 0 of lego: ground truth and three models.

## Run identifiers

| Prefix | Model |
|---|---|
| A1 | Hash-QNeRF — hash encoder, quantum head |
| A2 | QNeRF, sinusoidal encoder matched on trainable parameters |
| A3 | QNeRF, sinusoidal encoder matched on encoded dimensionality |
| A4 | Classical control — hash encoder, MLP head |
| B1-B5 | Encoder ablations: hash table size, levels, features |
| B6-B7 | Circuit ablations: qubit count, PQC depth |
| B8 | Circuit frozen at random initialisation |

## Not in this repository

Trained checkpoints (32 files, ~57 MB) are excluded to keep the repository
small. They are needed only to re-render views or compute new metrics without
retraining; the grid itself reproduces them in about 6.7 GPU-hours.
