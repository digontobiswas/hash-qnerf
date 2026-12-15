# Hash-QNeRF journal experiments — step by step

Every command below is meant to be run literally, in order. Nothing here was
written blind: the modules were executed and the pipeline trained end to end on
a synthetic scene before this was handed to you.

---

## Step 0 — Environment (once)

```bash
conda create -n hqn python=3.11 -y && conda activate hqn
pip install torch --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install pennylane numpy pillow lpips
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`torch.cuda.is_available()` must print `True`. If it prints `False` the whole
grid runs on CPU and takes about ten times longer — fix this before continuing.

`lpips` is required for the LPIPS column. Without it that column stays empty
and I keep the placeholder in the paper.

---

## Step 1 — Get the data

You need the NeRF synthetic (Blender) dataset: `lego`, `chair`, `drums`.

Easiest route:

```bash
pip install nerfstudio
ns-download-data blender --save-dir ./data
```

This downloads the Blender scenes including Lego. Alternatively, download
`nerf_synthetic.zip` from the link in the official NeRF repository README
(github.com/bmild/nerf) and unzip it yourself.

You should end up with exactly this:

```
data/nerf_synthetic/lego/transforms_train.json
data/nerf_synthetic/lego/transforms_val.json
data/nerf_synthetic/lego/transforms_test.json
data/nerf_synthetic/lego/train/r_0.png ...
```

Verify:

```bash
ls data/nerf_synthetic/lego
python -c "import json;d=json.load(open('data/nerf_synthetic/lego/transforms_train.json'));print(len(d['frames']),'train frames')"
```

Expect `100 train frames`. The val split has 100 and test has 200.

---

## Step 2 — Check the setup before spending any compute

```bash
python scripts/check_setup.py --data_root data/nerf_synthetic --scene lego
```

All nine checks must pass. Each one catches a failure that otherwise trains
quietly to a plausible but wrong number. The two that matter most:

- **white background composited** — if this fails your PSNR is not comparable
  to anything published.
- **AABB sane** — an out-of-bounds fraction near 0 or near 1 means the scene
  bounding box is wrong and the hash grid is doing nothing.

Do not continue until this prints `ALL CHECKS PASSED`.

---

## Step 3 — Calibrate (15 minutes, decides the schedule)

```bash
python scripts/train.py \
  --config '{"run_id":"CAL","scene":"lego","seed":0,"encoder":"hash","head":"quantum","n_qubits":8,"depth":1,"hash_cfg":{"L":16,"F":2,"log2_T":14,"N_min":16,"N_max":2048}}' \
  --data_root data/nerf_synthetic --iterations 500 --out calibration.csv
```

Read the minutes printed at step 500 and compute
`hours_per_run = 10000 / 500 * minutes_at_500 / 60`.

| Hours per run | Total for 44 runs | Action |
| --- | --- | --- |
| under 0.5 | under 1 day | Run everything. |
| 0.5 to 2 | 1 to 4 days | Run as specified. Expected on a decent GPU. |
| 2 to 5 | 4 to 9 days | Drop to 2 scenes: `SCENES = ["lego","chair"]` in `configs/grid.py`. |
| over 5 | too long | Set `resolution=100` in `configs/grid.py` and recalibrate. Keep the three seeds. |

Measured reference: **1.2 s/step on 4 CPU threads** at the default
`batch_rays=512`, `n_samples=32`. A GPU should be far faster.

Send me the calibration number before launching the grid.

---

## Step 4 — Run the grid

```bash
python scripts/run_grid.py --data_root data/nerf_synthetic --out runs.csv
```

It skips any `run_id` already finished in `runs.csv`, so you can stop and
restart freely. To run one tier at a time:

```bash
python scripts/run_grid.py --data_root data/nerf_synthetic --only A1   # 9 runs
python scripts/run_grid.py --data_root data/nerf_synthetic --only B    # 8 runs
```

Suggested order if you want results early: `A1`, then `A3`, then `A2`, then
`A4`, then `B`. That gives the headline comparison first.

---

## Step 5 — Noise evaluation

Run after the A1 and A3 checkpoints exist in `checkpoints/`. This loads trained
weights and evaluates only — no training.

```bash
python scripts/eval_noise.py --data_root data/nerf_synthetic \
  --checkpoints checkpoints/A1_lego_s0.pt checkpoints/A3_lego_s0.pt \
  --out noise.csv
```

---

## Step 6 — Send me three files

`runs.csv`, `noise.csv`, `cost.csv`. Leave any cell blank rather than guessing;
a blank keeps the placeholder in the paper, an invented number gets published.

---

## What changed from the first version of the guide

Testing the code changed four things:

1. **Batch size.** `batch_rays=512, n_samples=32` (16,384 points per step), not
   1024×64. At 65,536 points the step time jumps from 1.2 s to 12.4 s — ten
   times worse for four times the points, because the `(N, 256)` state tensor
   and its backward activations stop fitting in cache.
2. **Iterations.** 10,000 with early stopping, not 20,000. Hash grids converge
   early and the extra steps mostly buy nothing.
3. **The classical control is not parameter-matched to the PQC head.** The
   circuit carries `depth × n_qubits` angles — 8 at n=8, depth=1, about 44
   scalars with its readout. No classical network on a 256-dimensional input
   can be built that small, so "parameter-matched head" was not well posed.
   The control now matches **total model size** and both head sizes are
   reported. I will fix Section 4.5 of the manuscript to match.
4. **A new ablation, B8.** The circuit frozen at its random initialisation. If
   B8 matches A1, the *trained* circuit contributes nothing beyond an arbitrary
   fixed unitary — the cheapest and most informative control in the study, and
   no competing paper reports it. This is why the grid is 44 runs, not 43.
