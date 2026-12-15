# Hash-QNeRF

Multiresolution hash encoding inside a hybrid quantum–classical neural radiance
field, and a controlled study of which stage of such a pipeline limits
reconstruction quality at NISQ-scale qubit counts.

Extends the conference version presented at SEQUENCE 2026
([arXiv:2607.21675](https://arxiv.org/abs/2607.21675)).

---

## What this is

A radiance field whose colour-and-density prediction runs on a parameterized
quantum circuit, with the spatial encoder swappable between NeRF's sinusoidal
positional encoding and Instant-NGP's multiresolution hash grid. Everything
downstream of the encoder is held fixed, so the comparison isolates the encoder.

Three reference models are trained under one protocol:

| | Encoder | Head |
| --- | --- | --- |
| Hash-QNeRF | hash grid | parameterized quantum circuit |
| QNeRF baseline | sinusoidal | parameterized quantum circuit |
| Classical control | hash grid | MLP |

Plus an ablation that freezes the circuit at its random initialisation, which
asks whether the *trained* circuit contributes anything beyond an arbitrary
fixed unitary.

## Status

Code is complete and tested end to end. **Results are not yet filled in** — the
44-run grid needs a GPU. `results/*.csv` are empty templates with every run id
pre-populated.

## Install

```bash
conda create -n hqn python=3.11 -y && conda activate hqn
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Data

NeRF synthetic (Blender). Either:

```bash
pip install nerfstudio && ns-download-data blender --save-dir ./data
```

or download `nerf_synthetic.zip` from the link in the
[official NeRF repository](https://github.com/bmild/nerf) README.

Expected layout: `data/nerf_synthetic/<scene>/transforms_{train,val,test}.json`.

## Run

```bash
python scripts/check_setup.py --data_root data/nerf_synthetic --scene lego
python scripts/run_grid.py    --data_root data/nerf_synthetic --out results/runs.csv
```

On a CPU, use the 19-run grid instead — lego only, all three seeds for the four
main models, plus the frozen-circuit control and six ablations:

```bash
python scripts/run_grid.py --reduced --data_root data/nerf_synthetic --out results/runs.csv
```

Measured timings, hash+quantum at n=8, B=256, S=32 (8192 points/step):

| grid | steps | 2 cores | ~8 cores |
| --- | --- | --- | --- |
| full, 44 runs | 10,000 | 60 h | 43 h |
| full, 44 runs | 5,000 | 30 h | 21 h |
| reduced, 19 runs | 10,000 | 26 h | 19 h |
| reduced, 19 runs | 5,000 | 13 h | 9 h |

Thread scaling is poor — 1 to 2 threads measured only 1.35× — because the
workload is memory-bandwidth bound. A many-core CPU helps less than you expect;
batch size matters far more.

`run_grid.py` skips any run already finished in `runs.csv`, so it is safe to
interrupt and resume. `notebooks/colab_run_grid.ipynb` runs the same grid on a
free Colab GPU with checkpointing to Drive.

See [STEP_BY_STEP.md](STEP_BY_STEP.md) for the full procedure, including the
calibration step that tells you whether the grid fits your hardware.

## Figures

Run after the grid. All plain matplotlib — no extra dependencies.

```bash
python scripts/make_pipeline_figure.py --out figures/            # Fig 2, needs nothing
python scripts/make_dataset_figure.py  --data_root data/nerf_synthetic --out figures/
python scripts/render_views.py --data_root data/nerf_synthetic \
    --checkpoints checkpoints/A1_lego_s0.pt checkpoints/A3_lego_s0.pt \
                  checkpoints/A4_lego_s0.pt --out renders/
python scripts/make_teaser.py  --runs results/runs.csv --renders renders/ --out figures/
python scripts/make_figures.py --runs results/runs.csv --curves curves/ --out figures/
```

| File | Role |
| --- | --- |
| `fig_teaser.png` | Figure 1 — held-out renders beside the effect sizes |
| `fig_pipeline.png` | Figure 2 — what changes, and what stays quantum |
| `fig_dataset.png` | Scenes, sample views, camera geometry, splits |
| `fig_main.png` | Test PSNR per scene, one bar per model, points per seed |
| `fig_convergence.png` | Validation PSNR against wall-clock, bands over seeds |
| `fig_ablations.png` | Change in PSNR from default — encoder vs circuit factors |

Every figure is drawn to publication rules: three font sizes by role, open
frame, 400 dpi, Type 42 fonts, and no group told apart by colour alone — marker
shape and hatch differ too, so they survive greyscale and colour-vision
deficiency.

## Layout

```
hashqnerf/      encoders, quantum head, model, rendering, metrics, matching
scripts/        check_setup, train, run_grid, eval_noise
configs/grid.py the 44-run grid — single source of truth
figures/        output of the figure scripts
notebooks/      Colab GPU runner
paper/          LaTeX manuscript
results/        CSV templates, one row per run
```

## Notes on the implementation

**Broadcasting is what makes this tractable.** The circuit is evaluated for the
whole batch of sampled points in one call under `default.qubit` with
`diff_method="backprop"`. Measured on 4 CPU threads, that is ~44× faster than
evaluating points one at a time. Batch size matters sharply: 16,384 points per
step runs at 1.2 s/step, while 65,536 runs at 12.4 s/step — ten times worse for
four times the work, because the state tensor and its backward activations stop
fitting in cache. The configs use `batch_rays=512`, `n_samples=32`.

**Parameter matching.** A hash encoder at the default settings carries ~493k
trainable scalars; sinusoidal encoding carries none. `hashqnerf/matching.py`
equalises the comparison two ways — matched encoded dimensionality, and matched
total parameters (solved by bisection on the real count, not a formula). Both
are reported, because they separate capacity from inductive bias.

**The classical control is not head-parameter-matched**, and cannot be: the
circuit carries only `depth × n_qubits` angles — about 44 scalars with its
readout at n=8, depth=1. No classical network on a 256-dimensional input is that
small. It matches total model size instead, and both head sizes are reported.

**Not yet verified on CUDA.** The code was developed and tested on CPU. Cell 5b
of the Colab notebook checks that the quantum head follows tensors onto the GPU
before you spend hours on it.

## Citing

If you use this code, please cite the conference version until the journal
version appears:

```bibtex
@article{biswas2026hashqnerf,
  title  = {Hash-QNeRF: Multiresolution Hash Encoding for Quantum Neural Radiance Fields},
  author = {Biswas, Digonto and Ballove, Tana and Bandyopadhyay, Anjan and
            Mangal, Sutanu and Pati, Arun Kumar},
  journal = {arXiv preprint arXiv:2607.21675},
  year   = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
