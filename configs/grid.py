"""The experiment grid. Single source of truth for every run."""

SCENES = ["lego", "chair"]
SEEDS = [0, 1, 2]

# Fixed for EVERY run. Changing one of these invalidates everything already run.
COMMON = dict(
    resolution=200,
    white_background=True,
    n_samples=32,          # S
    batch_rays=256,        # B  -> N = 8192 points/step
    # 5,000 steps, not 10,000. Measured on a T4: 0.204 s/step, so 10,000 steps
    # puts the 32-run grid at 20 h and 5,000 puts it at 10.3 h. The cost is
    # 0.86 dB of absolute PSNR (22.66 vs 23.52 on A1/lego/seed0). Every claim in
    # the paper is relative -- hash vs sinusoidal, quantum vs classical, encoder
    # vs circuit -- so a fixed budget shared by all models keeps them valid.
    # NOTHING here may change once the first run is in runs.csv.
    iterations=5000,
    patience=1500,
    near=2.0, far=6.0, aabb=1.5,
    n_test_views=10,       # fixed, evenly spaced; same indices for every model
)

# Batch size is set by cache, not by core count. Measured on 2 cores:
#   4096 pts/step  0.257 s      8192 pts/step  0.426 s      16384 pts/step  1.478 s
# The jump from 8192 to 16384 costs 3.5x for 2x the work -- the state tensor and
# its backward activations stop fitting in cache. The cliff sits at a different
# place on every machine, so run scripts/train.py with --iterations 500 once and
# check before committing to the grid.
#
# Thread scaling is poor because the workload is bandwidth-bound: 1 -> 2 threads
# measured only 1.35x. Do not expect a many-core CPU to rescue a bad batch size.

CPU_PRESET = dict(batch_rays=256, n_samples=32, iterations=5000, patience=1000)

HASH_DEFAULT = dict(L=16, F=2, log2_T=14, N_min=16, N_max=2048)


def tier_a():
    runs = []
    for tag, enc, head, extra in [
        ("A1", "hash",       "quantum",   {}),
        ("A2", "sinusoidal", "quantum",   {"match": "params"}),
        ("A3", "sinusoidal", "quantum",   {"match": "dim"}),
        ("A4", "hash",       "classical", {}),
    ]:
        for scene in SCENES:
            for seed in SEEDS:
                runs.append(dict(run_id=f"{tag}_{scene}_s{seed}", scene=scene,
                                 seed=seed, encoder=enc, head=head,
                                 n_qubits=8, depth=1, hash_cfg=dict(HASH_DEFAULT),
                                 **extra))
    return runs


def tier_b():
    """Ablations: lego, seed 0, one factor changed from the A1 default."""
    out = []

    def base(run_id, **over):
        r = dict(run_id=run_id, scene="lego", seed=0, encoder="hash",
                 head="quantum", n_qubits=8, depth=1,
                 hash_cfg=dict(HASH_DEFAULT))
        for k, v in over.items():
            if k in ("L", "F", "log2_T"):
                r["hash_cfg"][k] = v
            else:
                r[k] = v
        return r

    out.append(base("B1_lego_s0", log2_T=12))
    out.append(base("B2_lego_s0", log2_T=16))
    out.append(base("B3_lego_s0", L=8))
    out.append(base("B4_lego_s0", L=12))
    out.append(base("B5_lego_s0", F=4))
    out.append(base("B6_lego_s0", n_qubits=4))
    out.append(base("B7_lego_s0", depth=2))
    # B8: the circuit is held at its random initialisation. If this matches A1,
    # the TRAINED circuit is contributing nothing -- the cheapest and most
    # informative control in the whole study.
    out.append(base("B8_lego_s0", freeze_circuit=True))
    return out


def reduced():
    """19 runs: the smallest grid that still supports the paper's claims.

    One scene (lego) with all three seeds for the four main models, plus the
    frozen-circuit control and six ablations at one seed. Four of those six vary
    the encoder and two vary the circuit, which is what the central claim needs:
    whether encoder capacity or circuit capacity moves the metrics more.

    A single scene is a stated limitation, not a hidden one -- say so in the
    paper. The comparison stays valid because every model gets an identical
    budget; only the absolute numbers suffer.
    """
    keep_b = {"B1_lego_s0", "B2_lego_s0", "B3_lego_s0",
              "B5_lego_s0", "B6_lego_s0", "B7_lego_s0", "B8_lego_s0"}
    runs = [r for r in tier_a() if r["scene"] == "lego"]
    runs += [r for r in tier_b() if r["run_id"] in keep_b]
    return runs


def all_runs():
    return tier_a() + tier_b()


if __name__ == "__main__":
    import sys
    runs = reduced() if "--reduced" in sys.argv else all_runs()
    print(f"{len(runs)} runs")
    for r in runs:
        print(" ", r["run_id"])
