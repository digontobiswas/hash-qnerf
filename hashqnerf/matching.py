"""Parameter-matching protocol (Section 4.4 of the manuscript).

Two regimes:
  matched-dim    -- sinusoidal encoding widened to the hash encoder's OUTPUT width
  matched-params -- sinusoidal baseline's MLP widened to the hash model's TOTAL size

Both are reported, because they separate "the grid has more capacity" from
"the grid has a better inductive bias".
"""
import math

from .model import RadianceField


def solve_matched_width(target_total, in_dim, state_dim, n_layers=2,
                        head_params=0, lo=8, hi=4096):
    """Smallest MLP width whose model total is >= target_total.

    Solved by bisection on the real parameter count rather than a formula, so
    it cannot silently drift from the model definition.
    """
    def total(w):
        d, n = in_dim, 0
        for _ in range(n_layers):
            n += d * w + w
            d = w
        n += d * state_dim + state_dim
        return n + head_params

    while lo < hi:
        mid = (lo + hi) // 2
        if total(mid) < target_total:
            lo = mid + 1
        else:
            hi = mid
    return lo


def build_matched_sinusoidal(reference: RadianceField, n_qubits, depth,
                             sin_n_freq, dir_n_freq=4, tolerance=0.01):
    """Sinusoidal model whose trainable total matches `reference` within 1%."""
    target = reference.param_counts()["total"]
    probe = RadianceField(encoder="sinusoidal", head="quantum", n_qubits=n_qubits,
                          depth=depth, sin_n_freq=sin_n_freq,
                          dir_n_freq=dir_n_freq, mlp_width=8)
    in_dim = probe.spatial.out_dim + probe.directional.out_dim
    head_params = probe.param_counts()["head"]

    width = solve_matched_width(target, in_dim, 2 ** n_qubits,
                                n_layers=2, head_params=head_params)
    model = RadianceField(encoder="sinusoidal", head="quantum", n_qubits=n_qubits,
                          depth=depth, sin_n_freq=sin_n_freq,
                          dir_n_freq=dir_n_freq, mlp_width=width)
    got = model.param_counts()["total"]
    rel = abs(got - target) / target
    if rel > tolerance:
        raise RuntimeError(
            f"matched-params failed: target={target} got={got} ({rel:.1%} off)"
        )
    return model, width, got, target


def matched_dim_n_freq(hash_out_dim, in_dim=3, include_input=True):
    """n_freq giving the sinusoidal width closest to the hash output width."""
    best, best_err = 1, None
    for nf in range(1, 33):
        d = in_dim * (2 * nf + (1 if include_input else 0))
        err = abs(d - hash_out_dim)
        if best_err is None or err < best_err:
            best, best_err = nf, err
    return best
