"""Spatial and directional encoders.

Two encoders with identical interfaces so the rest of the pipeline never knows
which one it is using: that is what makes the controlled comparison possible.
"""
import math
import torch
import torch.nn as nn


class SinusoidalEncoder(nn.Module):
    """NeRF's fixed Fourier positional encoding. No trainable parameters."""

    def __init__(self, n_freq: int, include_input: bool = True, in_dim: int = 3):
        super().__init__()
        self.n_freq = n_freq
        self.include_input = include_input
        self.in_dim = in_dim
        self.register_buffer(
            "freq_bands", 2.0 ** torch.arange(n_freq, dtype=torch.float32)
        )

    @property
    def out_dim(self) -> int:
        return self.in_dim * (2 * self.n_freq + (1 if self.include_input else 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., in_dim). Sinusoidal encoding expects unnormalised coords.
        scaled = x[..., None] * self.freq_bands           # (..., in_dim, n_freq)
        scaled = scaled.flatten(-2)                        # (..., in_dim*n_freq)
        parts = [torch.sin(scaled), torch.cos(scaled)]
        if self.include_input:
            parts.insert(0, x)
        return torch.cat(parts, dim=-1)


class HashGrid(nn.Module):
    """Instant-NGP multiresolution hash encoding.

    Levels whose dense grid fits inside the table are indexed densely; the rest
    use the XOR spatial hash. Collisions are left unresolved by design -- the
    averaging of colliding gradients is the mechanism, not a bug.
    """

    PRIMES = (1, 2654435761, 805459861)

    def __init__(self, L=16, F=2, log2_T=14, N_min=16, N_max=2048, init_scale=1e-4):
        super().__init__()
        self.L, self.F = L, F
        self.T = 2 ** log2_T

        if L > 1:
            b = math.exp((math.log(N_max) - math.log(N_min)) / (L - 1))
        else:
            b = 1.0
        self.growth_factor = b
        resolutions = [int(math.floor(N_min * (b ** l))) for l in range(L)]
        self.register_buffer("resolutions", torch.tensor(resolutions, dtype=torch.int64))

        # A level is dense when its full grid fits in the table budget.
        self.dense = [((N + 1) ** 3) <= self.T for N in resolutions]
        self.table_sizes = [
            (N + 1) ** 3 if d else self.T for N, d in zip(resolutions, self.dense)
        ]

        self.embeddings = nn.ParameterList([
            nn.Parameter(torch.empty(size, F).uniform_(-init_scale, init_scale))
            for size in self.table_sizes
        ])
        self.register_buffer(
            "primes", torch.tensor(self.PRIMES, dtype=torch.int64)
        )
        # Diagnostics for the silent-failure checks.
        self.last_active_entries = 0
        self.last_oob_fraction = 0.0

    @property
    def out_dim(self) -> int:
        return self.L * self.F

    @property
    def n_table_params(self) -> int:
        return sum(s * self.F for s in self.table_sizes)

    def _index(self, coords: torch.Tensor, level: int) -> torch.Tensor:
        """coords: (..., 3) int64 voxel corner -> (...,) int64 table index."""
        N = int(self.resolutions[level])
        coords = coords.clamp(0, N)
        if self.dense[level]:
            s = N + 1
            return coords[..., 0] * s * s + coords[..., 1] * s + coords[..., 2]
        h = (coords * self.primes).unbind(-1)
        return (h[0] ^ h[1] ^ h[2]) % self.T

    def forward(self, x: torch.Tensor, track_active: bool = False) -> torch.Tensor:
        """x: (B, 3) nominally in [0, 1]^3 -> (B, L*F).

        Points outside the unit cube are clamped, not rejected: along a camera
        ray many samples legitimately fall outside the object bounding box and
        should simply contribute no density (the model masks them). We record
        the out-of-bounds fraction because an ABNORMALLY high value is the
        signature of a wrong scene AABB -- a failure that otherwise trains
        quietly to mediocre PSNR.
        """
        if x.numel():
            oob = ((x < 0.0) | (x > 1.0)).any(dim=-1)
            self.last_oob_fraction = float(oob.float().mean())
        x = x.clamp(0.0, 1.0)
        out, active = [], 0

        for level in range(self.L):
            N = int(self.resolutions[level])
            scaled = x * N
            base = torch.floor(scaled).to(torch.int64)      # (B,3)
            frac = scaled - base.to(scaled.dtype)           # (B,3)

            feat = torch.zeros(x.shape[0], self.F, device=x.device, dtype=x.dtype)
            idx_seen = []
            for corner in range(8):
                offs = torch.tensor(
                    [(corner >> 0) & 1, (corner >> 1) & 1, (corner >> 2) & 1],
                    device=x.device, dtype=torch.int64,
                )
                idx = self._index(base + offs, level)        # (B,)
                w = torch.where(offs.bool(), frac, 1.0 - frac).prod(-1)  # (B,)
                feat = feat + w[:, None] * self.embeddings[level][idx]
                if track_active:
                    idx_seen.append(idx)
            if track_active and idx_seen:
                active += int(torch.cat(idx_seen).unique().numel())
            out.append(feat)

        if track_active:
            self.last_active_entries = active
        return torch.cat(out, dim=-1)
