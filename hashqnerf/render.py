"""Classical volume rendering. Identical for every model in the study."""
import torch


def sample_along_rays(origins, directions, near, far, n_samples, perturb=True):
    """-> points (B,S,3), z_vals (B,S)"""
    B = origins.shape[0]
    t = torch.linspace(0.0, 1.0, n_samples, device=origins.device, dtype=origins.dtype)
    z_vals = near * (1.0 - t) + far * t                       # (S,)
    z_vals = z_vals.expand(B, n_samples).clone()              # (B,S)
    if perturb:
        mids = 0.5 * (z_vals[:, 1:] + z_vals[:, :-1])
        upper = torch.cat([mids, z_vals[:, -1:]], dim=-1)
        lower = torch.cat([z_vals[:, :1], mids], dim=-1)
        z_vals = lower + (upper - lower) * torch.rand_like(z_vals)
    pts = origins[:, None, :] + directions[:, None, :] * z_vals[..., None]
    return pts, z_vals


def volume_render(rgb, sigma, z_vals, directions, white_background=True):
    """rgb (B,S,3), sigma (B,S), z_vals (B,S) -> colour (B,3), acc (B,)"""
    dists = z_vals[:, 1:] - z_vals[:, :-1]
    last = torch.full_like(dists[:, :1], 1e10)
    dists = torch.cat([dists, last], dim=-1)
    dists = dists * directions.norm(dim=-1, keepdim=True)

    alpha = 1.0 - torch.exp(-sigma * dists)                   # (B,S)
    ones = torch.ones_like(alpha[:, :1])
    trans = torch.cumprod(torch.cat([ones, 1.0 - alpha + 1e-10], dim=-1), dim=-1)[:, :-1]
    weights = alpha * trans                                   # (B,S)

    colour = (weights[..., None] * rgb).sum(dim=-2)           # (B,3)
    acc = weights.sum(dim=-1)                                 # (B,)
    if white_background:
        colour = colour + (1.0 - acc[..., None])
    return colour, acc, weights
