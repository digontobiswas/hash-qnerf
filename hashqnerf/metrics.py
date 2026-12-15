"""PSNR, SSIM and (optional) LPIPS. SSIM implemented directly so the only
heavy dependency is the optional LPIPS package."""
import math
import torch
import torch.nn.functional as F


def psnr(pred, target):
    mse = F.mse_loss(pred, target).item()
    return float("inf") if mse == 0 else -10.0 * math.log10(mse)


def _gaussian(window_size, sigma, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def ssim(pred, target, window_size=11, sigma=1.5):
    """pred/target: (H,W,3) in [0,1]."""
    x = pred.permute(2, 0, 1)[None]
    y = target.permute(2, 0, 1)[None]
    C = x.shape[1]
    g = _gaussian(window_size, sigma, x.device, x.dtype)
    win = (g[:, None] @ g[None, :]).expand(C, 1, window_size, window_size).contiguous()
    pad = window_size // 2
    mu_x = F.conv2d(x, win, padding=pad, groups=C)
    mu_y = F.conv2d(y, win, padding=pad, groups=C)
    mx2, my2, mxy = mu_x ** 2, mu_y ** 2, mu_x * mu_y
    sx = F.conv2d(x * x, win, padding=pad, groups=C) - mx2
    sy = F.conv2d(y * y, win, padding=pad, groups=C) - my2
    sxy = F.conv2d(x * y, win, padding=pad, groups=C) - mxy
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mxy + C1) * (2 * sxy + C2)) / ((mx2 + my2 + C1) * (sx + sy + C2))
    return float(m.mean())


_LPIPS = None

def lpips(pred, target, net="alex"):
    """AlexNet backbone -- the NeRF convention. Returns None if unavailable."""
    global _LPIPS
    if _LPIPS is None:
        try:
            import lpips as _m
            _LPIPS = _m.LPIPS(net=net)
        except Exception:
            _LPIPS = False
    if _LPIPS is False:
        return None
    x = pred.permute(2, 0, 1)[None] * 2 - 1
    y = target.permute(2, 0, 1)[None] * 2 - 1
    with torch.no_grad():
        return float(_LPIPS(x, y))
