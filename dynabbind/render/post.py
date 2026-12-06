"""Image-space effects composited onto ray-traced PyMOL renders.

* Silhouettes (ChimeraX ``graphics silhouettes`` look): PyMOL's ``ray_trace_mode 2``
  renders only the ray-traced outlines (depth and edge discontinuities) as black
  lines. ``pm.save`` renders one outline pass with opaque surfaces only and one
  with everything else, so cartoon outlines show through translucent surfaces;
  here they are thickened to a resolution-independent width and multiplied in.
* Glow (the bloom idea of chimenodes / Molecular Nodes): an emission pass in which
  only the glowing atoms are lit (everything else black, so translucent surfaces
  dim what lies behind them) is blurred over several scales, added to the render
  in linear light and soft-clipped so highlights roll off instead of clipping.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def line_mask(outline_rgb: np.ndarray, width_px: float) -> np.ndarray:
    """Outline render (black lines on white) -> line coverage in [0, 1], thickened
    to ``width_px`` and lightly anti-aliased."""
    L = 1.0 - outline_rgb[..., :3].mean(-1)
    L = np.clip((L - 0.15) / 0.6, 0, 1)
    r = max(0.0, (width_px - 1.0) / 2.0)
    if r >= 0.5:
        k = int(np.ceil(r))
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        L = ndi.grey_dilation(L, footprint=(xx ** 2 + yy ** 2) <= r * r + 0.25)
    return np.clip(ndi.gaussian_filter(L, 0.6), 0, 1)


def apply_lines(img: np.ndarray, mask: np.ndarray, opacity: float, color=(0.05, 0.05, 0.05)):
    a = (mask * opacity)[..., None]
    out = img.copy()
    out[..., :3] = img[..., :3] * (1 - a) + np.asarray(color)[None, None, :] * a
    return out


def _blur_pyramid(E: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of an HxWx3 image with large sigma via down/up-sampling."""
    f = max(1, int(sigma // 4))
    if f == 1:
        return ndi.gaussian_filter(E, (sigma, sigma, 0))
    H, W = E.shape[:2]
    h, w = H // f, W // f
    small = E[:h * f, :w * f].reshape(h, f, w, f, 3).mean((1, 3))
    small = ndi.gaussian_filter(small, (sigma / f, sigma / f, 0))
    up = ndi.zoom(small, (H / h, W / w, 1), order=1)
    return up[:H, :W]


def bloom(base_srgb: np.ndarray, emission_srgb: np.ndarray, scale: float, strength: float = 1.0,
          radius: float = 1.0, core: float = 0.6, knee: float = 0.75) -> np.ndarray:
    """``scale`` restores emission intensities that were divided down to fit 8 bits."""
    rgb = base_srgb[..., :3]
    base = srgb_to_linear(rgb)
    E = srgb_to_linear(emission_srgb[..., :3]) * scale
    H = rgb.shape[0]
    glow = np.zeros_like(E)
    for s, w in zip((0.004, 0.012, 0.03, 0.07), (0.35, 0.3, 0.2, 0.15)):
        glow += w * _blur_pyramid(E, max(1.0, s * radius * H))
    lin = base + strength * (core * E + glow)
    # soft shoulder: identity below ``knee``, smooth roll-off to 1 above it
    over = np.maximum(lin - knee, 0)
    lin = np.minimum(lin, knee) + (1 - knee) * np.tanh(over / (1 - knee))
    out = base_srgb.copy()
    out[..., :3] = linear_to_srgb(lin)
    return out
