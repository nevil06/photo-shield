"""Experimental: parametrise the perturbation in the 8x8 block-DCT of YCbCr.

Idea from DCT-Shield (Bala et al., ICCV 2025): JPEG works on 8x8 DCT blocks of
YCbCr and throws away high frequencies first. A sign-PGD perturbation in pixel
space is mostly high-frequency, so JPEG removes much of it. Optimising the
coefficients directly, and only the low/mid-frequency ones, puts the budget
where JPEG keeps it.

What this is NOT: a reimplementation of DCT-Shield. Their method targets the
editor's own pipeline with their loss and quantisation-aware training; here
the same PhotoShield objective (VAE latent + ArcFace + LPIPS) is optimised,
only the parametrisation changes. It is opt-in (`domain="dct"`) and must be
measured against the pixel method before anyone relies on it.

The pixel L-inf budget still holds: after every step the pixel delta is
clamped to +-eps and the coefficients are recomputed from it (projection).
"""

from __future__ import annotations

import torch

from .transforms import dct2d, idct2d

# ITU-R BT.601 full-range (what JPEG uses)
_RGB2YCC = torch.tensor([[0.299, 0.587, 0.114],
                         [-0.168736, -0.331264, 0.5],
                         [0.5, -0.418688, -0.081312]])
_YCC2RGB = torch.linalg.inv(_RGB2YCC)


def rgb_to_ycc(x: torch.Tensor) -> torch.Tensor:
    """Linear part only (no +128 offset): we transform *deltas*, not images."""
    return torch.einsum("ij,bjhw->bihw", _RGB2YCC.to(x), x)


def ycc_to_rgb(x: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ij,bjhw->bihw", _YCC2RGB.to(x), x)


def _blocks(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    return x.reshape(b, c, h // 8, 8, w // 8, 8).permute(0, 1, 2, 4, 3, 5)


def _unblocks(x: torch.Tensor) -> torch.Tensor:
    b, c, nh, nw, _, _ = x.shape
    return x.permute(0, 1, 2, 4, 3, 5).reshape(b, c, nh * 8, nw * 8)


def block_dct(x: torch.Tensor) -> torch.Tensor:
    """(B,C,H,W) -> (B,C,H/8,W/8,8,8) orthonormal DCT per block. H, W multiples of 8."""
    return dct2d(_blocks(x))


def block_idct(c: torch.Tensor) -> torch.Tensor:
    return _unblocks(idct2d(c))


def frequency_mask(max_index: int = 7, device=None) -> torch.Tensor:
    """(8,8) 1/0 mask keeping coefficients with u+v <= max_index (36 of 64 at 7).
    JPEG q75 quantises the high-frequency corner hardest, so it is left out."""
    u = torch.arange(8, device=device)
    return ((u[:, None] + u[None, :]) <= max_index).float()


def coeffs_to_delta(c: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked YCbCr block-DCT coefficients -> RGB pixel delta (differentiable)."""
    return ycc_to_rgb(block_idct(c * mask))


def delta_to_coeffs(d: torch.Tensor) -> torch.Tensor:
    return block_dct(rgb_to_ycc(d))
