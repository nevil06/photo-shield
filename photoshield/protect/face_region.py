"""Full-resolution protection focused on the faces.

`PGDProtector` attacks the whole photo at a working size (256/512 px) and
returns that small image. For a product that is wrong twice:

1. The user gets back a smaller photo than they put in.
2. Most of the CPU time goes into background pixels, while identity lives in
   the face.

`FaceRegionProtector` instead:

    detect every face in the full-size photo
    for each face (largest first):
        cut a square crop around it (face size x `context`), sides a multiple of 8
        if the crop fits in cfg.size: attack it at its native pixels (exact)
        else: attack a downscaled copy and upsample the perturbation
        write the perturbation into the full-size photo
    clamp the total change to +-eps, assert the budget on the result

Overlapping crops: a larger face wins; a later face only writes pixels no
earlier face wrote, so one face's protection is never overwritten.

No face found: fall back to a whole-image latent attack (no identity term),
upsampled to full size, and say so in `info["fallback"]`.

Honest limit: when a crop is larger than cfg.size, the perturbation is
upsampled, so it is smoother than one computed at native resolution. Most AI
services downscale uploads before encoding, which partly undoes that, but it
is not measured.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Callable

import torch
import torch.nn.functional as F
from PIL import Image

from ..config import ProtectConfig, resolve_device
from ..data import round_to_multiple, to_pil, to_tensor
from .base import ProtectResult, Protector

# Detection runs on a copy whose long side is at most this. YuNet on a 12 MP
# photo is slow and gains nothing for the face sizes we can protect.
DETECT_LONG_SIDE = 1280
MIN_CROP = 64  # ProtectConfig.size minimum; smaller faces are skipped


def face_crop_box(
    face_box: tuple[float, float, float, float],
    image_size: tuple[int, int],
    context: float = 2.0,
) -> tuple[int, int, int, int] | None:
    """Square-ish crop (x0, y0, x1, y1) around a face, sides multiples of 8.

    `context` = crop side / largest face side. 2.0 keeps hair, ears and chin,
    which the identity alignment and the VAE both see. The crop is shifted (not
    shrunk) to stay inside the image; it only shrinks when the image is smaller.
    Returns None when the crop would be smaller than MIN_CROP.
    """
    x, y, w, h = face_box
    W, H = image_size
    side = max(w, h) * context
    cx, cy = x + w / 2, y + h / 2

    def span(center: float, length: float, limit: int) -> tuple[int, int]:
        length = min(length, limit)
        n = round_to_multiple(int(length))
        if n > limit:
            n = (limit // 8) * 8
        start = int(round(center - n / 2))
        start = max(0, min(start, limit - n))
        return start, start + n

    x0, x1 = span(cx, side, W)
    y0, y1 = span(cy, side, H)
    if x1 - x0 < MIN_CROP or y1 - y0 < MIN_CROP:
        return None
    return x0, y0, x1, y1


def _default_detector():
    from ..models.arcface import get_identity_model

    return get_identity_model(device="cpu", torch_embedder=False).detector


def detect_faces(image: Image.Image, detector=None) -> list[dict]:
    """Faces in full-resolution coordinates, largest first."""
    detector = detector or _default_detector()
    w, h = image.size
    scale = min(1.0, DETECT_LONG_SIDE / max(w, h))
    small = image if scale == 1.0 else image.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR
    )
    faces = []
    for f in detector.detect(small):
        bx, by, bw, bh = (v / scale for v in f["box"])
        faces.append({"box": (bx, by, bw, bh), "score": f["score"]})
    return sorted(faces, key=lambda f: f["box"][2] * f["box"][3], reverse=True)


def feather_mask(
    height: int, width: int, feather: int, sides: tuple[bool, bool, bool, bool] = (True, True, True, True)
) -> torch.Tensor:
    """(1,1,H,W) weights in [0,1]: 1 inside, cosine ramp to 0 over `feather` px.

    `sides` = (left, top, right, bottom): ramp only on edges that lie inside the
    photo. A crop edge on the photo border needs no ramp (there is no seam).
    Why: a hard-edged crop leaves a visible square at 8-16/255.
    """
    def ramp(n: int, lo: bool, hi: bool) -> torch.Tensor:
        idx = torch.arange(n, dtype=torch.float32)
        w = torch.ones(n)
        if feather <= 0:
            return w
        t = lambda d: 0.5 - 0.5 * torch.cos(torch.pi * (d / feather).clamp(0, 1))  # noqa: E731
        if lo:
            w = torch.minimum(w, t(idx + 0.5))
        if hi:
            w = torch.minimum(w, t(n - idx - 0.5))
        return w

    left, top, right, bottom = sides
    return (ramp(height, top, bottom)[:, None] * ramp(width, left, right)[None, :])[None, None]


class FaceRegionProtector(Protector):
    """Protect every detected face at (close to) native resolution.

    `inner_factory(cfg) -> Protector` builds the per-crop attacker (default
    `PGDProtector`); `detector` must have `.detect(PIL) -> [{'box','score'}]`.
    Both are injectable so tests run without model weights.
    """

    name = "pgd-face-region"

    def __init__(
        self,
        cfg: ProtectConfig | None = None,
        *,
        context: float = 2.0,
        max_faces: int = 5,
        feather: float = 0.08,
        verbose: bool = False,
        inner_factory: Callable[[ProtectConfig], Protector] | None = None,
        detector=None,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(cfg)
        if context < 1.0:
            raise ValueError("context must be >= 1 (crop at least as large as the face)")
        if max_faces < 1:
            raise ValueError("max_faces must be >= 1")
        if not 0 <= feather < 0.5:
            raise ValueError("feather must be in [0, 0.5) (fraction of the crop side)")
        self.feather = feather
        self.context = context
        self.max_faces = max_faces
        self.verbose = verbose
        self.detector = detector
        self.progress = progress or (print if verbose else (lambda _msg: None))
        self.device = resolve_device(self.cfg.device)
        if inner_factory is None:
            from .pgd_engine import PGDProtector

            def inner_factory(c: ProtectConfig) -> Protector:
                return PGDProtector(c, verbose=verbose)

        self.inner_factory = inner_factory

    # ------------------------------------------------------------ helpers
    def _run_region(self, region: Image.Image, cfg: ProtectConfig) -> tuple[torch.Tensor, dict]:
        """Attack one region; return its delta at the region's own size + info."""
        rw, rh = region.size
        if max(rw, rh) <= cfg.size:
            # Native resolution: sides are multiples of 8 and the long side equals
            # cfg.size, so the inner working image is exactly this crop.
            cfg = replace(cfg, size=max(rw, rh))
        try:
            res = self.inner_factory(cfg)(region)
        except ValueError as exc:
            # The full-photo detector found a face but the crop-level detector
            # did not (blur, profile view). Keep the latent attack, drop identity.
            if cfg.w_identity <= 0 or "no face" not in str(exc):
                raise
            self.progress("  face not re-detected in the crop - identity term off for this face")
            cfg = replace(cfg, w_identity=0.0)
            res = self.inner_factory(cfg)(region)
            res.info["identity_dropped"] = True
        delta = res.delta.float()
        dh, dw = delta.shape[-2:]
        if (dw, dh) != (rw, rh):
            # Inner worked on a downscaled copy (and may have floored to /8).
            # Map its area back: working px * (region long side / working long side).
            s = max(rw, rh) / cfg.size
            tw, th = min(rw, round(dw * s)), min(rh, round(dh * s))
            up = F.interpolate(delta, size=(th, tw), mode="bilinear", align_corners=False)
            delta = torch.zeros(1, 3, rh, rw)
            delta[..., :th, :tw] = up
        return delta, res.info

    # ------------------------------------------------------------ main
    def protect(self, image: Image.Image) -> ProtectResult:
        started = time.perf_counter()
        image = image.convert("RGB")
        W, H = image.size
        x = to_tensor(image)
        delta = torch.zeros_like(x)
        written = torch.zeros(1, 1, H, W, dtype=torch.bool)
        eps = self.cfg.eps

        faces = detect_faces(image, self.detector)
        regions = []
        for f in faces[: self.max_faces]:
            box = face_crop_box(f["box"], (W, H), self.context)
            if box is not None:
                regions.append((f, box))
        skipped = len(faces) - len(regions)

        info: dict = {
            "protector": self.name,
            "device": self.device,
            "config": self.cfg.as_dict(),
            "input_size": f"{W}x{H}",
            "output_size": f"{W}x{H}",
            "faces_detected": len(faces),
            "faces_protected": 0,
            "faces_skipped": skipped,
            "regions": [],
            "fallback": None,
        }

        if not regions:
            # No usable face: protect the whole image without the identity term.
            cfg = replace(self.cfg, w_identity=0.0)
            info["fallback"] = (
                "no face detected: whole-image latent attack only (no identity term)"
            )
            self.progress("no face detected - protecting the whole image without the identity term")
            whole = image.crop((0, 0, (W // 8) * 8, (H // 8) * 8))
            d, sub = self._run_region(whole, cfg)
            delta[..., : d.shape[-2], : d.shape[-1]] = d
            info["regions"].append({"box": [0, 0, whole.size[0], whole.size[1]], "info": _slim(sub)})
        else:
            for i, (face, (x0, y0, x1, y1)) in enumerate(regions):
                self.progress(
                    f"face {i + 1}/{len(regions)}: crop {x1 - x0}x{y1 - y0} at ({x0},{y0})"
                )
                d, sub = self._run_region(image.crop((x0, y0, x1, y1)), self.cfg)
                if self.feather > 0:
                    f = max(2, round(self.feather * min(x1 - x0, y1 - y0)))
                    d = d * feather_mask(y1 - y0, x1 - x0, f,
                                         (x0 > 0, y0 > 0, x1 < W, y1 < H))
                free = ~written[..., y0:y1, x0:x1]
                delta[..., y0:y1, x0:x1] = torch.where(free, d, delta[..., y0:y1, x0:x1])
                written[..., y0:y1, x0:x1] = True
                info["regions"].append(
                    {"box": [x0, y0, x1, y1], "face_score": face["score"], "info": _slim(sub)}
                )
            info["faces_protected"] = len(regions)

        x_adv = (x + delta.clamp(-eps, eps)).clamp(0.0, 1.0)
        # Quantise to uint8 exactly as the saved PNG will be, then measure.
        # x is uint8/255 and |delta| <= eps = k/255, so rounding cannot exceed k.
        out = to_pil(x_adv)
        eff = to_tensor(out) - x
        linf = float(eff.abs().max())
        if linf > eps + 1e-6:
            raise RuntimeError(f"budget violated: linf={linf:.6f} > eps={eps:.6f}")
        info["linf"] = linf
        info["linf_255"] = linf * 255.0
        changed = eff.abs().amax(dim=1, keepdim=True) > 0
        info["changed_fraction"] = float(changed.float().mean())
        info["changed_outside_regions"] = int((changed & ~written).sum()) if regions else None
        info["seconds"] = round(time.perf_counter() - started, 2)
        return ProtectResult(image=out, delta=eff, info=info)


def _slim(info: dict) -> dict:
    """Per-region info without the bulky config copy; keeps the loss history."""
    keep = ("working_size", "linf_255", "loss_start", "loss_end", "seconds", "history",
            "identity_dropped")
    return {k: info[k] for k in keep if k in info}
