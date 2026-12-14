"""Held-out face recogniser: FaceNet (InceptionResnetV1, VGGFace2) + MTCNN.

Why this exists: the protection is optimised against ArcFace (buffalo_l
w600k_r50) and YuNet. Scoring with the same models lets the perturbation fool
the *metric* instead of changing the face (measured: an InstructPix2Pix "oil
painting" edit of the protected photo still looked like the same person to a
human but scored ArcFace -0.04). This pipeline shares nothing with the attack:

    detector   : MTCNN (facenet-pytorch's bundled P/R/O-Net weights), not YuNet
    recogniser : InceptionResnetV1 trained on VGGFace2 (Google FaceNet recipe),
                 not ArcFace / WebFace600K
    crop       : MTCNN box + margin, 160x160, no landmark alignment

Weights: weights/facenet/20180402-114759-vggface2.pt (111.9 MB), from
https://github.com/timesler/facenet-pytorch/releases/tag/v2.2.9,
SHA-256 281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b.
Install the package with `pip install --no-deps facenet-pytorch==2.6.0`
(its declared torch pin would otherwise downgrade torch).

Typical cosines for this model: same person 0.5-0.95, different people < 0.3.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..config import WEIGHTS_DIR

FACENET_WEIGHTS = WEIGHTS_DIR / "facenet" / "20180402-114759-vggface2.pt"
FACENET_SHA256 = "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b"
FACENET_URL = ("https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/"
               "20180402-114759-vggface2.pt")


class HeldOutFaceNet:
    """`embed_all(img) -> [(embedding (512,), box, prob)]`, largest face first."""

    def __init__(self, weights: Path = FACENET_WEIGHTS, verify_hash: bool = True) -> None:
        try:
            from facenet_pytorch import MTCNN, InceptionResnetV1
        except ImportError as exc:
            raise RuntimeError(
                "facenet-pytorch is not installed: pip install --no-deps facenet-pytorch==2.6.0"
            ) from exc
        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(f"held-out FaceNet weights missing: {weights}\n"
                                    f"download: {FACENET_URL}")
        if verify_hash:
            digest = hashlib.sha256(weights.read_bytes()).hexdigest()
            if digest != FACENET_SHA256:
                raise RuntimeError(f"{weights}: SHA-256 {digest} != expected {FACENET_SHA256}")
        self.mtcnn = MTCNN(image_size=160, margin=20, keep_all=True, post_process=True,
                           select_largest=True, device="cpu")
        self.net = InceptionResnetV1(pretrained=None, classify=False).eval()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        # the checkpoint also holds the VGGFace2 classifier head; we only embed
        state = {k: v for k, v in state.items() if not k.startswith("logits.")}
        self.net.load_state_dict(state)

    @torch.no_grad()
    def embed_all(self, img: Image.Image) -> list[tuple[np.ndarray, tuple, float]]:
        img = img.convert("RGB")
        boxes, probs = self.mtcnn.detect(img)
        if boxes is None:
            return []
        faces = self.mtcnn.extract(img, boxes, None)  # (N,3,160,160), standardised
        emb = self.net(faces)
        emb = torch.nn.functional.normalize(emb, dim=-1).numpy()
        out = [(emb[i], tuple(round(float(v), 1) for v in boxes[i]), float(probs[i]))
               for i in range(len(boxes))]
        return sorted(out, key=lambda t: (t[1][2] - t[1][0]) * (t[1][3] - t[1][1]), reverse=True)

    def best_cos(self, ref: np.ndarray, img: Image.Image) -> float | None:
        """Cosine of the face in `img` that best matches `ref`; None if no face."""
        faces = self.embed_all(img)
        if not faces:
            return None
        return max(float(np.dot(ref, e)) for e, _, _ in faces)


_CACHE: dict[str, HeldOutFaceNet] = {}


def get_heldout() -> HeldOutFaceNet:
    if "m" not in _CACHE:
        _CACHE["m"] = HeldOutFaceNet()
    return _CACHE["m"]
