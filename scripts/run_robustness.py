"""Phase 3D experiment: does the protection survive real image transformations?

    python scripts/run_robustness.py --original assets/samples/astronaut_face512.png \
        --protected results/product/presets/{invisible,balanced,strong}.png \
        --out results/product/robustness

For every transformation T (real codecs / resamplers, not the differentiable
approximations used in training) and every input (original, each protected
PNG, a +-eps sign-noise control per budget), we:

    1. apply T, then bring the image back to the original size (an editor
       sees a fixed-size image; this also undoes crops by rescaling)
    2. run the SD VAE round-trip (the protection target)
    3. embed the face with ArcFace, aligned with landmarks detected on
       T(original) so every input is read at the same place
    4. report cos(VAE(T(input)), VAE(T(original)))

Protection survives T when the protected cosine stays well below the noise
control. This is a PROXY: it measures the attacked VAE, not an editor.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402


def _jpeg(img, q):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _webp(img, q):
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _resize(img, s, down=Image.BILINEAR, up=Image.BICUBIC):
    w, h = img.size
    return img.resize((max(8, round(w * s)), max(8, round(h * s))), down).resize((w, h), up)


def _crop(img, frac):
    w, h = img.size
    cw, ch = round(w * frac), round(h * frac)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BICUBIC)


def _ycbcr(img):
    return img.convert("YCbCr").convert("RGB")


def _screenshot(img):
    # display scaling 125 % then capture back + 8-bit palette-free re-encode
    w, h = img.size
    big = img.resize((round(w * 1.25), round(h * 1.25)), Image.BILINEAR)
    return _jpeg(big.resize((w, h), Image.LANCZOS), 90)


TRANSFORMS = {
    "none": lambda im: im,
    "png_metadata_strip": lambda im: im.copy(),   # pixels identical by construction; recorded for completeness
    "jpeg95": lambda im: _jpeg(im, 95),
    "jpeg75": lambda im: _jpeg(im, 75),
    "jpeg50": lambda im: _jpeg(im, 50),
    "webp80": lambda im: _webp(im, 80),
    "resize75": lambda im: _resize(im, 0.75),
    "resize50": lambda im: _resize(im, 0.5),
    "upscale2x": lambda im: _resize(im, 2.0, Image.BICUBIC, Image.LANCZOS),
    "crop90": lambda im: _crop(im, 0.9),
    "ycbcr_roundtrip": _ycbcr,
    "screenshot_like": _screenshot,
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--original", required=True)
    p.add_argument("--protected", nargs="+", required=True)
    p.add_argument("--out", default="results/product/robustness")
    p.add_argument("--transforms", nargs="+", default=list(TRANSFORMS))
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()

    import torch

    from photoshield.data import load_image, to_pil, to_tensor
    from photoshield.evaluate import measured_eps, sign_noise
    from photoshield.models.arcface import align_face, cosine, get_identity_model
    from photoshield.models.vae import load_vae

    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    original = load_image(args.original)
    inputs = {"original": original}
    for path in args.protected:
        img = load_image(path)
        inputs[Path(path).stem] = img
        k = round(measured_eps(original, img) * 255)
        inputs.setdefault(f"noise_{k}", sign_noise(original, k / 255, seed=0))

    vae = load_vae(device="cpu")
    ident = get_identity_model("cpu", torch_embedder=False)

    def rt(img):
        w, h = img.size
        x = to_tensor(img.crop((0, 0, w // 8 * 8, h // 8 * 8)))
        with torch.no_grad():
            return to_pil(vae.decode(vae.encode(x)))

    rows = []
    for tname in args.transforms:
        T = TRANSFORMS[tname]
        t_orig = T(original)
        face = ident.detector.largest(t_orig)
        if face is None:
            rows.append({"transform": tname, "error": "no face in T(original)"})
            print(f"{tname:18s} no face in T(original)", flush=True)
            continue
        ref = ident.embedder.embed_aligned(align_face(rt(t_orig), face["kps"]))
        row = {"transform": tname}
        for label, img in inputs.items():
            if label == "original":
                continue
            emb = ident.embedder.embed_aligned(align_face(rt(T(img)), face["kps"]))
            row[label] = cosine(ref, emb)
        rows.append(row)
        print(f"{tname:18s} " + "  ".join(f"{k}={v:.3f}" for k, v in row.items() if k != "transform"),
              flush=True)
        (out / "robustness.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    labels = [k for k in inputs if k != "original"]
    md = ["# Robustness (VAE-proxy identity cosine; lower = protection survives)", "",
          "cos(VAE(T(input)), VAE(T(original))), ArcFace aligned on T(original). "
          "Compare each preset with the noise control of the same budget.", "",
          "| transform | " + " | ".join(labels) + " |", "|" + "---|" * (1 + len(labels))]
    for r in rows:
        md.append(f"| {r['transform']} | " + " | ".join(
            (f"{r[l]:.3f}" if l in r else r.get("error", "—")) for l in labels) + " |")
    (out / "robustness.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
