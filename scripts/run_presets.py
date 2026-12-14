"""Phase 6 experiment: protect one real photo with every preset and measure it.

    python scripts/run_presets.py --image assets/samples/astronaut_face512.png \
        --out results/product/presets

Each preset runs in its own subprocess so peak RAM is per preset. Results are
written to <out>/presets.json after every preset (resumable: a preset whose
PNG and JSON row exist is skipped unless --force).

Per output we record: dimensions, format, file size, time, peak RAM, faces,
L-inf, mean |d|, PSNR, SSIM, LPIPS, ArcFace cosine of the published photo
(usability: should stay high), ArcFace cosine through the SD VAE round-trip
(protection proxy: lower = stronger), the same proxy for a random +-eps sign
noise control, and background statistics. Visual aids: side-by-side, 100 %
face crop, perturbation x20.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def peak_rss_mb() -> float:
    import psutil

    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)  # Windows: peak working set


def vae_identity(img, ref_kps, vae, ident) -> float | None:
    """ArcFace (ONNX) of the face after the SD VAE round-trip, aligned with the
    ORIGINAL's landmarks (the same view the loss and the Phase 3 metric use)."""
    import torch

    from photoshield.data import to_pil, to_tensor
    from photoshield.models.arcface import align_face

    w, h = img.size
    x = to_tensor(img.crop((0, 0, w // 8 * 8, h // 8 * 8)))
    with torch.no_grad():
        rt = to_pil(vae.decode(vae.encode(x)))
    return ident.embedder.embed_aligned(align_face(rt, ref_kps))


def run_one(args) -> dict:
    import numpy as np
    import torch

    from photoshield.config import preset_config
    from photoshield.data import load_image, save_png, to_pil, to_tensor
    from photoshield.evaluate import sign_noise
    from photoshield.metrics import metric_report
    from photoshield.models.arcface import cosine, get_identity_model
    from photoshield.models.vae import load_vae
    from photoshield.protect.face_region import FaceRegionProtector

    torch.set_num_threads(args.threads)
    name = args.preset + args.tag
    out = Path(args.out)
    src_path = Path(args.image)
    original = load_image(src_path)
    before = src_path.read_bytes()

    cfg = preset_config(args.preset, size=args.size, device="cpu", domain=args.domain,
                        id_lowpass=args.id_lowpass,
                        **({"steps": args.steps} if args.steps else {}))
    t0 = time.perf_counter()
    res = FaceRegionProtector(cfg, verbose=False, progress=lambda m: print(m, flush=True))(original)
    seconds = time.perf_counter() - t0
    png = save_png(res.image, out / f"{name}.png")
    assert src_path.read_bytes() == before, "the original file was modified"

    prot = load_image(png)  # measure what is on disk, not the in-memory tensor
    rep = metric_report(original, prot, device="cpu", with_lpips=True)

    ident = get_identity_model("cpu", torch_embedder=False)
    face = ident.detector.largest(original)
    emb_o, _ = ident.embed_image(original)
    try:
        emb_p, _ = ident.embed_image(prot)
        cos_published = cosine(emb_o, emb_p)
    except ValueError:
        cos_published = None

    vae = load_vae(device="cpu")
    e_rt_o = vae_identity(original, face["kps"], vae, ident)
    e_rt_p = vae_identity(prot, face["kps"], vae, ident)
    eps_meas = rep["linf"]
    noise = sign_noise(original, eps_meas, seed=0)
    e_rt_n = vae_identity(noise, face["kps"], vae, ident)

    # Held-out recogniser (never in the loss): FaceNet/VGGFace2 + MTCNN.
    from photoshield.models.facenet import get_heldout

    def roundtrip(img):
        w, h = img.size
        with torch.no_grad():
            return to_pil(vae.decode(vae.encode(to_tensor(img.crop((0, 0, w // 8 * 8, h // 8 * 8))))))

    net = get_heldout()
    ref_h = net.embed_all(original)[0][0]
    heldout = {
        "cos_published_vs_original": net.best_cos(ref_h, prot),
        "cos_vae_roundtrip_original": net.best_cos(ref_h, roundtrip(original)),
        "cos_vae_roundtrip_protected": net.best_cos(ref_h, roundtrip(prot)),
        "cos_vae_roundtrip_noise_control": net.best_cos(ref_h, roundtrip(noise)),
    }

    # background: pixels outside every protected crop box
    d = (to_tensor(prot) - to_tensor(original)).abs()[0].amax(0)
    inside = torch.zeros_like(d, dtype=torch.bool)
    for reg in res.info["regions"]:
        x0, y0, x1, y1 = reg["box"]
        inside[y0:y1, x0:x1] = True
    bg = d[~inside]

    # visual aids
    x0, y0, x1, y1 = res.info["regions"][0]["box"]
    side = np.concatenate([np.asarray(original), np.asarray(prot)], axis=1)
    from PIL import Image

    Image.fromarray(side).save(out / f"{name}_side_by_side.png")
    crop_o, crop_p = original.crop((x0, y0, x1, y1)), prot.crop((x0, y0, x1, y1))
    Image.fromarray(np.concatenate([np.asarray(crop_o), np.asarray(crop_p)], axis=1)).save(
        out / f"{name}_face_100pct.png")
    to_pil((0.5 + (to_tensor(prot) - to_tensor(original)) * 20).clamp(0, 1)).save(
        out / f"{name}_delta_x20.png")

    hist = [r["info"].get("history") or [] for r in res.info["regions"]]
    row = {
        "preset": args.preset, "name": name, "domain": args.domain,
        "config": {k: cfg.as_dict()[k] for k in ("eps", "steps", "size", "w_latent", "w_lpips",
                                                  "w_identity", "eot_k", "alpha", "id_lowpass")},
        "eps_255": cfg.eps_grey_levels,
        "input": str(src_path), "input_size": f"{original.size[0]}x{original.size[1]}",
        "output": str(png), "output_size": f"{prot.size[0]}x{prot.size[1]}",
        "format": "PNG", "file_bytes": png.stat().st_size, "input_bytes": len(before),
        "seconds": round(seconds, 1), "peak_ram_mb": peak_rss_mb(),
        "faces_detected": res.info["faces_detected"], "faces_protected": res.info["faces_protected"],
        "fallback": res.info["fallback"],
        "regions": [{"box": r["box"], "working_size": r["info"].get("working_size")}
                    for r in res.info["regions"]],
        "linf_255": rep["linf_255"], "mean_abs_255": rep["mean_abs_255"],
        "psnr_db": rep["psnr_db"], "ssim": rep["ssim"], "lpips": rep["lpips"],
        "cos_published_vs_original": cos_published,
        "cos_vae_roundtrip_original": cosine(emb_o, e_rt_o),
        "cos_vae_roundtrip_protected": cosine(e_rt_o, e_rt_p),
        "cos_vae_roundtrip_noise_control": cosine(e_rt_o, e_rt_n),
        "heldout_facenet": heldout,
        "loop_cos_id_start_end": [[h[0].get("cos_id"), h[-1].get("cos_id")] if h else None for h in hist],
        "background_changed_px": int((bg > 0).sum()), "background_px": int(bg.numel()),
        "background_max_255": float(bg.max() * 255) if bg.numel() else 0.0,
        "changed_fraction": res.info["changed_fraction"],
        "original_unchanged": True,
    }
    return row


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="results/product/presets")
    p.add_argument("--presets", nargs="+", default=["invisible", "balanced", "strong"])
    p.add_argument("--preset", help=argparse.SUPPRESS)  # child mode
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--steps", type=int, default=None, help="override preset steps (quick runs)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--force", action="store_true")
    p.add_argument("--domain", choices=("pixel", "dct"), default="pixel")
    p.add_argument("--tag", default="", help="suffix for output names, e.g. _dct")
    p.add_argument("--id-lowpass", type=int, default=0,
                   help="identity term on a face downscaled to N px (0 = off)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.preset:  # child
        row = run_one(args)
        (out / f"{args.preset}{args.tag}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        print(json.dumps(row, indent=2))
        return 0

    rows = []
    for preset in args.presets:
        js = out / f"{preset}{args.tag}.json"
        if js.exists() and (out / f"{preset}{args.tag}.png").exists() and not args.force:
            print(f"[{preset}] exists, skipping (use --force)")
        else:
            print(f"[{preset}] running...", flush=True)
            cmd = [sys.executable, __file__, "--image", args.image, "--out", str(out),
                   "--preset", preset, "--size", str(args.size), "--threads", str(args.threads),
                   "--domain", args.domain, "--tag", args.tag,
                   "--id-lowpass", str(args.id_lowpass)]
            if args.steps:
                cmd += ["--steps", str(args.steps)]
            rc = subprocess.call(cmd)
            if rc != 0:
                print(f"[{preset}] FAILED with exit code {rc}", flush=True)
                rows.append({"preset": preset, "failed": True, "exit_code": rc})
                continue
        rows.append(json.loads(js.read_text(encoding="utf-8")))
        (out / f"presets{args.tag}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / f"presets{args.tag}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0 if not any(r.get("failed") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
