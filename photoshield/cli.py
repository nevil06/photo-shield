"""Command line entry point.

    protect   protect photos (every face, full resolution) and save protected PNGs
    score     score AI edits (Gemini, ChatGPT, ...) against your face
    metrics   compare two images (original vs protected)
    demo      end-to-end smoke test on a synthetic image (no photos needed)
    fetch-lpips  pre-download the LPIPS trunk so nothing downloads mid-run
    check-face   detect the face and save the aligned 112x112 crop
    eval      run a real editor on original / protected / noise (Phase 5)
    ui        start the Gradio web UI (Phase 6)

Run with:  python -m photoshield.cli <command> --help
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

from .config import ProtectConfig, resolve_device
from .data import load_image, linf, save_png, synthetic_image, to_tensor
from .metrics import format_report, metric_report


def _print_report(title: str, report: dict) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print(format_report(report))
    print()


# ---------------------------------------------------------------- commands
def _collect_inputs(paths: list[str]) -> list[Path]:
    """Files as given; folders expand to their images (not recursive), sorted."""
    from .data import IMG_EXTS

    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out.extend(sorted(
                f for f in p.iterdir()
                if f.suffix.lower() in IMG_EXTS and not f.stem.endswith("_protected")
            ))
        elif p.is_file():
            out.append(p)
        else:
            raise SystemExit(f"error: not found: {p}")
    if not out:
        raise SystemExit("error: no images found")
    return out


def _protect_config(args: argparse.Namespace, device: str) -> ProtectConfig:
    """Preset values, then any flag the user typed on top."""
    from .config import PRESETS, preset_config

    size = args.size or 512  # crops up to 512 px are attacked at native resolution
    explicit = dict(
        eps=args.eps_255 / 255.0 if args.eps_255 is not None else None,
        steps=args.steps,
        w_identity=args.w_identity,
        eot_k=args.eot_k,
        id_lowpass=args.id_lowpass,
    )
    if args.preset:
        return preset_config(args.preset, size=size, seed=args.seed, device=device,
                             latent_target=args.target, domain=args.domain, **explicit)
    base = {**PRESETS["invisible"]} if not args.whole_image else dict(
        eps=4 / 255, steps=50, w_identity=0.0, eot_k=0
    )
    base.update({k: v for k, v in explicit.items() if v is not None})
    return ProtectConfig(size=size, seed=args.seed, device=device, latent_target=args.target,
                         domain=args.domain, **base)


def cmd_protect(args: argparse.Namespace) -> int:
    """Protect one or more photos.

    Default: every face is protected at close to native resolution and the
    output has the same size as the input. `--whole-image` is the original
    research path (whole photo at the working size, output at that size).
    """
    device = resolve_device(args.device)
    cfg = _protect_config(args, device)
    inputs = _collect_inputs(args.image)
    if args.output and len(inputs) > 1 and Path(args.output).suffix:
        raise SystemExit("error: with several inputs, -o must be a folder")
    if args.output and len(inputs) == 1 and Path(args.output).suffix and \
            Path(args.output).suffix.lower() != ".png":
        raise SystemExit("error: the protected image is always saved as PNG (lossless); "
                         "JPEG would weaken the perturbation. Use a .png output name.")

    mode = "whole image (working size)" if args.whole_image else "faces, full resolution"
    print(f"config: eps={cfg.eps_grey_levels}/255 steps={cfg.steps} size={cfg.size} "
          f"w_identity={cfg.w_identity:g} eot_k={cfg.eot_k} device={device}")
    print(f"mode  : {mode}" + (f", preset {args.preset}" if args.preset else ""))

    failures = 0
    used: set[Path] = set()
    for i, path in enumerate(inputs, 1):
        if len(inputs) > 1:
            print(f"\n[{i}/{len(inputs)}] {path}")
        out = _output_path(path, args, len(inputs))
        n = 2
        while out.resolve() in used:  # two inputs with the same name -> a/x.jpg, b/x.jpg
            out = out.with_name(f"{path.stem}_protected_{n}.png")
            n += 1
        used.add(out.resolve())
        if out.resolve() == path.resolve():
            failures += 1
            print(f"error: {path}: output would overwrite the original; choose another -o", file=sys.stderr)
            continue
        try:
            _protect_one(path, args, cfg, device, out)
        except (ValueError, RuntimeError, OSError) as exc:  # OSError: unreadable/corrupt image
            failures += 1
            print(f"error: {path}: {exc}", file=sys.stderr)
    if failures:
        print(f"\n{failures} of {len(inputs)} image(s) failed; see errors above.", file=sys.stderr)
    return 1 if failures else 0


def _output_path(path: Path, args: argparse.Namespace, n_inputs: int) -> Path:
    name = path.stem + "_protected.png"
    if not args.output:
        return path.with_name(name)
    out = Path(args.output)
    if n_inputs == 1 and out.suffix:
        return out
    return out / name


def _protect_one(path: Path, args: argparse.Namespace, cfg: ProtectConfig, device: str, out: Path) -> None:
    img = load_image(path)
    print(f"input : {path}  {img.size[0]}x{img.size[1]}")
    if args.whole_image:
        from .protect.pgd_engine import PGDProtector

        protector = PGDProtector(cfg, verbose=not args.quiet)
        result = protector(img)
        reference = protector.working_image(img)
    else:
        from .protect.face_region import FaceRegionProtector

        protector = FaceRegionProtector(
            cfg, context=args.context, max_faces=args.max_faces, verbose=not args.quiet,
            progress=print,
        )
        result = protector(img)
        reference = img

    out = save_png(result.image, out)
    info = result.info
    if args.whole_image:
        print(f"\nlatent distance : {info['loss_start']:.4f} -> {info['loss_end']:.4f}")
        hist = info["history"]
        if cfg.w_identity > 0 and hist and "cos_id" in hist[0]:
            print(f"identity cosine : {hist[0]['cos_id']:.4f} -> {hist[-1]['cos_id']:.4f} "
                  "(VAE proxy; lower = less recognisable)")
        print(f"working size    : {info['working_size']}")
    else:
        print(f"\nfaces           : {info['faces_protected']} protected "
              f"({info['faces_detected']} detected, {info['faces_skipped']} too small)")
        if info["fallback"]:
            print(f"note            : {info['fallback']}")
        for j, reg in enumerate(info["regions"], 1):
            hist = reg["info"].get("history") or []
            ident = (f", identity {hist[0]['cos_id']:.3f} -> {hist[-1]['cos_id']:.3f}"
                     if hist and "cos_id" in hist[0] else "")
            print(f"  region {j}: box {reg['box']}, worked at {reg['info'].get('working_size')}{ident}")
        print(f"output size     : {info['output_size']}")
    print(f"L-inf           : {info['linf_255']:.2f}/255 (budget {cfg.eps_grey_levels}/255)")
    print(f"time            : {info['seconds']} s")
    print(f"saved           : {out}")

    report = metric_report(reference, result.image, device=device, with_lpips=not args.no_lpips)
    _print_report("quality vs original:", report)
    print("Post the PNG. Test it on the AI service you care about with `photoshield score`.\n")


def cmd_score(args: argparse.Namespace) -> int:
    from .score import format_rows, score_images, summary_line

    labels: dict[str, Path] = {}
    for p in map(Path, args.images):
        label = p.name if p.name not in labels else str(p)
        labels[label] = p
    baseline = None
    if args.baseline:
        b = Path(args.baseline)
        if b.name not in labels:
            labels[b.name] = b
        baseline = b.name
    try:
        rows = score_images(args.source, labels, baseline=baseline,
                            protected_source=args.protected_source)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, RuntimeError) as exc:  # models missing / unloadable
        print(f"evaluation unavailable: {exc}", file=sys.stderr)
        return 3
    print(f"\nface match to {args.source} (face match = ArcFace cosine as %; >=40% same person, <25% different; not a probability)\n")
    print(format_rows(rows))
    print(f"\n{summary_line(rows, baseline)}\n")
    return 0


def cmd_metrics(args: argparse.Namespace) -> int:
    orig = load_image(args.original)
    prot = load_image(args.protected)
    if orig.size != prot.size:
        print(
            f"error: sizes differ ({orig.size} vs {prot.size}); resize before comparing",
            file=sys.stderr,
        )
        return 2
    report = metric_report(orig, prot, device=args.device, with_lpips=not args.no_lpips)
    _print_report(f"quality: {args.original} -> {args.protected}", report)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Smoke test: add bounded random noise, then check the metric pipeline.

    This is *not* an attack. It proves three things at once: I/O round-trips,
    the L-inf budget holds, and every metric reacts in the expected direction.
    """
    cfg = ProtectConfig(eps=args.eps, size=args.size)
    img = synthetic_image(size=args.size, seed=0)
    print(f"synthetic image: {img.size[0]}x{img.size[1]}, eps={cfg.eps_grey_levels}/255")

    clean = to_tensor(img)
    gen = torch.Generator().manual_seed(cfg.seed)
    delta = (torch.rand(clean.shape, generator=gen) * 2 - 1) * cfg.eps
    # clamp both sides: delta to the budget, pixels to the legal range
    prot = (clean + delta).clamp(0, 1)
    delta = prot - clean  # the delta that was *really* applied after clamping
    assert linf(delta, torch.zeros_like(delta)) <= cfg.eps + 1e-6, "budget violated!"

    report = metric_report(clean, prot, device=args.device, with_lpips=not args.no_lpips)
    _print_report("identity check (same image, delta=0):", metric_report(clean, clean, device=args.device, with_lpips=False))
    _print_report(f"random noise control at L-inf<={cfg.eps_grey_levels}/255:", report)
    print("expected: PSNR high (>=35 dB), SSIM close to 1, LPIPS small.")
    print("if PSNR is low or L-inf > eps, something is broken - do not proceed.")
    return 0


def cmd_fetch_lpips(args: argparse.Namespace) -> int:
    from .metrics import get_lpips, lpips_distance

    print("downloading/loading LPIPS trunk (torchvision AlexNet, ~233 MB, cached once)...")
    get_lpips(device="cpu")
    img = synthetic_image(size=128, seed=0)
    d_same = lpips_distance(img, img)
    print(f"self-test: LPIPS(identical) = {d_same:.6f}  (must be 0.0)")
    return 0 if math.isclose(d_same, 0.0, abs_tol=1e-8) else 1


def cmd_check_face(args: argparse.Namespace) -> int:
    """Is this photo usable for the identity loss, and where is the face?

    Exists because "no face detected" is the most likely failure on real photos,
    and seeing the 112x112 aligned crop is the fastest way to tell a bad crop
    from a missing detection.
    """
    from .models.arcface import IdentityModel

    img = load_image(args.image)
    model = IdentityModel(device=args.device)
    faces = model.detector.detect(img)
    print(f"image : {args.image}  {img.size[0]}x{img.size[1]}")
    print(f"faces : {len(faces)}")
    for i, f in enumerate(faces):
        x, y, w, h = f["box"]
        print(f"  [{i}] box=({x:.0f},{y:.0f},{w:.0f},{h:.0f}) score={f['score']:.3f}")
    if not faces:
        print("\nnone found. The identity loss cannot run on this photo (w_identity must be 0).")
        return 1

    emb, meta = model.embed_image(img)
    box = model.crop_box(img)
    print(f"\naligned crop: 112x112, embedding dim={emb.size}")
    print(f"loss box     : {box}")
    out = Path(args.image).with_name(Path(args.image).stem + "_face112.png")
    meta["aligned"].save(out)
    print(f"saved        : {out}")
    return 0


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="photoshield", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("protect", help="protect one or more photos (files or folders)")
    r.add_argument("image", nargs="+", help="photo(s) or folder(s) of photos")
    r.add_argument("-o", "--output", help="output PNG for one input, or an output folder")
    r.add_argument("--preset", choices=("invisible", "balanced", "strong"),
                   help="invisible = 4/255; balanced = 8/255 + EOT; strong = 16/255 + EOT "
                        "(visible texture, best chance against unknown AI). Default: invisible")
    r.add_argument("--eps-255", type=int, default=None, choices=range(1, 33), metavar="{1..32}",
                   help="L-inf budget in grey levels (overrides the preset)")
    r.add_argument("--steps", type=int, default=None, help="PGD iterations (overrides the preset)")
    r.add_argument("--size", type=int, default=None,
                   help="max working side per face crop; crops up to this size are attacked at "
                        "native resolution (default 512). Smaller = faster but measured much "
                        "weaker (docs/RESULTS.md)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--device", default="auto")
    r.add_argument("--no-lpips", action="store_true", help="skip LPIPS in the report")
    r.add_argument("--w-identity", type=float, default=None,
                   help="weight of the ArcFace identity term (overrides the preset; 0 = off)")
    r.add_argument("-q", "--quiet", action="store_true", help="no per-step logging")
    r.add_argument("--id-lowpass", type=int, default=None, metavar="N",
                   help="identity term on the face downscaled to N px (default 56 from the "
                        "preset; 0 = off, the older behaviour that can overfit ArcFace)")
    r.add_argument("--eot-k", type=int, default=None, metavar="K",
                   help="EOT: average gradient over K augmented views (overrides the preset)")
    r.add_argument("--target", choices=("none", "gray", "pattern"), default="none",
                   help="latent objective: none = push away from the photo, gray/pattern = "
                        "pull toward a target image (PhotoGuard/Mist style)")
    r.add_argument("--context", type=float, default=2.0,
                   help="face crop side / face size (default 2.0)")
    r.add_argument("--max-faces", type=int, default=5, help="protect at most this many faces")
    r.add_argument("--whole-image", action="store_true",
                   help="research mode: attack the whole photo at --size and save at that size")
    r.add_argument("--domain", choices=("pixel", "dct"), default="pixel",
                   help="EXPERIMENTAL dct: optimise 8x8 YCbCr DCT coefficients (DCT-Shield idea); "
                        "not validated against editors")
    r.set_defaults(func=cmd_protect)

    s = sub.add_parser("score", help="score AI edits (Gemini, ChatGPT...) against your face")
    s.add_argument("source", help="your original photo")
    s.add_argument("images", nargs="+", help="AI results to score")
    s.add_argument("--baseline", help="the AI result of the UNPROTECTED photo (to compute the drop)")
    s.add_argument("--protected-source", help="your protected photo (checks it still matches you)")
    s.set_defaults(func=cmd_score)

    c = sub.add_parser("check-face", help="detect the face and save the 112x112 aligned crop")
    c.add_argument("image")
    c.add_argument("--device", default="cpu")
    c.set_defaults(func=cmd_check_face)

    m = sub.add_parser("metrics", help="compare original vs protected image")
    m.add_argument("original")
    m.add_argument("protected")
    m.add_argument("--device", default="cpu", help="cpu or cuda (LPIPS runs there)")
    m.add_argument("--no-lpips", action="store_true", help="skip LPIPS (no 233 MB download)")
    m.set_defaults(func=cmd_metrics)

    d = sub.add_parser("demo", help="synthetic smoke test")
    d.add_argument("--size", type=int, default=512)
    d.add_argument("--eps", type=float, default=ProtectConfig().eps)
    d.add_argument("--device", default=resolve_device("auto"))
    d.add_argument("--no-lpips", action="store_true")
    d.set_defaults(func=cmd_demo)

    f = sub.add_parser("fetch-lpips", help="pre-download the LPIPS AlexNet trunk")
    f.set_defaults(func=cmd_fetch_lpips)

    # Listed for --help only; main() dispatches them before argparse sees them.
    sub.add_parser("eval", help="Phase 5: edit original/protected/noise with a real editor (see evaluate --help)")
    sub.add_parser("ui", help="Phase 6: start the Gradio web UI (--share for a public link)")
    return p


# Passthrough commands: their own argparse lives in the module, so the flags
# documented in evaluate.py / app.py are exactly the flags accepted here.
PASSTHROUGH = {"eval": "photoshield.evaluate", "ui": "photoshield.app"}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in PASSTHROUGH:
        import importlib

        return int(importlib.import_module(PASSTHROUGH[argv[0]]).main(argv[1:]) or 0)
    args = build_parser().parse_args(argv)
    torch.manual_seed(0)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
