"""Download (or verify) the models PhotoShield needs, reproducibly.

    python scripts/fetch_models.py               # vae + lpips (protection)
    python scripts/fetch_models.py ip2p          # InstructPix2Pix (evaluation)
    python scripts/fetch_models.py --verify      # re-hash what is on disk

Downloads are resumable (huggingface_hub resumes partial files; re-running
skips complete ones). Every file is hashed with SHA-256 and recorded in
models.lock.json together with the resolved revision, so a later
run can prove it loads the same bytes. A file whose hash changes between runs
is reported as CORRUPT and must be deleted and re-downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from photoshield.models.registry import HF_MODELS, LOCAL_WEIGHTS, MANIFEST  # noqa: E402


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}


def save_manifest(m: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")


def hash_tree(root: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            # snapshot files are symlinks/copies of blobs; hash the content
            out[p.relative_to(root).as_posix()] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    return out


def compare(old: dict, new: dict, label: str) -> int:
    bad = 0
    for name, meta in new.items():
        prev = old.get(name)
        if prev and prev["sha256"] != meta["sha256"]:
            print(f"  CORRUPT {label}/{name}: sha256 changed since it was recorded")
            bad += 1
    return bad


def fetch_hf(key: str, m: dict, verify_only: bool) -> int:
    from huggingface_hub import HfApi, snapshot_download

    spec = HF_MODELS[key]
    revision = spec.get("revision") or (m.get(key) or {}).get("revision")
    if not verify_only and revision is None:
        revision = HfApi().model_info(spec["repo"]).sha  # pin "main" to a commit now
    t0 = time.perf_counter()
    path = Path(snapshot_download(
        spec["repo"], revision=revision, allow_patterns=spec["allow"],
        local_files_only=verify_only,
    ))
    secs = time.perf_counter() - t0
    files = hash_tree(path)
    bad = compare((m.get(key) or {}).get("files", {}), files, key)
    total = sum(f["bytes"] for f in files.values())
    m[key] = {"repo": spec["repo"], "revision": path.name, "files": files, "total_bytes": total}
    print(f"{key:6s} {spec['repo']}@{path.name[:12]}  {len(files)} files, {total / 1e6:.1f} MB, "
          f"{secs:.0f}s  {'OK' if not bad else f'{bad} CORRUPT'}")
    return bad


def fetch_lpips(m: dict, verify_only: bool) -> int:
    """LPIPS = torchvision AlexNet trunk (torch hub cache) + linear heads shipped in the lpips wheel."""
    import torch

    hub = Path(torch.hub.get_dir()) / "checkpoints"
    if not verify_only:
        from torchvision.models import AlexNet_Weights, alexnet

        t0 = time.perf_counter()
        alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)  # downloads, checks torchvision's hash prefix
        print(f"lpips  alexnet trunk ready in {time.perf_counter() - t0:.0f}s")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in hub.glob("alexnet-*.pth")}
    if not files:
        print("lpips  MISSING: alexnet trunk not in", hub)
        return 1
    import lpips

    heads = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
    files["lpips_v0.1_alex.pth"] = {"bytes": heads.stat().st_size, "sha256": sha256(heads)}
    bad = compare((m.get("lpips") or {}).get("files", {}), files, "lpips")
    m["lpips"] = {"source": "torchvision AlexNet_Weights.IMAGENET1K_V1 + lpips 0.1 alex heads",
                  "files": files}
    print(f"lpips  {len(files)} files  {'OK' if not bad else f'{bad} CORRUPT'}")
    return bad


def check_local(m: dict) -> int:
    bad = 0
    out = {}
    for key, p in LOCAL_WEIGHTS.items():
        if not p.exists():
            print(f"local  MISSING {p}")
            bad += 1
            continue
        out[key] = {"file": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)}
        prev = (m.get("local") or {}).get(key)
        if prev and prev["sha256"] != out[key]["sha256"]:
            print(f"local  CORRUPT {p}")
            bad += 1
    m["local"] = out
    print(f"local  {len(out)} ONNX files hashed  {'OK' if not bad else f'{bad} problems'}")
    return bad


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("models", nargs="*", default=["vae", "lpips"],
                   help="any of: vae lpips ip2p local (default: vae lpips)")
    p.add_argument("--verify", action="store_true", help="hash what is on disk, download nothing")
    args = p.parse_args(argv)

    m = load_manifest()
    bad = check_local(m)
    for key in args.models:
        try:
            if key == "lpips":
                bad += fetch_lpips(m, args.verify)
            elif key in HF_MODELS:
                bad += fetch_hf(key, m, args.verify)
            elif key != "local":
                print(f"unknown model {key!r}")
                bad += 1
        except Exception as exc:  # report and continue with the others
            print(f"{key:6s} FAILED: {type(exc).__name__}: {exc}")
            bad += 1
        save_manifest(m)  # after every model, so an interruption keeps what finished
    print(f"manifest: {MANIFEST}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
