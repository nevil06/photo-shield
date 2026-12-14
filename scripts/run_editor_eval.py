"""Phase 7 experiment: real InstructPix2Pix edits of original vs protected vs noise.

    python scripts/run_editor_eval.py --original assets/samples/astronaut_face512.png \
        --protected results/product/presets/{invisible,balanced,strong}.png \
        --out results/product/ip2p

The editor loads once. Every (prompt, seed, postprocess, input) edit is
appended to <out>/edits.jsonl as soon as it finishes, so the run can be
stopped and resumed; finished keys are skipped. `summary.md` is rebuilt from
the JSONL at the end (or with --summarize-only).

Inputs per condition:
    original            the unprotected photo (baseline)
    <preset>            each protected PNG
    noise_<k>           random +-k/255 sign noise, k = that PNG's measured L-inf

All use the same prompt, seed, steps, guidance and image guidance. A row is
only interpretable when the original's edit still matches the source face
(baseline_valid: cos >= 0.5, the rule from evaluate.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_PROMPTS = {
    "style": "turn her into an oil painting",
    "gender": "turn her into a man",
    "feature": "give her a thick beard",
}


def key(r: dict) -> str:
    return f"{r['prompt_id']}|{r['seed']}|{r['postprocess']}|{r['input']}"


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(rows: list[dict], out: Path) -> None:
    from collections import defaultdict

    groups = defaultdict(dict)
    for r in rows:
        groups[(r["prompt_id"], r["seed"], r["postprocess"])][r["input"]] = r
    inputs = sorted({r["input"] for r in rows}, key=lambda s: (s != "original", s.startswith("noise"), s))
    lines = [
        "# InstructPix2Pix: ArcFace cosine of the edited face to the source face",
        "",
        "Lower for a protected input than for `original` = the protection reduced identity "
        "preservation. A drop only counts if the matching `noise_k` control drops much less. "
        "`—` = no face detected in the edit (reported, not scored as success).",
        "",
        "| prompt | seed | post | baseline valid | " + " | ".join(inputs) + " |",
        "|" + "---|" * (4 + len(inputs)),
    ]
    for (pid, seed, pp), by in sorted(groups.items()):
        base = by.get("original", {}).get("cos_edit_to_source")
        valid = "yes" if (base is not None and base >= 0.5) else "NO"
        cells = []
        for i in inputs:
            c = by.get(i, {}).get("cos_edit_to_source")
            cells.append("—" if c is None else f"{c:.3f}")
        lines.append(f"| {pid} | {seed} | {pp} | {valid} | " + " | ".join(cells) + " |")
    # mean drop per input over valid groups
    lines += ["", "## Mean drop vs original (valid groups only, faces found in both)", "",
              "| input | n | mean drop | min | max |", "|---|---|---|---|---|"]
    for i in inputs:
        if i == "original":
            continue
        drops = []
        for (pid, seed, pp), by in groups.items():
            b = by.get("original", {}).get("cos_edit_to_source")
            c = by.get(i, {}).get("cos_edit_to_source")
            if b is not None and b >= 0.5 and c is not None:
                drops.append(b - c)
        if drops:
            lines.append(f"| {i} | {len(drops)} | {sum(drops) / len(drops):.3f} | {min(drops):.3f} | {max(drops):.3f} |")
        else:
            lines.append(f"| {i} | 0 | — | — | — |")
    nf = [key(r) for r in rows if r["cos_edit_to_source"] is None]
    lines += ["", f"Edits with no detectable face: {len(nf)}" + (": " + ", ".join(nf) if nf else "")]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--original", required=True)
    p.add_argument("--protected", nargs="+", required=True, help="protected PNGs (label = file stem)")
    p.add_argument("--out", default="results/product/ip2p")
    p.add_argument("--prompts", nargs="+", default=list(DEFAULT_PROMPTS), help="ids from DEFAULT_PROMPTS")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--postprocess", nargs="+", default=["none"])
    p.add_argument("--no-noise", action="store_true")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--image-guidance", type=float, default=1.5)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--only", nargs="+", help="run only these input labels (e.g. original)")
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jl = out / "edits.jsonl"
    rows = load_rows(jl)
    if args.summarize_only:
        summarize(rows, out)
        return 0

    import torch

    from photoshield.data import load_image, save_png
    from photoshield.evaluate import (MODEL_IDS, face_embedding, load_editor, measured_eps,
                                      postprocess, run_edit, sign_noise)
    from photoshield.metrics import lpips_distance
    from photoshield.models.arcface import cosine, get_identity_model
    from photoshield.models.registry import pinned_revision

    torch.set_num_threads(args.threads)
    original = load_image(args.original)
    inputs = {"original": original}
    for path in args.protected:
        img = load_image(path)
        if img.size != original.size:
            raise SystemExit(f"{path}: size {img.size} != original {original.size}")
        label = Path(path).stem
        inputs[label] = img
        if not args.no_noise:
            k = round(measured_eps(original, img) * 255)
            inputs.setdefault(f"noise_{k}", sign_noise(original, k / 255, seed=0))

    ref = get_identity_model("cpu", torch_embedder=False)
    src = face_embedding(ref, original)
    if src is None:
        raise SystemExit("no face detected in the original")

    done = {key(r) for r in rows}
    todo = [(pid, seed, pp, label) for seed in args.seeds for pp in args.postprocess
            for pid in args.prompts for label in inputs
            if f"{pid}|{seed}|{pp}|{label}" not in done
            and (not args.only or label in args.only)]
    print(f"{len(done)} edits done, {len(todo)} to run", flush=True)
    if not todo:
        summarize(rows, out)
        return 0

    t0 = time.perf_counter()
    pipe = load_editor("ip2p", "cpu")
    load_s = time.perf_counter() - t0
    print(f"editor loaded in {load_s:.0f}s", flush=True)
    meta = {"model_id": MODEL_IDS["ip2p"], "revision": pinned_revision("ip2p"), "steps": args.steps,
            "guidance": args.guidance, "image_guidance": args.image_guidance, "load_seconds": round(load_s, 1)}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    edit_cache: dict[tuple, object] = {}
    for n, (pid, seed, pp, label) in enumerate(todo, 1):
        x = postprocess(inputs[label], pp)
        t = time.perf_counter()
        edited = run_edit(pipe, "ip2p", x, DEFAULT_PROMPTS[pid], args.steps, seed, 0.5,
                          args.guidance, args.image_guidance)
        sec = time.perf_counter() - t
        png = save_png(edited, out / f"{pid}_s{seed}_{pp}_{label}.png")
        emb = face_embedding(ref, edited)
        edit_cache[(pid, seed, pp, label)] = edited
        orig_edit = edit_cache.get((pid, seed, pp, "original"))
        if orig_edit is None and (out / f"{pid}_s{seed}_{pp}_original.png").exists():
            orig_edit = load_image(out / f"{pid}_s{seed}_{pp}_original.png")
        row = {
            "prompt_id": pid, "prompt": DEFAULT_PROMPTS[pid], "seed": seed, "postprocess": pp,
            "input": label, "cos_edit_to_source": cosine(src, emb) if emb is not None else None,
            "face_found": emb is not None,
            "lpips_vs_original_edit": (lpips_distance(orig_edit, edited)
                                       if (orig_edit is not None and label != "original") else None),
            "seconds": round(sec, 1), "png": png.name, **meta,
        }
        with open(jl, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        rows.append(row)
        c = row["cos_edit_to_source"]
        print(f"[{n}/{len(todo)}] {pid:7s} s{seed} {pp:8s} {label:10s} "
              f"cos={'—' if c is None else f'{c:.3f}'} {sec:.0f}s", flush=True)
        summarize(rows, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
