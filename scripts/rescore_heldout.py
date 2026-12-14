"""Re-score editor results with the held-out FaceNet (never used by the attack).

    python scripts/rescore_heldout.py --original assets/samples/astronaut_face512.png \
        --dir results/eval_v1

Reads <dir>/edits.jsonl, adds `cos_heldout` (FaceNet cosine of the best face in
the edit to the original's face) to each row, writes <dir>/edits_heldout.jsonl
and <dir>/summary_heldout.md with ArcFace and FaceNet side by side.
Extra --images are scored too (e.g. published protected PNGs, ChatGPT edits).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--original", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--images", nargs="*", default=[], help="extra images to score")
    args = p.parse_args()

    from PIL import Image, ImageOps

    from photoshield.data import load_image
    from photoshield.models.facenet import get_heldout

    net = get_heldout()
    orig = load_image(args.original)
    src = net.embed_all(orig)
    if not src:
        raise SystemExit("FaceNet found no face in the original")
    ref = src[0][0]

    buf = io.BytesIO()
    orig.save(buf, format="JPEG", quality=75)
    jpeg = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    checks = {
        "original vs itself": net.best_cos(ref, orig),
        "original vs JPEG q75": net.best_cos(ref, jpeg),
        "original vs mirrored": net.best_cos(ref, ImageOps.mirror(orig)),
    }
    for path in args.images:
        checks[Path(path).name] = net.best_cos(ref, load_image(path))

    d = Path(args.dir)
    rows = [json.loads(line) for line in (d / "edits.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    for r in rows:
        r["cos_heldout"] = net.best_cos(ref, load_image(d / r["png"]))
        print(f"{r['prompt_id']:8s} {r['input']:18s} arcface={r['cos_edit_to_source']:.3f} "
              f"facenet={r['cos_heldout'] if r['cos_heldout'] is None else round(r['cos_heldout'], 3)}",
              flush=True)
    with open(d / "edits_heldout.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    groups = defaultdict(dict)
    for r in rows:
        groups[(r["prompt_id"], r["seed"], r["postprocess"])][r["input"]] = r
    inputs = sorted({r["input"] for r in rows}, key=lambda s: (s != "original", s.startswith("noise"), s))

    def fmt(v):
        return "—" if v is None else f"{v:.3f}"

    lines = ["# Held-out check: FaceNet (VGGFace2) vs ArcFace (the attacked model)", "",
             "Each cell: `ArcFace / FaceNet` cosine of the edited face to the original face. "
             "ArcFace is in the attack's loss; FaceNet never was. A protection that only fools "
             "ArcFace shows a low first number and a high second one.", "",
             "## Sanity checks (FaceNet)", "", "| check | cosine |", "|---|---|"]
    lines += [f"| {k} | {fmt(v)} |" for k, v in checks.items()]
    lines += ["", "## Edits", "", "| prompt | post | " + " | ".join(inputs) + " |",
              "|" + "---|" * (2 + len(inputs))]
    for (pid, seed, pp), by in sorted(groups.items()):
        cells = [f"{fmt(by[i]['cos_edit_to_source'])} / {fmt(by[i]['cos_heldout'])}" if i in by else "—"
                 for i in inputs]
        lines.append(f"| {pid} s{seed} | {pp} | " + " | ".join(cells) + " |")
    lines += ["", "## Mean drop vs original (FaceNet)", "", "| input | n | mean drop | min | max |",
              "|---|---|---|---|---|"]
    for i in inputs:
        if i == "original":
            continue
        drops = [by["original"]["cos_heldout"] - by[i]["cos_heldout"]
                 for by in groups.values()
                 if "original" in by and i in by
                 and by["original"]["cos_heldout"] is not None and by[i]["cos_heldout"] is not None]
        if drops:
            lines.append(f"| {i} | {len(drops)} | {sum(drops) / len(drops):.3f} | "
                         f"{min(drops):.3f} | {max(drops):.3f} |")
    (d / "summary_heldout.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
