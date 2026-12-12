"""Score AI edits you made yourself (Gemini, ChatGPT, any app) against your face.

This is the only way to measure closed services: we cannot call them from
here, so you upload the photos, save what they return, and this module tells
you how much the face in each result still matches yours.

Protocol (the same prompt for both, in a fresh chat each time):

    1. upload the ORIGINAL photo   -> save the result as edit_original.png
    2. upload the PROTECTED photo  -> save the result as edit_protected.png
    3. python -m photoshield.cli score me.jpg edit_original.png edit_protected.png \
           --baseline edit_original.png

Reading the numbers (ArcFace w600k_r50 cosine to your face):

    >= 0.40   same person to face recognition
    0.25-0.40 borderline
    <  0.25   a different person to face recognition

The protection worked on that service only if the edit of the original is
"same person" AND the edit of the protected photo is clearly lower. One
prompt and one try is an anecdote: repeat with 3+ prompts before trusting it.
Face recognition is a proxy for "looks like you"; also look at the images.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from .data import load_image

SAME_THRESHOLD = 0.40
DIFFERENT_THRESHOLD = 0.25


def verdict(cos: float | None) -> str:
    if cos is None:
        return "no face found"
    if cos >= SAME_THRESHOLD:
        return "same person"
    if cos >= DIFFERENT_THRESHOLD:
        return "borderline"
    return "different person"


def score_images(
    source: Image.Image | str | Path,
    images: dict[str, Image.Image | str | Path],
    baseline: str | None = None,
    model=None,
) -> list[dict]:
    """Cosine of the largest face in each image to the largest face in `source`.

    `images` maps a label to an image or path. `baseline` is one of those labels
    (normally the edit of the unprotected photo); every row then also gets
    `drop_vs_baseline` = cos(baseline) - cos(row).
    Raises ValueError when the source has no detectable face.
    """
    from .models.arcface import cosine, get_identity_model

    model = model or get_identity_model(device="cpu", torch_embedder=False)

    def _img(v):
        return v if isinstance(v, Image.Image) else load_image(v)

    try:
        src, _ = model.embed_image(_img(source))
    except ValueError as exc:
        raise ValueError("no face detected in the source photo; use a clear, front-facing photo") from exc

    rows = []
    for label, im in images.items():
        try:
            emb, _ = model.embed_image(_img(im))
            cos = cosine(src, emb)
        except ValueError:
            cos = None
        rows.append({"label": label, "cos_to_source": cos, "verdict": verdict(cos)})

    if baseline is not None:
        if baseline not in images:
            raise ValueError(f"baseline {baseline!r} is not one of the scored images")
        base = next(r["cos_to_source"] for r in rows if r["label"] == baseline)
        for r in rows:
            c = r["cos_to_source"]
            r["drop_vs_baseline"] = (base - c) if (base is not None and c is not None) else None
    return rows


def summary_line(rows: list[dict], baseline: str | None) -> str:
    """One plain sentence on whether the protection made a difference."""
    if baseline is None:
        return ""
    base = next((r for r in rows if r["label"] == baseline), None)
    others = [r for r in rows if r["label"] != baseline and r.get("cos_to_source") is not None]
    if base is None or base["cos_to_source"] is None:
        return "The baseline edit has no detectable face, so there is nothing to compare against."
    if base["cos_to_source"] < SAME_THRESHOLD:
        return (
            f"The edit of the unprotected photo already scores {base['cos_to_source']:.2f} "
            "(not 'same person'), so this prompt changes the face anyway. Use a gentler prompt."
        )
    if not others:
        return "No other image has a detectable face."
    best = min(others, key=lambda r: r["cos_to_source"])
    drop = base["cos_to_source"] - best["cos_to_source"]
    if best["cos_to_source"] < DIFFERENT_THRESHOLD:
        return f"'{best['label']}' reads as a different person (drop {drop:.2f}). The protection worked on this try."
    if drop >= 0.15:
        return f"'{best['label']}' is less similar (drop {drop:.2f}) but still not a different person."
    return f"No meaningful drop (best {drop:.2f}). The protection did not work on this try."


def format_rows(rows: list[dict]) -> str:
    has_drop = any("drop_vs_baseline" in r for r in rows)
    cols = ["label", "cos_to_source", "verdict"] + (["drop_vs_baseline"] if has_drop else [])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append("—" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
