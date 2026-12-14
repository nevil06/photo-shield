"""Score AI edits you made yourself (Gemini, ChatGPT, any app) against your face.

We cannot call closed services from here, so you upload the photos, save what
they return, and this module measures how much the face in each result still
matches yours. Nothing in this module sends anything over the network.

Protocol (the same prompt for both, each in a fresh chat):

    1. upload the ORIGINAL photo   -> save the result as edit_original.png
    2. upload the PROTECTED photo  -> save the result as edit_protected.png
    3. python -m photoshield.cli score me.jpg edit_original.png edit_protected.png \
           --baseline edit_original.png --protected-source me_protected.png

Rows reported:
    source (self)        cos(source, source); must be 1.0, a sanity check
    protected source     cos(source, protected photo); should stay high
    each AI result       cos(source, best-matching face in that result)

Multiple faces: every face in a result is embedded; the one closest to the
source is the match (another person in the picture is not "you, changed").
All per-face numbers are kept in `faces`.

Assessment (never a bare yes/no):
    evaluation unavailable  models missing / unreadable image
    face detection failed   no face in the source, the baseline or the protected edit
    inconclusive            baseline edit already does not match you, or a small drop
    protection ineffective  protected edit matches you about as well as the baseline
    protection effective    baseline matches you, protected edit clearly does not

ArcFace cosine is ONE proxy for "looks like you". Thresholds below are for
buffalo_l w600k_r50; they are not a universal identity test. Look at the images,
and repeat with several prompts before trusting one result.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .data import load_image

SAME_THRESHOLD = 0.40       # >= : same person to this face model
DIFFERENT_THRESHOLD = 0.25  # <  : a different person to this face model
MIN_EFFECTIVE_DROP = 0.15   # baseline - protected needed for "effective"
MAX_INEFFECTIVE_DROP = 0.05 # below this the protection made no measurable difference

STATES = (
    "protection effective",
    "protection ineffective",
    "inconclusive",
    "face detection failed",
    "evaluation unavailable",
)


def match_percent(cos: float | None) -> int | None:
    """ArcFace cosine shown as a 0-100 "face match" for people, not statisticians.

    Negative cosines (the face model sees an unrelated face) are shown as 0 %.
    This is a rescaled similarity, NOT a probability that it is you: two photos
    of the same person typically score 40-90 %, strangers 0-25 %.
    """
    if cos is None:
        return None
    return int(round(max(0.0, min(1.0, cos)) * 100))


def verdict(cos: float | None) -> str:
    if cos is None:
        return "no face found"
    if cos >= SAME_THRESHOLD:
        return "same person"
    if cos >= DIFFERENT_THRESHOLD:
        return "borderline"
    return "different person"


def _open(v) -> Image.Image:
    if isinstance(v, Image.Image):
        return v.convert("RGB")
    try:
        return load_image(v)
    except (FileNotFoundError, UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"cannot read image {v}: {exc}") from exc


def _embed_all(model, img: Image.Image) -> list[tuple]:
    """[(embedding, box, det_score)] for every detected face, largest first."""
    from .models.arcface import align_face

    det = getattr(model, "detector", None)
    if det is None:  # minimal model (tests): one face via embed_image
        try:
            emb, meta = model.embed_image(img)
        except ValueError:
            return []
        return [(emb, meta.get("box"), meta.get("score"))]
    faces = sorted(det.detect(img), key=lambda f: f["box"][2] * f["box"][3], reverse=True)
    out = []
    for f in faces:
        emb = model.embedder.embed_aligned(align_face(img, f["kps"]))
        out.append((emb, tuple(round(v, 1) for v in f["box"]), f["score"]))
    return out


def score_images(
    source: Image.Image | str | Path,
    images: dict[str, Image.Image | str | Path],
    baseline: str | None = None,
    protected_source: Image.Image | str | Path | None = None,
    model=None,
) -> list[dict]:
    """One row per image: best-matching face cosine to the source face.

    Raises ValueError when the source cannot be read or has no face, when the
    baseline label is not among `images`, or when an image cannot be read.
    """
    from .models.arcface import cosine, get_identity_model

    if baseline is not None and baseline not in images:
        raise ValueError(f"baseline {baseline!r} is not one of the scored images")
    model = model or get_identity_model(device="cpu", torch_embedder=False)

    src_img = _open(source)
    src_faces = _embed_all(model, src_img)
    if not src_faces:
        raise ValueError("no face detected in the source photo; use a clear, front-facing photo")
    src = src_faces[0][0]  # the largest face is "you"

    def row(label: str, img: Image.Image, kind: str) -> dict:
        faces = _embed_all(model, img)
        per = [{"box": b, "det_score": s, "cos": cosine(src, e)} for e, b, s in faces]
        best = max((p["cos"] for p in per), default=None)
        return {"label": label, "kind": kind, "cos_to_source": best,
                "verdict": verdict(best), "n_faces": len(per), "faces": per}

    rows = [{"label": "source (self)", "kind": "check", "cos_to_source": cosine(src, src),
             "verdict": "same person", "n_faces": len(src_faces), "faces": []}]
    if protected_source is not None:
        rows.append(row("protected source", _open(protected_source), "check"))
    for label, im in images.items():
        rows.append(row(label, _open(im), "baseline" if label == baseline else "edit"))

    if baseline is not None:
        base = next(r["cos_to_source"] for r in rows if r["label"] == baseline)
        for r in rows:
            if r["kind"] == "check":
                continue
            c = r["cos_to_source"]
            r["drop_vs_baseline"] = (base - c) if (base is not None and c is not None) else None
    return rows


def assess(rows: list[dict], baseline: str | None) -> tuple[str, str]:
    """(state, one-sentence reason) for the edits compared against the baseline."""
    edits = [r for r in rows if r["kind"] == "edit"]
    if baseline is None:
        return "inconclusive", "No baseline (AI edit of the unprotected photo) was given, so there is nothing to compare against."
    base = next((r for r in rows if r["label"] == baseline), None)
    if base is None or base["cos_to_source"] is None:
        return "face detection failed", "No face was found in the baseline edit."
    if not edits:
        return "inconclusive", "Only the baseline was given; add the AI edit of the protected photo."
    if all(r["cos_to_source"] is None for r in edits):
        return ("face detection failed",
                "No face was found in the protected edit. That can mean the edit was disrupted, "
                "but also an unrelated failure; look at the image.")
    if base["cos_to_source"] < SAME_THRESHOLD:
        return ("inconclusive",
                f"The edit of the unprotected photo already scores {base['cos_to_source']:.2f} "
                "(not 'same person'), so this prompt changes the face anyway. Use a gentler prompt.")
    scored = [r for r in edits if r["cos_to_source"] is not None]
    best = min(scored, key=lambda r: r["cos_to_source"])
    drop = base["cos_to_source"] - best["cos_to_source"]
    if best["cos_to_source"] < DIFFERENT_THRESHOLD and drop >= MIN_EFFECTIVE_DROP:
        return ("protection effective",
                f"'{best['label']}' no longer matches your face ({best['cos_to_source']:.2f}, "
                f"drop {drop:.2f}) while the unprotected edit does ({base['cos_to_source']:.2f}). "
                "One try is an anecdote; repeat with other prompts.")
    if drop <= MAX_INEFFECTIVE_DROP:
        return ("protection ineffective",
                f"The protected edit matches your face as well as the unprotected one (drop {drop:.2f}).")
    return ("inconclusive",
            f"'{best['label']}' is less similar (drop {drop:.2f}, cos {best['cos_to_source']:.2f}) "
            "but still not clearly a different person.")


def summary_line(rows: list[dict], baseline: str | None) -> str:
    state, reason = assess(rows, baseline)
    return f"Assessment: {state}. {reason}"


def format_rows(rows: list[dict]) -> str:
    has_drop = any("drop_vs_baseline" in r for r in rows)
    cols = ["label", "face match", "cos_to_source", "verdict", "n_faces"] + (
        ["drop_vs_baseline"] if has_drop else [])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            if c == "face match":
                m = match_percent(r.get("cos_to_source"))
                cells.append("—" if m is None else f"{m}%")
                continue
            v = r.get(c)
            cells.append("—" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
