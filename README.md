# PhotoShield

PhotoShield adds a small, optimised pixel change to **your own** photo before
you post it. The aim is that an AI image editor ("make her a man", "give him a
beard", "oil painting") has a harder time keeping the person's identity, while
the photo you post still looks like you.

**There is no guarantee.** Measured results, including where it fails, are in
[`docs/RESULTS.md`](docs/RESULTS.md). Read them before relying on this tool.
What was checked in the code is in [`docs/AUDIT.md`](docs/AUDIT.md).

| Status | |
|---|---|
| Verified by real-model runs | protection runs on CPU; budget holds exactly; output keeps the original size; background untouched; quality numbers; InstructPix2Pix edits lose identity vs a noise control, scored with a **held-out** FaceNet the attack never saw (see RESULTS) |
| Implemented, not validated | `balanced`/`strong` with the v2 identity view, experimental DCT mode, `--target gray/pattern`, multi-face photos with real faces (unit-tested with stubs only) |
| Tested on closed services (one photo, RESULTS §2) | Gemini: protection does **not** hide the person (refuses the public figure the same way). ChatGPT: edits the protected photo; identity score pending |

## How it works

```
photo ──► detect faces (YuNet) ──► per face: crop (2× face, feathered edges)
                                       │
                PGD, sign steps, L-inf ≤ eps, repeated N times:
                  + push the SD VAE latent away from the original   (editors encode the photo with this VAE)
                  + push ArcFace identity of the VAE round-trip down (landmark-aligned face,
                    low-passed to 56 px so it cannot win by fooling ArcFace alone)
                  − penalise LPIPS (stay invisible)
                  [EOT: average over random JPEG / resize views]
                                       │
       write the change back into the full-size photo ──► protected PNG (same size)
```

No face found → whole-image latent attack without the identity term, and the
output says so.

## Install (Windows, CPU is fine)

Python 3.13 is what this was run on (3.10+ should work).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\fetch_models.py           # SD VAE (335 MB) + LPIPS AlexNet (233 MB), pinned + hashed
python scripts\fetch_models.py ip2p      # optional: InstructPix2Pix (2.7 GB) for evaluation
python scripts\fetch_models.py --verify  # re-hash everything against models.lock.json
# optional, for honest scoring with a recogniser the attack never saw (~112 MB):
pip install --no-deps facenet-pytorch==2.6.0   # --no-deps: its torch pin would downgrade torch
# then put 20180402-114759-vggface2.pt (facenet-pytorch release v2.2.9) in weights\facenet\
```

ArcFace (`weights/buffalo_l/w600k_r50.onnx`) and YuNet
(`weights/face_detection_yunet_2023mar.onnx`) live in `weights/` and are
hashed by the same script. Model revisions and SHA-256 sums are in
`models.lock.json`. Caches: `HF_HOME` (default `~/.cache/huggingface`) and
`TORCH_HOME` (default `~/.cache/torch`). After the first download, set
`$env:HF_HUB_OFFLINE="1"` so nothing contacts the internet.

## Use

```powershell
# one photo, default preset (invisible), every face at native resolution up to 512 px
python -m photoshield.cli protect me.jpg

# stronger presets
python -m photoshield.cli protect me.jpg --preset balanced
python -m photoshield.cli protect me.jpg --preset strong

# a folder (skips *_protected files), output to another folder
python -m photoshield.cli protect photos\ -o protected\

# web UI on http://127.0.0.1:7860 (Protect / Batch / Test an AI result)
python -m photoshield.app
```

The output is always a **PNG** at the original size. Do not convert it to
JPEG yourself; platforms will re-compress anyway, and that weakens the effect
(measured in RESULTS).

### Presets

| preset | max change | JPEG/resize hardening | steps | notes |
|---|---|---|---|---|
| `invisible` | 4/255 | no | 40 | default; the only preset measured against a real editor with the v2 settings |
| `balanced` | 8/255 | EOT ×2 | 50 | faint grain on close inspection; v1 was **not** stronger than `invisible` (RESULTS §1) |
| `strong` | 16/255 | EOT ×2 | 60 | visible texture; not measured against an editor |

The maximum change per pixel is asserted on the saved file; a violation is a
crash. Any flag (`--eps-255`, `--steps`, `--eot-k`, `--w-identity`) overrides
the preset. Visibility and protection numbers per preset are in RESULTS.

### CPU time

Measured on an Intel Core Ultra 7 155H, 16 GB RAM, no GPU: `invisible` on one
360×360 face takes about **12 minutes** (728 s, 4.5 GB peak RAM). EOT presets
take roughly 2× longer per step. Keep the laptop plugged in and awake: on
battery / idle, Windows throttled one run from minutes to hours.
`--size 256` is faster but measured far weaker; it is not recommended.

## Testing against Gemini / ChatGPT (manual)

PhotoShield cannot call closed services. To test one:

1. In a **new chat**, upload the **original** photo with a prompt, e.g. *"make this person a man"*. Save the result.
2. In **another new chat**, upload the **protected PNG** with **exactly the same prompt**. Save the result.
3. Score both:

```powershell
python -m photoshield.cli score me.jpg edit_original.png edit_protected.png `
    --baseline edit_original.png --protected-source me_protected.png
```

The command reports every result's **face match** (ArcFace cosine shown as a
percentage; not a probability) and one of:
*protection effective*, *protection ineffective*, *inconclusive*, *face detection
failed*, *evaluation unavailable*. A refusal or a broken edit is **not** a
success. Repeat with 3+ prompts. **What leaves your machine:** only the photos
you upload to those services yourself. Scoring runs locally.

## Evaluate against an open editor (InstructPix2Pix)

```powershell
python scripts\run_editor_eval.py --original me.png `
    --protected me_protected.png --out results\ip2p --seeds 0 1
```

Each prompt edits the original, each protected PNG and a random-noise control
with the same measured budget. Same seed, steps, guidance. Rows append to
`edits.jsonl` as they finish (resumable), `summary.md` is rebuilt each time.
Then score with the held-out recogniser (ArcFace alone overstates the effect):

```powershell
python scripts\rescore_heldout.py --original me.png --dir results\ip2p
```

## Tests

```powershell
python -m pytest -q                                   # unit + integration (stubs, no weights)
$env:PHOTOSHIELD_RUN_ARCFACE=1; $env:PHOTOSHIELD_RUN_LPIPS=1; $env:PHOTOSHIELD_RUN_VAE=1
python -m pytest -q                                   # + model-backed tests (real weights)
```

Stub tests check contracts (budget, sizes, files, errors). They are not
evidence that protection works; `scripts/run_presets.py`,
`scripts/run_robustness.py` and `scripts/run_editor_eval.py` measure that.

## Layout

```
photoshield/protect/   face_region.py (full-res, multi-face), pgd_engine.py, losses.py,
                       transforms.py (EOT), dct.py (experimental)
photoshield/models/    vae.py, arcface.py, registry.py (pinned models), facenet.py (held-out scorer)
photoshield/           cli.py, app.py, score.py, evaluate.py, metrics.py, data.py, config.py
scripts/               fetch_models.py, run_presets.py, run_robustness.py, run_editor_eval.py,
                       rescore_heldout.py, phase3_*/phase5_*
docs/                  AUDIT.md, RESULTS.md
```

`assets/samples/`, `results/`, `weights/` and `docs_private/` are gitignored.

## Limits

- One test face so far (public-domain NASA astronaut photo); no claim of generalisation.
- ArcFace is both attacked and used for scoring; use the held-out FaceNet numbers (`rescore_heldout.py`) as the evidence.
- Closed services (Gemini, ChatGPT, Midjourney) are not targeted. Gemini still recognised the person through the protection; research reports ~7-11 % success for this class of method on GPT-Image/Gemini.
- Strong re-compression, large rescaling, screenshots, printing and re-photographing weaken or remove the change.
- Research shows purification (noisy upscaling, diffusion re-generation) removes this class of protection ([Hönig et al., ICLR 2025](https://arxiv.org/abs/2406.12027)).

## Licence / use

Only process photos you own or have consent for. This is not a tool for
evading identity verification.

## Demo

[![PhotoShield demo: protect a photo, then ask Gemini to edit it (2 min, voice-over)](docs/media/demo_poster.png)](docs/media/photoshield_demo.mp4)

A 2-minute screen recording with voice-over: a fictional, AI-generated portrait
is edited by Gemini ("turn her into a man"), protected with PhotoShield, and
edited again with the same prompt in a new chat. Gemini still makes the edit
(face match 62 % → 55 %), which is the honest result against closed models; the
measured effect against open-source editors is in [`docs/RESULTS.md`](docs/RESULTS.md).
Click the image to play the video.
