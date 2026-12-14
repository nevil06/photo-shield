# PhotoShield audit (branch `hardening`)

Scope: every tracked file under `photoshield/`, `tests/`, `scripts/`,
`notebooks/`, `README.md`, `MANUAL_RUN.md`, `requirements.txt`, plus the
uncommitted work saved in commit `12c896e` before this audit started.
Experimental numbers are in `docs/RESULTS.md`; nothing here is a measurement
unless it cites one.

## Module map

```
cli.py ─┬─ protect ── FaceRegionProtector (protect/face_region.py)
        │                └─ per face: PGDProtector (protect/pgd_engine.py)
        │                     ├─ CombinedLoss (protect/losses.py)
        │                     │   ├─ LatentLoss   → SDVAE.encode (models/vae.py)
        │                     │   ├─ LPIPSTerm    → metrics.get_lpips
        │                     │   └─ IdentityLoss → VAE round-trip → align_crop → TorchArcFace (models/arcface.py)
        │                     ├─ EOTWrapper (protect/transforms.py), optional
        │                     └─ DCT parametrisation (protect/dct.py), experimental
        ├─ score ──── score.py → ArcFaceONNX + YuNet (models/arcface.py)
        ├─ eval ───── evaluate.py → diffusers InstructPix2Pix / SD img2img
        └─ ui ─────── app.py (Gradio; same code paths)
models/registry.py + scripts/fetch_models.py → models.lock.json (pinned revisions, SHA-256)
```

## A. Existing functionality (works, verified by tests or runs)

- EXIF-safe loading, metadata-free PNG saving, PSNR/SSIM/LPIPS (`data.py`, `metrics.py`).
- Sign-PGD with L-inf projection and a hard budget assertion (`pgd_engine.py`).
- Latent (untargeted/targeted), LPIPS and landmark-aligned ArcFace identity terms (`losses.py`).
- Differentiable JPEG/resize/crop/blur and EOT (`transforms.py`).
- Full-resolution, multi-face protection with fallback (`face_region.py`, new).
- Presets, batch CLI, scoring of external edits (`config.py`, `cli.py`, `score.py`, new).
- Real-editor harness (`evaluate.py`, `scripts/run_editor_eval.py`).

## B. Incomplete functionality

- Alpha channels are dropped (RGBA → RGB); the output has no transparency.
- The UI shows progress only as toasts (`gr.Info`), with no per-step bar.
- `--target gray/pattern` was never evaluated against an editor.
- SD img2img evaluation: the baseline is invalid on the test photo
  (cos 0.42 at strength 0.3, `results/phase5/baseline/baseline.json`), so img2img is not used.
- Notebook (`notebooks/colab_run.ipynb`) predates Phases 3-6 and the new CLI.

## C. Mathematical / algorithmic weaknesses

1. **EOT applied different random transforms to x and x_adv** (fixed). The
   LPIPS term compared aug₁(x) with aug₂(x_adv), so it penalised the
   augmentation, not the perturbation. `EOTWrapper` now replays the generator
   state. Test: `test_eot_applies_the_same_augmentation_to_x_and_x_adv`.
2. **Random crop under the identity term** (fixed). The identity loss samples
   the face through a fixed landmark-aligned theta; a random crop moves the
   face off those landmarks. With `w_identity > 0`, EOT now uses JPEG + resize only.
3. **Hard-edged face crops** (fixed). The perturbation stopped at a square
   boundary; at 8-16/255 that is a visible seam. A cosine feather (8 % of the
   crop side) ramps it to zero on interior edges only.
4. **Budget check after uint8 rounding** was loosened to eps + 0.5/255 in the
   first face-region version. Original pixels are k/255 and |δ| ≤ eps = n/255,
   so the rounded result is within n levels; the check is now exact (`eps + 1e-6`).
5. **Single surrogate.** Every gradient comes from one VAE
   (`stabilityai/sd-vae-ft-mse`) and one ArcFace (`w600k_r50`). InstructPix2Pix
   uses its own VAE (SD 1.5 lineage, close to but not identical with ft-mse),
   and the identity score used for evaluation is the same ArcFace that is
   attacked. A low ArcFace score therefore overstates protection; held-out
   recognisers were not available (buffalo_s not downloaded).
6. **VAE reconstruction is not editing.** Instruction editors condition the
   UNet on the VAE latent of the input image; the latent attack targets that
   conditioning, but the UNet and text guidance can still restore identity.
   Only the real-editor test can show the effect.
7. **Downscaled working size.** At `size=256` a 360-px face crop is attacked at
   256 px and the perturbation is bilinearly upsampled. Upsampling low-passes
   it, and the attacked VAE never saw that upsampled version (see
   "Protective Perturbations Must Survive the Resize", arXiv 2610.07464).
   Measured in `docs/RESULTS.md` (size 256 vs native).
8. **`alpha = 2.5·eps/steps` was never tuned** (D15 in the old decision log).
9. **LPIPS can be gamed.** LPIPS (AlexNet) is also in the loss, so the
   optimiser lowers exactly the metric that is then reported. PSNR, SSIM, the
   ×20 perturbation image and the 100 % face crops are reported next to it for
   that reason.

## D. Model compatibility

- `huggingface_hub` must stay `<2` for diffusers 0.42 / transformers 5 (pinned).
- Python 3.13.5 in use; README says 3.10 recommended. Everything ran on 3.13.
- The HF cache was deleted between sessions. Revisions are now pinned in
  `models.lock.json`: VAE `31f26fde…`, InstructPix2Pix `31519b5c…`, and AlexNet
  `alexnet-owt-7be5be79.pth` (hash-prefixed by torchvision), with SHA-256 for every file.
- `onnx2torch` conversion of ArcFace needed a Windows temp-file workaround (kept).

## E. CPU memory and performance

- VAE gradient checkpointing keeps a 512-px encode+decode backward at ~6 GB (old measurement).
- Face crops at 256 px peak at ~3.6 GB RSS (measured, dry run).
- The torch ArcFace was rebuilt per face/image (fixed: `get_identity_model` cache).
- The differentiable JPEG loops in Python over batch × channel; at k=2 EOT it
  is small next to the VAE cost, but it is not vectorised.
- No thread setting existed; scripts set `torch.set_num_threads(16)` on the
  22-thread Core Ultra 7 155H.

## F. Image quality

- Hard crop seams (fixed by feathering, C3).
- Strong (16/255) is expected to be visible; measured in RESULTS.
- Whole-image fallback changes the background; the face mode changes only the
  face crops (measured: `background_changed_px`).

## G. Security and privacy

- Web UI loaded Google Fonts (third-party request while handling photos) → removed.
- Gradio analytics → disabled (`GRADIO_ANALYTICS_ENABLED=False`).
- UI temp files: one `mkdtemp` per run, never deleted → now one folder in
  %TEMP%/photoshield_ui, files older than 1 h removed on each request.
- `--share` exposed an unauthenticated public URL with a short help text → explicit warning;
  default binds 127.0.0.1.
- CLI could overwrite the original with `-o <same path>` → refused.
- Two inputs named `x.jpg` in different folders overwrote each other → suffixed `_2`.
- `-o out.jpg` wrote PNG bytes under a JPEG name → refused.
- Model downloads: official HF repos, pinned revisions, SHA-256 recorded and re-checked.
- No face embeddings or image contents are logged. Scoring is local.
- What leaves the machine: model downloads only (HF Hub, download.pytorch.org);
  during Gemini/ChatGPT testing, the photos the user uploads to those services.

## H. Missing tests (added in `tests/test_product.py`)

Feathering, border/partial faces, non-multiple-of-8 and portrait sizes,
multiple faces, max-faces, detector failure, input immutability, per-preset
budget, projection at 0/1 pixels, determinism, RGBA/grayscale/EXIF,
invalid files, CLI batch with a broken file and name collisions, JPEG output
refusal, overwrite refusal, folder filtering, score states, multi-face score
matching, bad baseline, unreadable images, missing/corrupt weights, lock file,
UI callbacks, UI build, DCT round-trip and budget.

## I. Implemented but not validated before this audit

- Full-resolution face mode, presets, EOT, `--target`, scoring, UI tabs: no
  real-model measurement existed. Status after this audit is in `docs/RESULTS.md`.
