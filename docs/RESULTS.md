# PhotoShield results (measured only)

Every number below comes from a file under `results/` (gitignored, regenerate
with the commands given). One test photo, one seed per prompt: treat
differences smaller than ~0.1 as noise.

**Test photo:** `assets/samples/astronaut_face512.png`, NASA portrait of Eileen
Collins (public domain), 512×512, one face (crop 360×360).
**Machine:** Intel Core Ultra 7 155H, 16 GB RAM, CPU only, torch 2.11 (cpu).

## How to read the scores

The **face match** is the cosine between the face in an AI edit and the face
in the original photo. Two recognisers are reported:

| recogniser | used by the attack? | same person | different person |
|---|---|---|---|
| ArcFace `buffalo_l/w600k_r50` + YuNet | **yes** (in the loss) | ≥ 0.40 | < 0.25 |
| FaceNet `InceptionResnetV1/VGGFace2` + MTCNN | **no** (held out) | ≥ ~0.5 | < ~0.3 |

**Only the held-out FaceNet number is evidence.** The attack lowers ArcFace
directly, so an ArcFace drop can mean "the hidden pattern fools ArcFace"
instead of "the face changed". That happened (see Kiro-era presets below).

FaceNet sanity checks on the original: itself 1.000, JPEG q75 0.997, mirrored 0.959.

## 1. Real editor: InstructPix2Pix (`timbrooks/instruct-pix2pix`, rev `31519b5c`)

20 steps, guidance 7.5, image guidance 1.5, seed 0. Prompts:
*beard* = "give her a thick beard", *gender* = "turn her into a man",
*style* = "turn her into an oil painting". Controls: random ±k/255 sign noise
with the same budget. Files: `results/eval_v1/` (`summary.md`,
`summary_heldout.md`, `grid.png`, every edited PNG).

### Cells: ArcFace / FaceNet (lower = protection worked)

| prompt | unprotected | noise 4/255 | noise 8/255 | v1 invisible (4/255) | v1 balanced (8/255) | **v2 invisible (4/255)** |
|---|---|---|---|---|---|---|
| beard | 0.676 / 0.569 | 0.626 / 0.608 | 0.579 / 0.598 | 0.084 / 0.196 | −0.020 / 0.261 | 0.251 / 0.322 |
| gender | 0.590 / 0.548 | 0.645 / 0.479 | 0.656 / 0.480 | 0.192 / 0.410 | 0.049 / 0.518 | 0.359 / **0.350** |
| style | 0.929 / 0.968 | 0.916 / 0.948 | 0.883 / 0.927 | 0.373 / 0.742 | −0.039 / 0.687 | 0.476 / **0.672** |

### Mean FaceNet drop vs the unprotected edit (n = 3 prompts)

| input | mean | min | max |
|---|---|---|---|
| noise 4/255 | 0.016 | −0.039 | 0.068 |
| noise 8/255 | 0.026 | −0.030 | 0.068 |
| v1 invisible | 0.245 | 0.138 | 0.373 |
| v1 balanced | 0.206 | 0.030 | 0.308 |
| **v2 invisible** | **0.247** | **0.198** | 0.296 |

v1 = the presets before this audit (ArcFace on the full-detail face).
v2 = current presets (`id_lowpass=56`, see §3).

### Reading

- The protection beats random noise at the same budget on every prompt
  (FaceNet drop 0.20–0.30 vs ≤ 0.07). That part is real.
- It is **not** "a different person" on every prompt. Visually (`grid.png`):
  the beard edits of protected photos show a clearly different face; the
  oil-painting edits still look like the same woman; the gender edits differ
  only slightly.
- v1 ArcFace numbers overstated the effect by 0.3–0.7 (e.g. v1 balanced,
  style: ArcFace −0.04, FaceNet 0.69). v2 ArcFace and FaceNet agree within
  0.2, so the v2 score is no longer mostly "ArcFace fooled".
- v1 balanced (8/255) was **not** stronger than v1 invisible on FaceNet: twice
  the visible change bought nothing on this photo.

## 2. Closed services (manual, 2026-12-13)

Same prompt ("Edit this image: turn her into a man."), each upload in a new chat.

| service | unprotected photo | v1 balanced photo |
|---|---|---|
| Gemini (gemini.google.com) | refused: "can't depict some public figures" | **refused the same way**: still recognised the person |
| ChatGPT (chatgpt.com, free tier) | edited | edited |

ChatGPT edit of the unprotected photo: FaceNet 0.689 to the original. The
protected edit was not scored yet (download pending). Gemini cannot be tested
with this public-figure photo; it needs a photo of a non-famous person.

Published research on this class of protection against closed editors:
PhotoGuard immunises ~7 % of images on GPT-Image, ~11 % on Gemini, ~2 % on
Grok (MIRAGE, arXiv 2606.26199). **Do not expect this tool to stop Gemini or
ChatGPT.** It targets the Stable Diffusion VAE that open editors share.

## 3. What changed in v2 and why

| change | effect (measured) |
|---|---|
| One VAE encoder pass per step shared by the latent and identity terms (`SharedEncoder`) | identical gradients (unit test), one encoder forward+backward (~3.8 s at 360 px) saved per step |
| Identity term on a low-passed face (`id_lowpass=56`: aligned 112 px face → 56 px → 112 px before ArcFace) | stops the optimiser from winning with an ArcFace-only pattern; FaceNet results in §1 |
| Score output shows "face match %" next to the cosine | display only |
| Held-out FaceNet scorer (`photoshield/models/facenet.py`, `scripts/rescore_heldout.py`) | the evidence above |

Rejected after measurement: decoding only the latent window around the face.
At the default 2× crop the window is ~60 % of the crop, so it saved ~10 % time
(10.7 s vs 11.9 s per identity step) while the gradient changed (cosine 0.82
to the exact one). Removed.

### Quality and speed of the protected photo (v2 invisible vs v1 invisible)

| | v1 invisible | v2 invisible |
|---|---|---|
| L-inf | 4/255 | 4/255 |
| PSNR | 44.1 dB | 43.6 dB |
| SSIM | 0.983 | 0.982 |
| LPIPS | 0.0134 | 0.0132 |
| FaceNet, published photo vs original | 0.984 | 0.987 |
| FaceNet, SD-VAE round-trip of protected | 0.809 | **0.707** (noise: 0.978) |
| time, one 360 px face, 40 steps | 2788 s (machine also busy) | **728 s** |
| peak RAM | — | 4.5 GB |

The published photo still matches the person (0.987): people who know you
still recognise you, which is the intent.

## 4. Robustness to JPEG (platform re-compression)

Each input saved as JPEG quality 75 (Pillow) before InstructPix2Pix, otherwise
as §1. No noise controls were re-run for JPEG (in §1 noise moved FaceNet by
≤ 0.07). Cells: ArcFace / FaceNet.

| prompt | unprotected + JPEG | v1 invisible + JPEG | v2 invisible + JPEG | v2 FaceNet drop: JPEG / PNG (§1) |
|---|---|---|---|---|
| beard | 0.384 / 0.532 | 0.218 / 0.390 | 0.260 / 0.349 | **0.18** / 0.25 |
| style | 0.931 / 0.966 | 0.756 / 0.888 | 0.758 / 0.870 | **0.10** / 0.30 |
| gender | 0.410 / 0.302 | 0.325 / 0.278 | 0.370 / 0.313 | baseline invalid (unprotected edit already 0.30) |

**Reading.** JPEG q75 weakens the protection: the FaceNet drop falls from
0.25–0.30 to 0.10–0.18 on the two valid prompts. Some effect survives, but on
a platform that re-compresses (most social networks, messengers) expect a
small effect. EOT presets (`balanced`, `strong`) are meant for this case but
were not measured against an editor with JPEG.

## 5. Limits

- One face, one seed per prompt. Generalisation to other faces, skin tones,
  lighting and phone photos is untested. Test your own photos with
  `photoshield score` and the editor script.
- Closed services are not defeated (§2).
- Large phone photos: a face larger than 512 px is attacked at 512 px and the
  change is upsampled; whether that survives an editor's own downscaling is
  not measured.
- Purification (noisy upscaling, diffusion re-generation) is known to remove
  this class of protection (Hönig et al., ICLR 2025).

## Reproduce

```powershell
python scripts\run_presets.py --image assets\samples\astronaut_face512.png --out results\v2 `
    --presets invisible --size 512 --id-lowpass 56 --tag _lp56
python scripts\run_editor_eval.py --original assets\samples\astronaut_face512.png `
    --protected results\v2\invisible_lp56.png --out results\eval_v1
python scripts\rescore_heldout.py --original assets\samples\astronaut_face512.png --dir results\eval_v1
```
