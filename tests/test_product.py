"""Product-level unit/integration tests (no model weights; stubs only).

These check contracts (sizes, budgets, file handling, error paths). They are
NOT evidence that the protection works: that is measured by the scripts in
scripts/run_*.py against real models.
"""

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from photoshield.config import PRESETS, ProtectConfig, preset_config
from photoshield.data import load_image, synthetic_image, to_tensor
from photoshield.protect.face_region import FaceRegionProtector, face_crop_box, feather_mask
from photoshield.protect.losses import LatentLoss
from photoshield.protect.pgd_engine import PGDProtector


class Enc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, stride=2, padding=1), torch.nn.Tanh())

    def forward(self, x):
        return self.net(x * 2 - 1)


ENC = Enc()


class StubDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, img):
        return [{"box": b, "score": 0.9, "kps": None} for b in self.boxes]


def stub_protector(cfg, boxes, **kw):
    return FaceRegionProtector(cfg, detector=StubDetector(boxes),
                               inner_factory=lambda c: PGDProtector(c, loss_fn=LatentLoss(ENC)), **kw)


# ---------------------------------------------------------------- feathering
def test_feather_mask_is_one_inside_and_zero_at_interior_edges():
    m = feather_mask(64, 64, 8)[0, 0]
    assert float(m[32, 32]) == 1.0
    assert float(m[0, 32]) < 0.05 and float(m[32, 0]) < 0.05
    assert float(m.min()) >= 0.0 and float(m.max()) <= 1.0


def test_feather_mask_does_not_ramp_on_photo_border_sides():
    m = feather_mask(64, 64, 8, sides=(False, False, True, True))[0, 0]
    assert float(m[0, 0]) == 1.0          # left/top on the photo border: no seam, no ramp
    assert float(m[63, 63]) < 0.05        # right/bottom inside the photo: ramp


def test_feathered_region_has_no_hard_seam():
    img = synthetic_image(300)
    res = stub_protector(ProtectConfig(eps=16 / 255, steps=3, size=128, device="cpu"),
                         [(100, 100, 50, 50)])(img)
    x0, y0, x1, y1 = res.info["regions"][0]["box"]
    d = (to_tensor(res.image) - to_tensor(img)).abs()[0].amax(0)
    # the outermost ring of the crop changes far less than the centre
    assert float(d[y0, x0:x1].mean()) < 0.25 * float(d[(y0 + y1) // 2, x0:x1].mean()) + 1e-6


# ---------------------------------------------------------------- geometry edge cases
def test_partially_visible_face_at_the_border():
    box = face_crop_box((-20, 250, 60, 60), (300, 300), context=2.0)
    assert box is not None
    x0, y0, x1, y1 = box
    assert x0 == 0 and y1 <= 300 and (x1 - x0) % 8 == 0 and (y1 - y0) % 8 == 0


def test_crop_larger_than_image_shrinks_to_image():
    x0, y0, x1, y1 = face_crop_box((10, 10, 180, 180), (200, 120), context=2.0)
    assert (x0, y0) == (0, 0) and x1 <= 200 and y1 <= 120


@pytest.mark.parametrize("size", [(301, 203), (203, 301), (97, 400)])
def test_non_multiple_of_8_and_portrait_sizes_are_preserved(size):
    img = synthetic_image(400).resize(size)
    res = stub_protector(ProtectConfig(steps=2, size=128, device="cpu"), [])(img)
    assert res.image.size == size


def test_multiple_separate_faces_all_get_protected():
    img = synthetic_image(512)
    res = stub_protector(ProtectConfig(steps=2, size=128, device="cpu"),
                         [(40, 40, 60, 60), (380, 380, 60, 60)])(img)
    assert res.info["faces_protected"] == 2
    d = (to_tensor(res.image) - to_tensor(img)).abs()[0].amax(0)
    for (x0, y0, x1, y1) in (r["box"] for r in res.info["regions"]):
        assert float(d[(y0 + y1) // 2, (x0 + x1) // 2]) > 0
    assert res.info["changed_outside_regions"] == 0


def test_max_faces_limits_work():
    res = stub_protector(ProtectConfig(steps=1, size=128, device="cpu"),
                         [(10, 10, 40, 40), (200, 200, 40, 40), (100, 10, 30, 30)], max_faces=1)(
        synthetic_image(300))
    assert res.info["faces_protected"] == 1 and res.info["faces_detected"] == 3


def test_detector_failure_propagates_instead_of_silent_output():
    class Broken:
        def detect(self, img):
            raise RuntimeError("detector crashed")

    prot = FaceRegionProtector(ProtectConfig(steps=1, size=128, device="cpu"), detector=Broken(),
                               inner_factory=lambda c: PGDProtector(c, loss_fn=LatentLoss(ENC)))
    with pytest.raises(RuntimeError, match="detector crashed"):
        prot(synthetic_image(200))


def test_input_image_object_is_not_mutated():
    img = synthetic_image(200)
    before = img.tobytes()
    stub_protector(ProtectConfig(steps=2, size=128, device="cpu"), [(60, 60, 50, 50)])(img)
    assert img.tobytes() == before


# ---------------------------------------------------------------- presets / projection
@pytest.mark.parametrize("name", list(PRESETS))
def test_every_preset_respects_its_own_budget_exactly(name):
    cfg = preset_config(name, size=128, device="cpu", steps=3, eot_k=0)
    assert cfg.eps == pytest.approx(PRESETS[name]["eps"])
    img = synthetic_image(256)
    res = stub_protector(cfg, [(80, 80, 60, 60)])(img)
    k = round(cfg.eps * 255)
    diff = np.abs(np.asarray(res.image, dtype=int) - np.asarray(img, dtype=int))
    assert diff.max() <= k, f"{name}: {diff.max()} > {k} grey levels"


def test_pgd_projection_holds_with_pixels_at_0_and_1():
    img = Image.fromarray(np.where(np.indices((64, 64)).sum(0)[..., None] % 2, 255, 0)
                          .repeat(3, -1).astype(np.uint8))
    cfg = ProtectConfig(eps=8 / 255, steps=5, size=64, device="cpu")
    res = PGDProtector(cfg, loss_fn=LatentLoss(ENC))(img)
    x = to_tensor(img)
    x_adv = to_tensor(res.image)
    assert float((x_adv - x).abs().max()) <= 8 / 255 + 1e-6
    assert float(x_adv.min()) >= 0 and float(x_adv.max()) <= 1


def test_same_seed_same_output_through_face_region():
    img = synthetic_image(200)
    cfg = ProtectConfig(steps=3, size=128, device="cpu", seed=5)
    a = stub_protector(cfg, [(60, 60, 50, 50)])(img).image.tobytes()
    b = stub_protector(cfg, [(60, 60, 50, 50)])(img).image.tobytes()
    assert a == b


# ---------------------------------------------------------------- image I/O
def _save(img, path, **kw):
    img.save(path, **kw)
    return path


def test_rgba_is_loaded_as_rgb(tmp_path):
    p = _save(Image.new("RGBA", (40, 30), (10, 20, 30, 0)), tmp_path / "a.png")
    im = load_image(p)
    assert im.mode == "RGB" and im.size == (40, 30)


def test_grayscale_is_loaded_as_rgb(tmp_path):
    p = _save(Image.new("L", (40, 30), 128), tmp_path / "g.png")
    im = load_image(p)
    assert im.mode == "RGB" and im.getpixel((0, 0)) == (128, 128, 128)


def test_exif_orientation_is_applied(tmp_path):
    img = Image.new("RGB", (60, 20), (200, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW on display
    p = tmp_path / "rot.jpg"
    img.save(p, exif=exif.tobytes())
    assert load_image(p).size == (20, 60)


def test_invalid_image_file_raises_oserror(tmp_path):
    p = tmp_path / "bad.jpg"
    p.write_bytes(b"not an image")
    with pytest.raises(OSError):
        load_image(p)


# ---------------------------------------------------------------- CLI
def _fake_face_region(monkeypatch):
    """Replace the real protector in the CLI with the stub (no models)."""
    import photoshield.protect.face_region as fr

    class Fake(FaceRegionProtector):
        def __init__(self, cfg, **kw):
            kw.pop("detector", None)
            kw.pop("inner_factory", None)
            super().__init__(cfg, detector=StubDetector([(20, 20, 40, 40)]),
                             inner_factory=lambda c: PGDProtector(c, loss_fn=LatentLoss(ENC)), **kw)

    monkeypatch.setattr(fr, "FaceRegionProtector", Fake)


def test_cli_batch_continues_after_a_bad_file_and_avoids_name_collisions(tmp_path, monkeypatch):
    from photoshield.cli import main

    _fake_face_region(monkeypatch)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    synthetic_image(128).save(tmp_path / "a" / "x.png")
    synthetic_image(128).save(tmp_path / "b" / "x.png")
    (tmp_path / "b" / "broken.png").write_bytes(b"garbage")
    out = tmp_path / "out"
    rc = main(["protect", str(tmp_path / "a"), str(tmp_path / "b"), "-o", str(out),
               "--steps", "1", "--size", "64", "--no-lpips", "-q", "--device", "cpu"])
    assert rc == 1  # one failure reported
    names = sorted(p.name for p in out.glob("*.png"))
    assert names == ["x_protected.png", "x_protected_2.png"]


def test_cli_rejects_jpeg_output_name(tmp_path):
    from photoshield.cli import main

    synthetic_image(64).save(tmp_path / "x.png")
    with pytest.raises(SystemExit, match="PNG"):
        main(["protect", str(tmp_path / "x.png"), "-o", str(tmp_path / "x.jpg")])


def test_cli_refuses_to_overwrite_the_original(tmp_path, monkeypatch):
    from photoshield.cli import main

    _fake_face_region(monkeypatch)
    src = tmp_path / "x.png"
    synthetic_image(64).save(src)
    before = src.read_bytes()
    rc = main(["protect", str(src), "-o", str(src), "--steps", "1", "--size", "64", "--no-lpips", "-q"])
    assert rc == 1 and src.read_bytes() == before


def test_cli_folder_input_skips_already_protected_files(tmp_path):
    from photoshield.cli import _collect_inputs

    synthetic_image(64).save(tmp_path / "me.png")
    synthetic_image(64).save(tmp_path / "me_protected.png")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in _collect_inputs([str(tmp_path)])] == ["me.png"]


def test_cli_score_bad_baseline_and_unreadable_source(tmp_path, capsys):
    from photoshield.cli import main

    (tmp_path / "bad.png").write_bytes(b"garbage")
    synthetic_image(64).save(tmp_path / "e.png")
    rc = main(["score", str(tmp_path / "bad.png"), str(tmp_path / "e.png")])
    assert rc in (2, 3)  # 2 = bad input, 3 = models unavailable on this machine


# ---------------------------------------------------------------- scoring states
class StubModel:
    def __init__(self, table):
        self.table = table

    def embed_image(self, img):
        k = img.getpixel((0, 0))[0]
        if k not in self.table:
            raise ValueError("no face detected")
        return self.table[k], {}


def _solid(v):
    return Image.new("RGB", (8, 8), (v, 0, 0))


@pytest.mark.parametrize("base_vec, prot_vec, expected", [
    ([1.0, 0.05], [0.0, 1.0], "protection effective"),
    ([1.0, 0.05], [1.0, 0.06], "protection ineffective"),
    ([1.0, 0.05], [0.8, 0.6], "inconclusive"),          # drop but still similar
    ([0.2, 1.0], [0.0, 1.0], "inconclusive"),           # baseline already lost identity
    ([1.0, 0.05], None, "face detection failed"),
])
def test_assess_states(base_vec, prot_vec, expected):
    from photoshield.score import assess, score_images

    table = {1: np.array([1.0, 0.0]), 2: np.array(base_vec)}
    if prot_vec is not None:
        table[3] = np.array(prot_vec)
    rows = score_images(_solid(1), {"b": _solid(2), "p": _solid(3)}, baseline="b", model=StubModel(table))
    assert assess(rows, "b")[0] == expected


def test_score_unknown_baseline_label_raises():
    from photoshield.score import score_images

    with pytest.raises(ValueError, match="baseline"):
        score_images(_solid(1), {"a": _solid(1)}, baseline="zzz", model=StubModel({1: np.array([1.0])}))


def test_score_unreadable_image_raises_value_error(tmp_path):
    from photoshield.score import score_images

    bad = tmp_path / "bad.png"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError, match="cannot read"):
        score_images(bad, {}, model=StubModel({}))


def test_score_reports_best_matching_face_among_several():
    from photoshield.score import score_images

    class Det:
        def detect(self, img):
            return [{"box": (0, 0, 10, 10), "kps": "A", "score": 0.9},
                    {"box": (0, 0, 5, 5), "kps": "B", "score": 0.9}]

    class Emb:
        def embed_aligned(self, aligned):
            return aligned

    class Model:
        detector, embedder = Det(), Emb()

    import photoshield.models.arcface as af

    vecs = {"A": np.array([1.0, 0.0]), "B": np.array([0.0, 1.0])}
    orig = af.align_face
    af.align_face = lambda img, kps: vecs[kps]
    try:
        rows = score_images(_solid(1), {"e": _solid(2)}, model=Model())
    finally:
        af.align_face = orig
    edit = next(r for r in rows if r["label"] == "e")
    assert edit["n_faces"] == 2 and edit["cos_to_source"] == pytest.approx(1.0)
    assert sorted(round(f["cos"], 3) for f in edit["faces"]) == [0.0, 1.0]


# ---------------------------------------------------------------- models / registry
def test_missing_model_hint_names_the_fix():
    from photoshield.models.registry import missing_hint

    msg = missing_hint("vae")
    assert "fetch_models.py vae" in msg and "sd-vae-ft-mse" in msg


def test_missing_onnx_weights_give_a_clear_error(tmp_path):
    from photoshield.models.arcface import ArcFaceONNX, YuNetDetector

    with pytest.raises(FileNotFoundError, match="ArcFace ONNX not found"):
        ArcFaceONNX(tmp_path / "nope.onnx")
    with pytest.raises(FileNotFoundError, match="YuNet"):
        YuNetDetector(tmp_path / "nope.onnx")


def test_corrupt_onnx_weights_raise_not_hang(tmp_path):
    from photoshield.models.arcface import ArcFaceONNX

    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"\x00" * 100)
    with pytest.raises(Exception):
        ArcFaceONNX(bad)


def test_lock_file_pins_revisions_if_present():
    from photoshield.config import ROOT

    lock = ROOT / "models.lock.json"
    if not lock.exists():
        pytest.skip("models.lock.json not generated yet (run scripts/fetch_models.py)")
    data = json.loads(lock.read_text(encoding="utf-8"))
    assert len(data["vae"]["revision"]) == 40
    for meta in data["vae"]["files"].values():
        assert len(meta["sha256"]) == 64


# ---------------------------------------------------------------- experimental DCT domain
def test_block_dct_roundtrip_is_exact():
    from photoshield.protect.dct import block_dct, block_idct, delta_to_coeffs, coeffs_to_delta

    x = torch.rand(1, 3, 16, 24)
    assert torch.allclose(block_idct(block_dct(x)), x, atol=1e-5)
    full = torch.ones(8, 8)
    assert torch.allclose(coeffs_to_delta(delta_to_coeffs(x), full), x, atol=1e-5)


def test_dct_domain_pgd_respects_pixel_budget_and_moves_latent():
    cfg = ProtectConfig(eps=4 / 255, steps=6, size=64, device="cpu", domain="dct")
    img = synthetic_image(64)
    res = PGDProtector(cfg, loss_fn=LatentLoss(ENC))(img)
    assert res.info["linf"] <= 4 / 255 + 1e-6
    assert res.info["loss_end"] > res.info["loss_start"]


def test_config_rejects_unknown_domain():
    with pytest.raises(ValueError):
        ProtectConfig(domain="wavelet")


# ---------------------------------------------------------------- web UI callbacks
def test_ui_protect_without_image_raises_gradio_error():
    gr = pytest.importorskip("gradio")
    from photoshield.app import protect_image

    with pytest.raises(gr.Error):
        protect_image(None, "invisible", 256, True, 4, 40, 2, 0, False)


def test_ui_score_without_images_raises_gradio_error():
    gr = pytest.importorskip("gradio")
    from photoshield.app import score_edits

    with pytest.raises(gr.Error):
        score_edits(None, None, None)


def test_ui_builds_with_all_tabs():
    pytest.importorskip("gradio")
    from photoshield.app import build_app

    demo = build_app()
    text = json.dumps(demo.config)
    for tab in ("Protect", "Batch", "Test an AI result"):
        assert tab in text


def test_ui_output_files_are_unique_and_in_one_folder():
    from photoshield.app import _output_file

    a, b = _output_file(), _output_file()
    assert a != b and a.parent == b.parent and a.suffix == ".png"
