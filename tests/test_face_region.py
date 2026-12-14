"""Full-resolution face-region protection, presets, scoring and the EOT fix.

No model weights: the detector is a stub with fixed boxes, the per-crop
attacker is PGD on a tiny differentiable encoder.
"""

import pytest
import torch

from photoshield.config import PRESETS, ProtectConfig, preset_config
from photoshield.data import synthetic_image, to_tensor
from photoshield.protect.face_region import FaceRegionProtector, face_crop_box
from photoshield.protect.losses import LatentLoss
from photoshield.protect.pgd_engine import PGDProtector


class Enc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, stride=2, padding=1), torch.nn.Tanh())

    def forward(self, x):
        return self.net(x * 2 - 1)


class StubDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, img):
        return [{"box": b, "score": 0.9, "kps": None} for b in self.boxes]


ENC = Enc()


def make(boxes, size=128, eps=4 / 255, steps=4, **kw):
    cfg = ProtectConfig(eps=eps, steps=steps, size=size, device="cpu")
    return FaceRegionProtector(
        cfg,
        detector=StubDetector(boxes),
        inner_factory=lambda c: PGDProtector(c, loss_fn=LatentLoss(ENC)),
        **kw,
    )


# ---------------------------------------------------------------- crop geometry
def test_crop_box_is_multiple_of_8_inside_image_and_centered():
    x0, y0, x1, y1 = face_crop_box((100, 100, 50, 60), (400, 300), context=2.0)
    assert (x1 - x0) % 8 == 0 and (y1 - y0) % 8 == 0
    assert 0 <= x0 < x1 <= 400 and 0 <= y0 < y1 <= 300
    assert x1 - x0 == 120  # 60 * 2.0
    assert abs((x0 + x1) / 2 - 125) <= 4 and abs((y0 + y1) / 2 - 130) <= 4


def test_crop_box_shifts_at_the_edge_instead_of_shrinking():
    x0, y0, x1, y1 = face_crop_box((0, 0, 40, 40), (300, 300), context=2.0)
    assert (x0, y0) == (0, 0) and x1 - x0 == 80


def test_crop_box_rejects_tiny_faces():
    assert face_crop_box((10, 10, 10, 10), (300, 300), context=2.0) is None


# ---------------------------------------------------------------- full-res protector
def test_output_has_input_size_and_respects_budget():
    img = synthetic_image(300)
    res = make([(100, 100, 50, 50)])(img)
    assert res.image.size == img.size
    assert res.info["linf"] <= 4 / 255 + 0.5 / 255 + 1e-6
    assert res.info["faces_protected"] == 1


def test_only_the_face_region_changes():
    img = synthetic_image(300)
    res = make([(100, 100, 50, 50)])(img)
    x0, y0, x1, y1 = res.info["regions"][0]["box"]
    d = (to_tensor(res.image) - to_tensor(img)).abs()[0].sum(0)
    outside = d.clone()
    outside[y0:y1, x0:x1] = 0
    assert float(outside.max()) == 0.0
    assert float(d[y0:y1, x0:x1].max()) > 0


def test_small_crop_runs_at_native_resolution():
    img = synthetic_image(300)
    res = make([(100, 100, 50, 50)], size=256)(img)
    reg = res.info["regions"][0]
    x0, y0, x1, y1 = reg["box"]
    assert reg["info"]["working_size"] == f"{x1 - x0}x{y1 - y0}"


def test_large_crop_is_downscaled_and_delta_upsampled():
    img = synthetic_image(512)
    res = make([(156, 156, 200, 200)], size=128)(img)
    reg = res.info["regions"][0]
    assert reg["info"]["working_size"] == "128x128"
    x0, y0, x1, y1 = reg["box"]
    d = (to_tensor(res.image) - to_tensor(img)).abs()[0].sum(0)
    assert float(d[y0:y1, x0:x1].mean()) > 0
    assert res.image.size == (512, 512)


def test_no_face_falls_back_to_whole_image_without_identity():
    cfg = ProtectConfig(eps=4 / 255, steps=3, size=128, device="cpu", w_identity=2.0)
    seen = []

    def factory(c):
        seen.append(c.w_identity)
        return PGDProtector(c, loss_fn=LatentLoss(ENC))

    res = FaceRegionProtector(cfg, detector=StubDetector([]), inner_factory=factory)(synthetic_image(200))
    assert res.info["fallback"] and seen == [0.0]
    assert res.image.size == (200, 200)


def test_overlapping_faces_do_not_overwrite_the_larger_face():
    img = synthetic_image(300)
    prot = make([(100, 100, 60, 60), (130, 130, 40, 40)])
    res = prot(img)
    assert res.info["faces_protected"] == 2
    single = make([(100, 100, 60, 60)])(img)
    bx0, by0, bx1, by1 = single.info["regions"][0]["box"]
    a = to_tensor(res.image)[..., by0:by1, bx0:bx1]
    b = to_tensor(single.image)[..., by0:by1, bx0:bx1]
    assert torch.equal(a, b)


def test_retries_without_identity_when_crop_has_no_face():
    cfg = ProtectConfig(eps=4 / 255, steps=2, size=128, device="cpu", w_identity=2.0)
    calls = []

    def factory(c):
        calls.append(c.w_identity)
        if c.w_identity > 0:
            class Fail:
                def __call__(self, img):
                    raise ValueError("w_identity > 0 but no face was detected")
            return Fail()
        return PGDProtector(c, loss_fn=LatentLoss(ENC))

    res = FaceRegionProtector(cfg, detector=StubDetector([(100, 100, 50, 50)]), inner_factory=factory)(
        synthetic_image(300)
    )
    assert calls == [2.0, 0.0]
    assert res.info["regions"][0]["info"]["identity_dropped"] is True


# ---------------------------------------------------------------- presets
def test_presets_build_valid_configs_and_overrides_win():
    for name in PRESETS:
        cfg = preset_config(name, size=256, device="cpu")
        assert cfg.size == 256 and cfg.w_identity > 0
    assert preset_config("strong").eps == pytest.approx(16 / 255)
    assert preset_config("strong", steps=7).steps == 7
    assert preset_config("balanced", steps=None).steps == PRESETS["balanced"]["steps"]
    with pytest.raises(ValueError):
        preset_config("nope")


# ---------------------------------------------------------------- EOT fix
def test_eot_applies_the_same_augmentation_to_x_and_x_adv():
    from photoshield.protect.transforms import EOTWrapper

    pairs = []

    def loss(x, x_adv):
        pairs.append((x.detach().clone(), x_adv.detach().clone()))
        return (x_adv - x).abs().mean(), {}

    x = to_tensor(synthetic_image(64))
    EOTWrapper(loss, k=3, seed=0)(x, x.clone())
    for a, b in pairs:
        assert torch.allclose(a, b), "x and x_adv got different random augmentations"


def test_eot_with_identity_skips_the_random_crop():
    from photoshield.protect.transforms import GEOMETRY_SAFE_TRANSFORMS, random_crop_pad

    assert random_crop_pad not in GEOMETRY_SAFE_TRANSFORMS


# ---------------------------------------------------------------- scoring
class StubModel:
    """embed_image returns a fixed vector per image, keyed by its top-left pixel."""

    def __init__(self, table):
        self.table = table

    def embed_image(self, img):
        key = img.getpixel((0, 0))[0]
        if key not in self.table:
            raise ValueError("no face detected")
        return self.table[key], {}


def _solid(v):
    from PIL import Image

    return Image.new("RGB", (8, 8), (v, 0, 0))


def test_score_images_verdicts_and_drop():
    import numpy as np

    from photoshield.score import assess, score_images, summary_line

    model = StubModel({
        1: np.array([1.0, 0.0]),            # source
        2: np.array([0.9, 0.1]),            # edit of original: same person
        3: np.array([0.0, 1.0]),            # edit of protected: different
    })
    rows = score_images(_solid(1), {"orig": _solid(2), "prot": _solid(3), "none": _solid(9)},
                        baseline="orig", model=model)
    by = {r["label"]: r for r in rows}
    assert by["source (self)"]["cos_to_source"] == pytest.approx(1.0)
    assert by["orig"]["verdict"] == "same person"
    assert by["prot"]["verdict"] == "different person"
    assert by["none"]["verdict"] == "no face found" and by["none"]["drop_vs_baseline"] is None
    assert by["prot"]["drop_vs_baseline"] == pytest.approx(by["orig"]["cos_to_source"])
    assert assess(rows, "orig")[0] == "protection effective"
    assert "effective" in summary_line(rows, "orig")


def test_score_rejects_source_without_face():
    from photoshield.score import score_images

    with pytest.raises(ValueError):
        score_images(_solid(9), {"a": _solid(1)}, model=StubModel({}))


def test_match_percent_and_table_column():
    from photoshield.score import format_rows, match_percent

    assert match_percent(None) is None
    assert match_percent(-0.3) == 0
    assert match_percent(0.929) == 93
    assert match_percent(1.2) == 100
    table = format_rows([{"label": "a", "cos_to_source": 0.5, "verdict": "same person", "n_faces": 1}])
    assert "| face match |" in table and "| 50% |" in table


def test_cli_defaults_use_lowpass_identity_and_flag_overrides_it():
    from photoshield.cli import _protect_config, build_parser

    p = build_parser()
    cfg = _protect_config(p.parse_args(["protect", "x.png"]), "cpu")
    assert cfg.id_lowpass == 56 and cfg.w_identity > 0
    assert _protect_config(p.parse_args(["protect", "x.png", "--preset", "strong"]), "cpu").id_lowpass == 56
    assert _protect_config(p.parse_args(["protect", "x.png", "--id-lowpass", "0"]), "cpu").id_lowpass == 0
