"""Kiểm mặt nạ theo pixel, nhánh gốc và ranh giới hai cấu hình tiền xử lý."""

from io import BytesIO
from pathlib import Path
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import processing.background_removal as removal
import processing.visual_features as features
from processing.profiles import config_for_profile


def png(image):
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def circle_mask(image, settings):
    mask = Image.new("L", image.size)
    ImageDraw.Draw(mask).ellipse(
        (
            image.width // 4,
            image.height // 4,
            3 * image.width // 4,
            3 * image.height // 4,
        ),
        fill=255,
    )
    return mask


def fake_encoder(images, name):
    dimension = features.VISUAL_DIMENSIONS[name + "_full"]
    return features.unit_rows(np.ones((len(images), dimension), np.float32))


def test_mask_removes_background_inside_bounding_rectangle(monkeypatch):
    monkeypatch.setattr(removal, "predict_mask", circle_mask)
    image = Image.new("RGB", (100, 100), "green")
    result, mask, info = removal.remove_background(
        image, config_for_profile("segmented")["visual"]["background_removal"]
    )
    assert info["accepted"]
    assert result.getpixel((50, 50)) == (0, 128, 0)
    # Góc nằm trong hộp bao đường tròn vẫn là nền: crop chữ nhật không làm được điều này.
    assert result.getpixel((25, 25)) == (255, 255, 255)
    assert mask.getpixel((25, 25)) == 0


@pytest.mark.parametrize("level", [0, 255])
def test_degenerate_masks_preserve_original_and_report_fallback(monkeypatch, level):
    monkeypatch.setattr(
        removal,
        "predict_mask",
        lambda image, settings: Image.new("L", image.size, level),
    )
    image = Image.new("RGB", (40, 30), "red")
    result, mask, info = removal.remove_background(
        image, config_for_profile("segmented")["visual"]["background_removal"]
    )
    np.testing.assert_array_equal(result, image)
    assert not info["accepted"] and info["fallback_reason"]


def test_original_profile_never_calls_segmentation_and_keeps_both_views(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Nhánh ảnh gốc không được chạy U²-Net")

    monkeypatch.setattr(removal, "predict_mask", forbidden)
    captured = []

    def encode(images, name):
        captured.append([np.asarray(image).copy() for image in images])
        return fake_encoder(images, name)

    monkeypatch.setattr(features, "encode_images", encode)
    data = png(Image.new("RGB", (100, 100), "red"))
    expected, rgb, valid, _ = features.views(data)
    result = features.extract_visual(data, config_for_profile("original"))
    for image, actual in zip(expected, captured[0]):
        np.testing.assert_array_equal(image, actual)
    np.testing.assert_array_equal(result["rgb"], rgb)
    np.testing.assert_array_equal(result["mask"], valid)
    assert not result["metadata"]["background_removal"]["enabled"]


def test_segmentation_mask_is_distinct_from_padding_mask(monkeypatch):
    monkeypatch.setattr(removal, "predict_mask", circle_mask)
    monkeypatch.setattr(features, "encode_images", fake_encoder)
    data = png(Image.new("RGB", (100, 100), "green"))
    result = features.extract_visual(data, config_for_profile("segmented"))
    assert result["qa"]["semantic_status"] == "general_foreground_segmentation"
    assert 0 < result["mask"].sum() < result["valid"].sum() == 90000
    assert not result["alpha_mask"][:, :50].any()
    assert result["alpha_mask"][150, 200] == 255
    assert (result["rgb"][75, 125] == 255).all()
    assert set(result["vectors"]) == set(features.VISUAL_DIMENSIONS)


def test_profile_changes_do_not_mutate_original_configuration():
    original = config_for_profile("original")
    segmented = config_for_profile("segmented")
    assert original["visual"]["query_region"]["enabled"]
    assert not segmented["visual"]["query_region"]["enabled"]
    assert not original["visual"]["background_removal"]["enabled"]
    assert segmented["visual"]["background_removal"]["enabled"]
    assert "descriptor_source_snapshot" not in segmented["visual"]
    with pytest.raises(ValueError):
        config_for_profile("unknown")


def test_missing_or_changed_model_is_rejected_before_inference(tmp_path):
    with pytest.raises(ValueError, match="Thiếu"):
        removal.verify_model(tmp_path / "missing.onnx")
    file = tmp_path / "changed.onnx"
    file.write_bytes(b"changed weights")
    with pytest.raises(ValueError, match="SHA-256"):
        removal.verify_model(file)


def test_checkpoint_reuses_only_intact_vectors_and_same_image(monkeypatch, tmp_path):
    from storage import descriptor_cache

    calls = []

    def extract(data, config):
        calls.append(data)
        return dict(
            vectors={
                kind: features.unit_rows(np.ones(size, np.float32))
                for kind, size in features.VISUAL_DIMENSIONS.items()
            },
            metadata={"background_removal": {"enabled": True}},
        )

    monkeypatch.setattr(descriptor_cache, "extract_visual", extract)
    path = tmp_path / "checkpoint.npz"
    config = config_for_profile("segmented")
    first, _, cached = descriptor_cache.load_or_extract(b"image one", config, path)
    assert not cached
    second, _, cached = descriptor_cache.load_or_extract(b"image one", config, path)
    assert cached and len(calls) == 1
    for kind in first:
        np.testing.assert_array_equal(first[kind], second[kind])
    descriptor_cache.load_or_extract(b"image two", config, path)
    assert len(calls) == 2
    path.write_bytes(b"corrupted archive")
    descriptor_cache.load_or_extract(b"image two", config, path)
    assert len(calls) == 3
