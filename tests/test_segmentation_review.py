"""Checks for stem/leaf preservation and processed-image/vector integrity."""

from pathlib import Path
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from processing.mask_refinement import refine_mask
from processing.visual_features import VISUAL_DIMENSIONS, unit_rows
from scripts.rebuild_segmented import read_vector_cache, write_vector_cache


def flower(background):
    image = Image.new("RGB", (100, 100), background)
    draw = ImageDraw.Draw(image)
    draw.line((50, 40, 50, 99), fill=(35, 125, 45), width=5)
    draw.ellipse((15, 62, 51, 78), fill=(35, 125, 45))
    draw.ellipse((37, 20, 63, 45), fill=(230, 60, 80))
    alpha = Image.new("L", image.size)
    ImageDraw.Draw(alpha).ellipse((37, 20, 63, 45), fill=255)
    return image, alpha


def test_white_background_repair_keeps_stem_and_attached_leaf():
    image, alpha = flower("white")
    mask, qa = refine_mask(image, alpha)
    assert mask.getpixel((50, 95)) == 255
    assert mask.getpixel((20, 70)) == 255
    assert mask.getpixel((50, 30)) == 255
    assert mask.getpixel((0, 0)) == 0
    assert qa["review_status"] == "pending_visual_review"


def test_black_background_repair_keeps_green_stem():
    image, alpha = flower("black")
    mask, _ = refine_mask(image, alpha, {"method": "black_border"})
    assert mask.getpixel((50, 95)) == 255
    assert mask.getpixel((20, 70)) == 255
    assert mask.getpixel((0, 0)) == 0


def test_low_alpha_stem_recovery_preserves_source_without_neural_inference(monkeypatch):
    from processing.interactive_segmentation import refine_parts
    from processing.mask_refinement import apply_mask

    image, alpha = flower("white")
    ImageDraw.Draw(alpha).line((50, 44, 50, 99), fill=5, width=5)

    def forbidden():
        raise AssertionError("A saved alpha correction must not run a neural model")

    monkeypatch.setattr("processing.interactive_segmentation.predictor", forbidden)
    mask, qa = refine_parts(
        image,
        alpha,
        {"boost": [{"polygon": [[0, 0], [1, 0], [1, 1], [0, 1]], "min_alpha": 4}]},
    )
    result = apply_mask(image, mask)
    assert mask.getpixel((50, 95)) == 255
    assert result.getpixel((50, 95)) == image.getpixel((50, 95))
    assert mask.getpixel((0, 0)) == 0
    assert qa["review_status"] == "pending_visual_review"


def test_background_cleanup_cannot_erase_protected_flower_core():
    from processing.interactive_segmentation import refine_parts

    image, protected = flower("white")
    candidate = Image.new("L", image.size, 255)
    mask, _ = refine_parts(
        image,
        candidate,
        {"clear": [[[0, 0], [1, 0], [1, 1], [0, 1]]]},
        protected_alpha=protected,
    )
    assert mask.getpixel((50, 30)) == 255
    assert mask.getpixel((0, 0)) == 0
    assert mask.getpixel((50, 95)) == 0


def test_color_correction_restores_green_parts_without_copying_blue_background():
    from processing.interactive_segmentation import refine_parts
    from processing.mask_refinement import apply_mask

    image, alpha = flower((20, 30, 160))
    mask, _ = refine_parts(
        image,
        alpha,
        {
            "color_add": [
                {
                    "polygon": [[0, 0.45], [1, 0.45], [1, 1], [0, 1]],
                    "lower": [30, 30, 20],
                    "upper": [90, 255, 255],
                }
            ]
        },
        protected_alpha=alpha,
    )
    assert mask.getpixel((50, 95)) == 255
    assert mask.getpixel((20, 70)) == 255
    assert mask.getpixel((5, 95)) == 0
    assert apply_mask(image, mask).getpixel((20, 70)) == image.getpixel((20, 70))


def test_vector_cache_rejects_wrong_source_and_modified_vectors(tmp_path):
    vectors = {
        kind: unit_rows(np.arange(1, dimension + 1, dtype=np.float32))
        for kind, dimension in VISUAL_DIMENSIONS.items()
    }
    path = tmp_path / "vectors.npz"
    write_vector_cache(path, "image-and-encoder-A", vectors)
    loaded = read_vector_cache(path, "image-and-encoder-A")
    for kind in vectors:
        np.testing.assert_array_equal(loaded[kind], vectors[kind])
    assert read_vector_cache(path, "changed-image-or-encoder") is None
    with np.load(path, allow_pickle=False) as a:
        payload = {k: a[k].copy() for k in a.files}
    payload["dino_full"] = payload["dino_full"][::-1].copy()
    np.savez_compressed(path, **payload)
    assert read_vector_cache(path, "image-and-encoder-A") is None
    path.write_bytes(b"broken npz")
    assert read_vector_cache(path, "image-and-encoder-A") is None


def test_prepared_images_reject_unreviewed_or_mismatched_proofs():
    from copy import deepcopy
    from processing.profiles import config_for_profile
    from storage.database import digest, dumps, libraries
    from storage.segmentation_store import (
        encoder_config,
        encoder_versions,
        validate_prepared,
    )
    from storage.visual_store import extractor_signature
    from scripts.rebuild_segmented import png_bytes

    config = config_for_profile("segmented")
    config["visual"]["background_removal"]["gallery_revision"] = "review-A"
    versions = libraries()
    vectors = {
        kind: unit_rows(np.ones(dimension, dtype=np.float32))
        for kind, dimension in VISUAL_DIMENSIONS.items()
    }
    item = dict(
        source_sha256="original-A",
        extractor_signature=extractor_signature(),
        encoder_config_sha256=digest(dumps(encoder_config(config)).encode()),
        encoder_versions=encoder_versions(versions),
        vectors=vectors,
        width=config["size"][0],
        height=config["size"][1],
        review_status="visually_accepted",
        qa=dict(
            gallery_revision="review-A",
            review_status="visually_accepted",
            vector_hashes={
                k: digest(v.astype("<f4").tobytes()) for k, v in vectors.items()
            },
        ),
    )
    for key, mode in (("foreground", "RGB"), ("mask", "L")):
        blob = png_bytes(Image.new(mode, tuple(config["size"])))
        item[key + "_blob"] = blob
        item[key + "_sha256"] = digest(blob)
    source = dict(sha256="original-A")
    assert validate_prepared(item, source, config, versions) is item
    changes = [
        ("source_sha256", "another-original"),
        ("foreground_blob", b"corrupt-PNG"),
        ("mask_blob", b"corrupt-mask"),
        ("width", 1),
        ("review_status", "pending_visual_review"),
        ("extractor_signature", "other-encoder"),
    ]
    for key, value in changes:
        bad = deepcopy(item)
        bad[key] = value
        with pytest.raises(ValueError):
            validate_prepared(bad, source, config, versions)
    bad = deepcopy(item)
    bad["vectors"]["dino_full"][0] *= -1
    with pytest.raises(ValueError, match="bằng chứng"):
        validate_prepared(bad, source, config, versions)
    bad = deepcopy(item)
    bad["qa"]["gallery_revision"] = "review-B"
    with pytest.raises(ValueError, match="bản kiểm tra"):
        validate_prepared(bad, source, config, versions)
