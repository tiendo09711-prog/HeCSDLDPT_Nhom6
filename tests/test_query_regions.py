"""Region gate and coherent multi-encoder query-expansion regression checks."""

from io import BytesIO
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from processing.features import CONFIG
from search.visual_retrieval import white_foreground_crop, expanded_distances


def png(image):
    b = BytesIO()
    image.save(b, format="PNG")
    return b.getvalue()


def test_region_gate_retains_off_center_flower_and_rejects_ambiguous_background():
    im = Image.new("RGB", (400, 300), "white")
    d = ImageDraw.Draw(im)
    d.line((100, 90, 115, 285), fill="green", width=4)
    d.ellipse((70, 60, 130, 110), fill="orange")
    blob, info = white_foreground_crop(png(im), CONFIG)
    assert blob and info["accepted"]
    x0, y0, x1, y1 = info["box"]
    assert x0 <= 70 and y0 <= 60 and x1 >= 130 and y1 >= 110
    assert x1 - x0 < 200 and y1 - y0 < 200
    for color in ("white", "green", "gray"):
        raw, debug = white_foreground_crop(
            png(Image.new("RGB", (400, 300), color)), CONFIG
        )
        assert raw is None and not debug["accepted"]


def test_expansion_uses_complete_weighted_branch_and_keeps_original_ties():
    def desc(dino, siglip):
        return {
            "dino_full": np.array(dino, dtype=np.float32),
            "dino_center": np.array(dino, dtype=np.float32),
            "siglip_full": np.array(siglip, dtype=np.float32),
            "siglip_center": np.array(siglip, dtype=np.float32),
        }

    query = desc([1, 0], [-1, 0])
    roi = desc([-1, 0], [1, 0])
    gallery = {"a": desc([1, 0], [1, 0]), "b": desc([-1, 0], [1, 0])}
    settings = dict(dino_weight=0.5, multi_view=True)
    dd, ds, D, matches, wins = expanded_distances(
        query, roi, gallery, ["a", "b"], settings
    )
    # 'a' has complementary model matches; per-model minima would fabricate D=0.
    np.testing.assert_allclose(D, [0.5, 0], atol=1e-7)
    np.testing.assert_allclose(0.5 * dd + 0.5 * ds, D, atol=1e-7)
    assert list(wins) == [False, True]
    assert matches["dino"][0]["query_view"] == "full"
    assert matches["dino"][1]["query_view"] == "roi_full"


def test_committed_runtime_configuration_matches_saved_file():
    import json
    from storage.database import load_gallery

    saved = json.loads(
        (Path(__file__).resolve().parents[1] / "config.json").read_text(
            encoding="utf-8"
        )
    )
    assert load_gallery()["config"] == saved
