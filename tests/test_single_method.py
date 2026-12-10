"""Image contracts and hand-calculation evidence for the retained method."""

from io import BytesIO
from pathlib import Path
import sys
import math
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from processing.features import prepare
from search.retrieval import rank5, search
from processing.visual_features import unit_rows
from search.visual_retrieval import explain_pair, visual_distances


def png(im):
    b = BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def test_padding_and_alpha_contract():
    rgb, mask, meta = prepare(png(Image.new("RGB", (100, 100), "red")))
    assert meta["scaled_size"] == [300, 300] and meta["offset"] == [50, 0]
    assert mask.sum() == 90000 and (rgb[mask] == [255, 0, 0]).all()
    rgb, _, _ = prepare(png(Image.new("RGBA", (10, 10), (0, 0, 0, 0))))
    assert (rgb == 255).all()
    with pytest.raises(ValueError):
        prepare(b"not an image")


def test_top5_precision_and_stable_ties():
    ids = ["f", "e", "d", "c", "b", "a"]
    d = np.array([0.2, 0.1, 0.1, 0.1, 0.10000001, 0.1])
    assert [ids[i] for i in rank5(ids, d)] == ["a", "c", "d", "e", "b"]
    for ii, dd in [(ids[:4], d[:4]), (["a"] * 6, d), (ids, np.full(6, np.nan))]:
        with pytest.raises(ValueError):
            rank5(ii, dd)


@pytest.mark.parametrize("mode", ["B0", "C2", "M1", "anything"])
def test_removed_methods_are_rejected_before_io(mode):
    with pytest.raises(ValueError):
        search(b"not read", mode, gallery={})


def test_hand_calculation_accounts_for_every_coordinate():
    rng = np.random.default_rng(20261203)
    q = {}
    g = {}
    for name, dim in [("dino", 384), ("siglip", 768)]:
        for view in ("full", "center"):
            q[name + "_" + view] = unit_rows(rng.normal(size=dim))
            g[name + "_" + view] = unit_rows(rng.normal(size=dim))
    dd, ds, total, matches = visual_distances(
        q, {"a": g}, ["a"], dict(dino_weight=0.5, multi_view=True)
    )
    match = {k: v[0] for k, v in matches.items()}
    e = explain_pair(q, g, match)
    for name, d in [("dino", dd[0]), ("siglip", ds[0])]:
        m = e[name]
        dot = m["dot_product"]
        assert sum(t["product"] for t in m["first_terms"]) + m[
            "remaining_sum"
        ] == pytest.approx(dot, abs=1e-14)
        assert math.fsum(b["sum"] for b in m["blocks"]) == pytest.approx(dot, abs=1e-14)
        assert (1 - dot) / 2 == pytest.approx(d, abs=1e-14)
        assert m["query_squared_norm"] == pytest.approx(1, abs=3e-7)
    assert total[0] == pytest.approx(0.5 * dd[0] + 0.5 * ds[0], abs=1e-14)
