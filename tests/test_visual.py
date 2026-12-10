"""E1 scalar oracle, content-only ranking, and descriptor corruption guards."""

from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from processing.visual_features import unit_rows
from search.visual_retrieval import visual_distances, validate_weights
from search.retrieval import rank5
from storage.database import decode_vector, digest


def v(x, y):
    return np.array([x, y], dtype=np.float32)


def test_multi_view_cosine_scalar_oracle():
    # A side view matches only the second gallery view; full-only misses it.
    q = {
        "dino_full": v(1, 0),
        "dino_center": v(0, 1),
        "siglip_full": v(1, 0),
        "siglip_center": v(0, 1),
    }
    a = {
        "dino_full": v(-1, 0),
        "dino_center": v(0, 1),
        "siglip_full": v(-1, 0),
        "siglip_center": v(0, 1),
    }
    b = {k: x.copy() for k, x in a.items()}
    b.update(
        dino_full=v(-1, 0),
        dino_center=v(-1, 0),
        siglip_full=v(-1, 0),
        siglip_center=v(-1, 0),
    )
    settings = dict(dino_weight=0.75, multi_view=True)
    dd, ds, D, match = visual_distances(q, {"a": a, "b": b}, ["a", "b"], settings)
    np.testing.assert_allclose(dd, [0, 0.5], atol=1e-7)
    np.testing.assert_allclose(ds, [0, 0.5], atol=1e-7)
    np.testing.assert_allclose(D, [0, 0.5], atol=1e-7)
    assert match["dino"][0] == dict(query_view="center", gallery_view="center")
    full = visual_distances(
        q, {"a": a, "b": b}, ["a", "b"], dict(settings, multi_view=False)
    )[2]
    np.testing.assert_allclose(full, [1, 1], atol=1e-7)


def test_unit_norm_and_invalid_descriptors():
    np.testing.assert_allclose(unit_rows([[3, 4]]), [[0.6, 0.8]], atol=1e-7)
    for x in ([[0, 0]], [[np.nan, 1]], [[np.inf, 0]]):
        with pytest.raises(ValueError):
            unit_rows(x)
    with pytest.raises(ValueError):
        validate_weights(dict(dino_weight=1.1, color_weight=0))


def test_visual_blob_hash_dimensions_and_round_trip():
    x = unit_rows(np.arange(1, 385, dtype=np.float32))
    blob = x.astype("<f4").tobytes()
    row = dict(
        kind="dino_full",
        dimension=384,
        dtype="<f4",
        values_blob=blob,
        vector_sha256=digest(blob),
    )
    np.testing.assert_array_equal(decode_vector(row), x)
    with pytest.raises(ValueError):
        decode_vector(dict(row, dimension=768))
    with pytest.raises(ValueError):
        decode_vector(dict(row, values_blob=blob[:-4]))


def test_live_e1_scalar_oracle_and_metadata_independence():
    from storage.database import load_gallery, connect
    from search.retrieval import search
    from processing.visual_features import extract_visual

    g = load_gallery()
    if g["config"].get("family") != "visual":
        pytest.skip("E1 snapshot not published yet")
    with connect() as c:
        data = c.execute(
            "SELECT image_blob FROM image_asset WHERE image_id=%s",
            (g["rows"][0]["image_id"],),
        ).fetchone()["image_blob"]
    first = search(data, gallery=g, persist=False)
    q = extract_visual(data, g["config"])["vectors"]
    weights = first["weights"]
    oracle = []
    queries = [q]
    if g["config"]["visual"].get("query_region", {}).get("enabled", False):
        from search.visual_retrieval import white_foreground_crop

        crop, _ = white_foreground_crop(data, g["config"])
        if crop is not None:
            queries.append(extract_visual(crop, g["config"])["vectors"])
    for row in g["rows"]:
        iid = row["image_id"]
        if iid in first["excluded_ids"]:
            continue
        branches = []
        for query in queries:
            ds = []
            for name in ("dino", "siglip"):
                vv = (
                    ["full", "center"]
                    if g["config"]["visual"]["multi_view"]
                    else ["full"]
                )
                pairs = []
                for qv in vv:
                    for gv in vv:
                        x = query[name + "_" + qv].astype(float)
                        y = g["vectors"][iid][name + "_" + gv].astype(float)
                        pairs.append(
                            float(
                                np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))
                            )
                        )
                ds.append((1 - max(pairs)) / 2)
            branches.append(sum(w * d for w, d in zip(weights, ds)))
        oracle.append((min(branches), iid))
    oracle = sorted(oracle)[:5]
    assert [h["image_id"] for h in first["results"]] == [iid for _, iid in oracle]
    for h, (D, _) in zip(first["results"], oracle):
        assert h["distance_total"] == pytest.approx(D, abs=2e-7)
        assert sum(h["weighted_terms"]) == pytest.approx(D, abs=2e-7)
    for r in g["rows"]:
        r.update(folder_name="changed label", relative_path="changed filename")
    second = search(data, gallery=g, persist=False)
    assert [h["image_id"] for h in first["results"]] == [
        h["image_id"] for h in second["results"]
    ]
    assert [h["distance_total"] for h in first["results"]] == [
        h["distance_total"] for h in second["results"]
    ]
