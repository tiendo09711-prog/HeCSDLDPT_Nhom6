"""Managed source ingestion must preserve pixels, descriptors and immutable history."""

from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage.database import ROOT, MANIFEST, load_gallery, connect, digest, ingest


def test_active_manifest_matches_files_and_current_snapshot():
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))
    g = load_gallery()
    assert {r["image_id"] for r in records} == set(g["vectors"])
    assert len(records) >= 1000
    assert g["snapshot"]["region_count"] == 0
    with connect() as c:
        assert (
            c.execute(
                "SELECT COUNT(*) AS n FROM image_region WHERE pipeline_id=%s",
                (g["pipeline"]["pipeline_id"],),
            ).fetchone()["n"]
            == 0
        )
    physical = {p.resolve() for p in (ROOT / "Bo_Du_Lieu").rglob("*.png")}
    assert {(ROOT / r["path"]).resolve() for r in records} == physical
    for r in records:
        assert digest((ROOT / r["path"]).read_bytes()) == r["sha256"]
        assert r["image_id"] == "im_" + r["sha256"][:12]


def test_new_pixels_are_reextracted_and_match_persisted_descriptors():
    from processing.visual_features import extract_visual, VISUAL_DIMENSIONS

    records = json.loads(MANIFEST.read_text(encoding="utf-8"))
    g = load_gallery()
    added = [r for r in records if r.get("source_raw")]
    assert added, "This integration suite requires the user-supplied source refresh"
    record = added[0]
    data = (ROOT / record["path"]).read_bytes()
    e = extract_visual(data, g["config"])
    expected = e["vectors"]
    assert set(expected) == set(g["vectors"][record["image_id"]])
    for kind, value in expected.items():
        np.testing.assert_allclose(
            g["vectors"][record["image_id"]][kind], value, atol=1e-7
        )
    with connect() as c:
        kinds = c.execute(
            "SELECT kind,COUNT(*) AS n FROM feature_vector WHERE pipeline_id=%s GROUP BY kind",
            (g["pipeline"]["pipeline_id"],),
        ).fetchall()
    assert {r["kind"] for r in kinds} == set(VISUAL_DIMENSIONS)
    assert all(r["n"] == len(records) for r in kinds)


def test_reingestion_is_idempotent_without_new_rows():
    def counts():
        with connect() as c:
            return {
                name: c.execute("SELECT COUNT(*) AS n FROM " + name).fetchone()["n"]
                for name in (
                    "image_asset",
                    "feature_vector",
                    "dataset_snapshot",
                    "pipeline_version",
                )
            }

    before = counts()
    result = ingest()
    assert result["reused"] is True and counts() == before
