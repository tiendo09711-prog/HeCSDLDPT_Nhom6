"""LOO on the current E1 DB snapshot. Never presented as unseen-image accuracy."""

from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import json
import csv
import numpy as np
from processing.visual_features import unit_rows


def evaluate_visual(gallery):
    # Tái tính khoảng cách trên vectơ kho và lưu giao thức, kết quả từng ảnh cùng tổng hợp.
    from storage.database import ARTIFACTS, dumps, rel
    from evaluation.evaluate import metric_rows, summarize
    from search.visual_retrieval import validate_weights

    g = gallery
    rows = g["rows"]
    ids = [r["image_id"] for r in rows]
    v = g["vectors"]
    weights = validate_weights(g["config"]["visual"])
    view_names = ["full", "center"] if g["config"]["visual"]["multi_view"] else ["full"]
    components = []
    for name in ("dino", "siglip"):
        matrices = []
        for view in view_names:
            m = np.stack([v[i][name + "_" + view] for i in ids]).astype(float)
            matrices.append(unit_rows(m).astype(float))
        similarity = np.maximum.reduce([a @ b.T for a in matrices for b in matrices])
        components.append((1 - np.clip(similarity, -1, 1)) / 2)
    D = sum(w * c for w, c in zip(weights, components))
    labels = [r["folder_name"] for r in rows]
    groups = [r["duplicate_group_id"] for r in rows]
    results = metric_rows(ids, labels, groups, {"E1": D}, "leave_one_out_group")
    for r in results:
        r["hit_at_3"] = any(labels[ids.index(i)] == r["label"] for i in r["top5"][:3])
    summary = summarize(results)
    summary[0]["hit_at_3"] = float(np.mean([r["hit_at_3"] for r in results]))
    folder = (
        ARTIFACTS
        / "evaluation_runs"
        / (
            "visual_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_"
            + uuid4().hex[:6]
        )
    )
    folder.mkdir(parents=True)
    protocol = dict(
        snapshot_id=g["snapshot"]["snapshot_id"],
        pipeline_id=g["pipeline"]["pipeline_id"],
        preprocessing=g["config"]["visual"].get(
            "background_removal", {"enabled": False}
        ),
        method="Đặc trưng thị giác kết hợp",
        scope="LOO on DB vectors, original and center frames only, excluding self and existing duplicate group; no query-region expansion, independent new queries or query-extraction timing.",
        weights=weights,
        source_and_labels="Provided folder labels;not botanical validation",
        selection=False,
    )
    (folder / "protocol.json").write_text(dumps(protocol), encoding="utf-8")
    (folder / "per_query.jsonl").write_text(
        "\n".join(dumps(r) for r in results) + "\n", encoding="utf-8"
    )
    output = dict(protocol=protocol, summary=summary, evidence=rel(folder))
    (folder / "results.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output
