"""Internal vector evaluation; folder labels are not botanical ground truth."""

from collections import defaultdict
import json
import numpy as np
from search.retrieval import rank5


def metric_rows(ids, labels, groups, distances, protocol):
    # Đánh giá top 5 trên từng truy vấn, loại chính ảnh và nhóm trùng theo giao thức.
    out = []
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    for mode, D in distances.items():
        for q, iid in enumerate(ids):
            keep = np.arange(len(ids)) != q
            if protocol.endswith("group"):
                keep &= groups != groups[q]
            candidates = np.flatnonzero(keep)
            if len(candidates) < 5:
                raise ValueError("Thiếu ứng viên để đánh giá top-5.")
            j = candidates[rank5([ids[i] for i in candidates], D[q, candidates])]
            relevance = (labels[j] == labels[q]).astype(int)
            r_total = int(np.sum(labels[candidates] == labels[q]))
            hits = int(relevance.sum())
            ap = (
                float(
                    np.sum(np.cumsum(relevance) / np.arange(1, 6) * relevance)
                    / min(5, r_total)
                )
                if r_total
                else None
            )
            out.append(
                dict(
                    protocol=protocol,
                    mode=mode,
                    query_id=iid,
                    label=labels[q],
                    candidate_count=len(candidates),
                    relevant_count=r_total,
                    hits=hits,
                    p_at_5=hits / 5,
                    recall_at_5=hits / r_total if r_total else None,
                    ap_at_5=ap,
                    top5=[ids[i] for i in j],
                    scores=[float(1 - D[q, i]) for i in j],
                )
            )
    return out


def summarize(rows):
    # Tổng hợp Precision@5, Recall@5 và AP@5 từ các kết quả có nhãn đối chiếu.
    by = defaultdict(list)
    for r in rows:
        by[(r["protocol"], r["mode"])].append(r)
    result = []
    for (protocol, mode), rr in by.items():
        class_scores = defaultdict(list)
        for r in rr:
            class_scores[r["label"]].append(r["p_at_5"])
        result.append(
            dict(
                protocol=protocol,
                mode=mode,
                queries=len(rr),
                labels=len(class_scores),
                candidates_min=min(r["candidate_count"] for r in rr),
                candidates_max=max(r["candidate_count"] for r in rr),
                mean_p_at_5=float(np.mean([r["p_at_5"] for r in rr])),
                macro_label_p_at_5=float(
                    np.mean([np.mean(v) for v in class_scores.values()])
                ),
                mean_recall_at_5=float(
                    np.mean(
                        [r["recall_at_5"] for r in rr if r["recall_at_5"] is not None]
                    )
                ),
                map_at_5=float(
                    np.mean([r["ap_at_5"] for r in rr if r["ap_at_5"] is not None])
                ),
                queries_with_no_label_relevant=sum(
                    r["relevant_count"] == 0 for r in rr
                ),
            )
        )
    return result


def evaluate(profile="original"):
    # Đánh giá nội bộ trên snapshot của cấu hình đã chọn; không phải tập ảnh mới độc lập.
    from storage.database import load_gallery
    from evaluation.visual_evaluate import evaluate_visual

    return evaluate_visual(load_gallery(profile=profile))


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
