"""Local commands for one content-based image retrieval method."""

import argparse
import json
import sys
from pathlib import Path
from storage.database import ingest, inspect
from search.retrieval import search
from processing.profiles import PROFILE_NAMES


def ingestion_progress(done, total, profile):
    if done == 1 or done % 25 == 0 or done == total:
        print(f"[{profile}] {done}/{total} ảnh", file=sys.stderr, flush=True)


def main():
    # Phân tích lệnh và cấu hình tiền xử lý, gọi nghiệp vụ rồi xuất kết quả JSON.
    parser = argparse.ArgumentParser(
        description="Tìm kiếm ảnh hoa theo nội dung, chạy local."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "upgrade-visual"):
        sub.add_parser(name)
    setup = sub.add_parser("setup-background")
    setup.add_argument("--model", choices=("u2netp", "u2net"), default="u2netp")
    for name in ("ingest", "evaluate"):
        command = sub.add_parser(name)
        command.add_argument("--profile", choices=PROFILE_NAMES, default="original")
    s = sub.add_parser("search")
    s.add_argument("--image", type=Path, required=True)
    s.add_argument("--profile", choices=PROFILE_NAMES, default="original")
    q = sub.add_parser("inspect-query")
    q.add_argument("query_id")
    a = parser.parse_args()
    if a.command == "upgrade-visual":
        from storage.visual_store import upgrade_schema

        r = upgrade_schema()
    elif a.command == "ingest":
        r = ingest(a.profile, progress=ingestion_progress)
    elif a.command == "setup-background":
        from processing.background_removal import setup_model

        r = setup_model(a.model)
    elif a.command == "inspect":
        r = inspect()
    elif a.command == "search":
        from storage.database import load_gallery

        r = search(a.image.read_bytes(), gallery=load_gallery(profile=a.profile))
    elif a.command == "evaluate":
        from evaluation.evaluate import evaluate

        r = evaluate(profile=a.profile)
    else:
        from storage.database import connect

        with connect() as c:
            row = c.execute(
                "SELECT feature_trace_json FROM query_run WHERE query_id=%s",
                (a.query_id,),
            ).fetchone()
        if row is None:
            raise ValueError("Không tìm thấy truy vấn.")
        r = json.loads(row["feature_trace_json"])
    print(json.dumps(r, ensure_ascii=False, indent=2, allow_nan=False, default=str))


if __name__ == "__main__":
    main()
