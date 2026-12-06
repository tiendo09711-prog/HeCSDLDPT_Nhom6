"""Local commands for one content-based image retrieval method."""
import argparse,json
from pathlib import Path
from database import ingest,inspect
from retrieval import search
def main():
    parser=argparse.ArgumentParser(description='Tìm kiếm ảnh hoa theo nội dung, chạy local.')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('ingest','inspect','evaluate','upgrade-visual'):sub.add_parser(name)
    s=sub.add_parser('search');s.add_argument('--image',type=Path,required=True)
    q=sub.add_parser('inspect-query');q.add_argument('query_id')
    a=parser.parse_args()
    if a.command=='upgrade-visual':
        from visual_store import upgrade_schema
        r=upgrade_schema()
    elif a.command=='ingest':r=ingest()
    elif a.command=='inspect':r=inspect()
    elif a.command=='search':r=search(a.image.read_bytes())
    elif a.command=='evaluate':
        from evaluate import evaluate
        r=evaluate()
    else:
        from database import connect
        with connect() as c:row=c.execute('SELECT feature_trace_json FROM query_run WHERE query_id=%s',(a.query_id,)).fetchone()
        if row is None:raise ValueError('Không tìm thấy truy vấn.')
        r=json.loads(row['feature_trace_json'])
    print(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False,default=str))
if __name__=='__main__':main()
