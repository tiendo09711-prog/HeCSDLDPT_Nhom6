"""MySQL persistence and immutable versions for four visual descriptors only."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime,timezone
from functools import lru_cache
from time import perf_counter
import importlib.metadata,json,sys
import numpy as np
from features import CONFIG,BASE
from visual_features import VISUAL_DIMENSIONS
from mysql_store import connect,sql_time,audit_storage,server_identity
ROOT=BASE.parent
DATA=BASE/'data';ARTIFACTS=BASE/'artifacts'
MANIFEST=ROOT/CONFIG['source_manifest']
def json_default(value):
    if isinstance(value,datetime):return value.replace(tzinfo=timezone.utc).isoformat()
    raise TypeError('Không thể biểu diễn JSON: '+type(value).__name__)
def dumps(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False,default=json_default)
def digest(value):return sha256(value).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def rel(path):return Path(path).relative_to(ROOT).as_posix()
def safe_path(relative,folder):
    p=(ROOT/relative).resolve()
    if not p.is_relative_to(folder.resolve()):raise ValueError('Đường dẫn nằm ngoài thư mục cho phép.')
    return p
def code_hash():
    names=['features.py','visual_features.py','visual_store.py','visual_retrieval.py','database.py','retrieval.py','mysql_store.py','sql/001_mysql_schema.sql','sql/003_visual_features.sql','config.json']
    return digest(b''.join(n.encode()+b'\0'+(BASE/n).read_bytes() for n in names))
@lru_cache(maxsize=1)
def libraries():
    with connect() as c:version=server_identity(c)['version']
    names=['numpy','opencv-python-headless','Pillow','PyMySQL','torch','torchvision','timm','safetensors']
    return {**{n:importlib.metadata.version(n) for n in names},'Python':sys.version.split()[0],'MySQL':version}
def decode_vector(row):
    if row['dtype']!='<f4' or row['dimension']!=VISUAL_DIMENSIONS.get(row['kind']):raise ValueError('Sai kiểu hoặc số chiều của đặc trưng thị giác.')
    blob=row['values_blob']
    if len(blob)!=4*row['dimension'] or digest(blob)!=row['vector_sha256']:raise ValueError('BLOB sai độ dài hoặc mã băm.')
    a=np.frombuffer(blob,dtype='<f4').copy()
    if not np.isfinite(a).all() or not np.isclose(np.linalg.norm(a),1,atol=1e-5):raise ValueError('Vectơ không hữu hạn hoặc chưa chuẩn hóa.')
    return a
def ingest():
    from visual_store import ingest_visual
    return ingest_visual()
def load_gallery(snapshot_id=None,settings=None,allow_historical=False):
    started=perf_counter()
    with connect(settings) as c:
        s=c.execute('SELECT * FROM dataset_snapshot '+('WHERE snapshot_id=%s' if snapshot_id else 'ORDER BY created_at DESC,snapshot_id DESC LIMIT 1'),(snapshot_id,) if snapshot_id else ()).fetchone()
        if s is None or not s['status'].startswith('ready_technical'):raise ValueError('Kho chưa được xây xong.')
        pipe=c.execute('SELECT * FROM pipeline_version WHERE pipeline_id=%s',(s['pipeline_id'],)).fetchone()
        if not allow_historical and pipe['code_sha256']!=code_hash():raise ValueError('Mã xử lý đã đổi; cần nhập kho phiên mới trước truy vấn.')
        config=json.loads(pipe['config_json'])
        if not allow_historical and config!=CONFIG:raise ValueError('Cấu hình khác phiên CSDL.')
        rows=c.execute('SELECT i.image_id,i.label_id,i.relative_path,i.sha256,i.width,i.height,i.format,i.qa_status,i.source_status,i.duplicate_group_id,l.folder_name FROM snapshot_member sm JOIN image_asset i USING(image_id) JOIN flower_label l USING(label_id) WHERE sm.snapshot_id=%s ORDER BY i.image_id',(s['snapshot_id'],)).fetchall()
        if len(rows)!=s['eligible_count']:raise ValueError('Số thành viên phiên dữ liệu không khớp.')
        vectors={r['image_id']:{} for r in rows}
        for row in c.execute('SELECT f.* FROM feature_vector f JOIN snapshot_member sm USING(image_id) WHERE sm.snapshot_id=%s AND f.pipeline_id=%s',(s['snapshot_id'],s['pipeline_id'])):
            if row['kind'] in VISUAL_DIMENSIONS:vectors[row['image_id']][row['kind']]=decode_vector(row)
            elif not allow_historical:raise ValueError('Phiên hiện tại chứa đặc trưng ngoài phương pháp duy nhất.')
        if any(set(v)!=set(VISUAL_DIMENSIONS) for v in vectors.values()):raise ValueError('Thiếu một trong bốn vectơ thị giác.')
        if not allow_historical:
            recorded=json.loads(pipe['library_versions_json'])
            for name in ('torch','torchvision','timm','safetensors'):
                if importlib.metadata.version(name)!=recorded.get(name):raise ValueError('Phiên thư viện thị giác đã đổi.')
            for model in config['visual']['models']:
                file=safe_path(model['model_path'],BASE/'models')
                if digest(file.read_bytes())!=model['sha256'] or digest(file.with_name('config.json').read_bytes())!=model['config_sha256']:raise ValueError('Mô hình hoặc thông số chuẩn hóa đã đổi.')
    return dict(snapshot=dict(s),pipeline=dict(pipe),rows=rows,vectors=vectors,numeric_ids=set(vectors),scaler=json.loads(pipe['scaler_json']),config=config,load_ms=1000*(perf_counter()-started))
def inspect():
    with connect() as c:return audit_storage(c,verify_blobs=True)
