"""Checkpoint local để tiếp tục xây kho khi suy luận nhiều ảnh bị gián đoạn."""

from hashlib import sha256
import json
import logging
from zipfile import BadZipFile

import numpy as np

from processing.visual_features import VISUAL_DIMENSIONS, extract_visual


def load_or_extract(data, config, path):
    """Đọc cache đã kiểm hash hoặc trích lại; không bao giờ nạp pickle."""
    image_hash = sha256(data).hexdigest()
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"]))
                if metadata["image_sha256"] != image_hash:
                    raise ValueError("Ảnh khác checkpoint")
                vectors = {kind: archive[kind].copy() for kind in VISUAL_DIMENSIONS}
                for kind, vector in vectors.items():
                    if (
                        vector.shape != (VISUAL_DIMENSIONS[kind],)
                        or vector.dtype != np.dtype("<f4")
                        or not np.isfinite(vector).all()
                        or not np.isclose(np.linalg.norm(vector), 1, atol=1e-5)
                        or sha256(vector.tobytes()).hexdigest()
                        != metadata["hashes"][kind]
                    ):
                        raise ValueError("Vectơ checkpoint không hợp lệ")
            return vectors, metadata["preprocessing"], True
        except (ValueError, OSError, KeyError, BadZipFile):
            logging.warning("Checkpoint hỏng, trích lại ảnh %s", image_hash[:12])
    extracted = extract_visual(data, config)
    vectors = extracted["vectors"]
    preprocessing = extracted["metadata"]["background_removal"]
    metadata = dict(
        image_sha256=image_hash,
        preprocessing=preprocessing,
        hashes={
            kind: sha256(vector.tobytes()).hexdigest()
            for kind, vector in vectors.items()
        },
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, metadata=json.dumps(metadata), **vectors)
    temporary.replace(path)
    return vectors, preprocessing, False
