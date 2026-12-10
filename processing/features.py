"""Shared deterministic image preparation for ingestion and retrieval."""

from pathlib import Path
from io import BytesIO
import json
import numpy as np
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parents[1]
CONFIG = json.loads((BASE / "config.json").read_text(encoding="utf-8"))


def prepare(data: bytes, config=CONFIG):
    # Đọc ảnh an toàn, sửa hướng EXIF, co giữ tỉ lệ rồi đệm trắng; valid không phải mặt nạ hoa.
    if len(data) > config["max_upload_bytes"]:
        raise ValueError("Tệp vượt giới hạn 20 MiB.")
    try:
        with Image.open(BytesIO(data)) as im: #Nhận file ảnh đầu vào
            if im.width * im.height > config["max_pixels"]:
                raise ValueError("Ảnh vượt giới hạn 25 triệu pixel.")
            if getattr(im, "n_frames", 1) > 1:
                raise ValueError("Chỉ nhận ảnh tĩnh một khung.")
            original = list(im.size)
            im = ImageOps.exif_transpose(im)
            if "A" in im.getbands() or im.mode == "P":
                rgba = im.convert("RGBA")
                im = Image.alpha_composite(
                    Image.new("RGBA", rgba.size, "white"), rgba
                ).convert("RGB")
            else:
                im = im.convert("RGB") #Chuyển ảnh về RGB

            #Chuyển ảnh về tỉ lệ 400x300
            w, h = config["size"]
            scale = min(w / im.width, h / im.height)
            nw = max(1, round(im.width * scale))
            nh = max(1, round(im.height * scale))
            resized = np.asarray(im.resize((nw, nh), Image.Resampling.LANCZOS))
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Không giải mã được ảnh tĩnh hợp lệ.") from exc
    x = (w - nw) // 2
    y = (h - nh) // 2
    rgb = np.full((h, w, 3), 255, np.uint8)
    rgb[y : y + nh, x : x + nw] = resized
    valid = np.zeros((h, w), bool)
    valid[y : y + nh, x : x + nw] = True
    return (
        rgb,
        valid,
        dict(
            original_size=original,
            scaled_size=[nw, nh],
            offset=[x, y],
            scale=scale,
            alpha_background="white",
        ),
    )
