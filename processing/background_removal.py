"""Tách tiền cảnh bằng U²-Net local; không phân loại tên loài hoa.

Mô hình dự đoán mặt nạ theo pixel, khác với ``valid`` chỉ đánh dấu ảnh thật.
Đây là mô hình tiền cảnh tổng quát: có thể giữ cả hoa, lá và thân.
"""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import urllib.request

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
MODEL_SPECS = {
    "u2netp": "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
    "u2net": "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491",
}


def model_spec(model="u2netp"):
    """Hai checkpoint công khai đã khóa; bản nhỏ phù hợp CPU của máy demo."""
    if model not in MODEL_SPECS:
        raise ValueError("Chỉ hỗ trợ u2netp hoặc u2net.")
    return (
        BASE / "models" / "u2net" / (model + ".onnx"),
        MODEL_SPECS[model],
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
        + model
        + ".onnx",
    )


def verify_model(path=None, expected_sha256=None, model="u2netp"):
    """Kiểm trọng số trước khi suy luận; runtime tuyệt đối không tự tải."""
    default_path, model_hash, _ = model_spec(model)
    path = Path(path) if path is not None else default_path
    expected_sha256 = expected_sha256 or model_hash
    if not path.is_file():
        raise ValueError("Thiếu U²-Net local. Chạy: cli.py setup-background")
    if sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("Trọng số U²-Net không khớp SHA-256 đã khóa.")
    return path


def setup_model(model="u2netp"):
    """Lệnh thiết lập riêng: tải checkpoint công khai, kiểm hash rồi mới dùng."""
    model_path, model_hash, model_url = model_spec(model)
    if model_path.is_file():
        verify_model(model=model)
        return dict(reused=True, model_path=str(model_path), sha256=model_hash)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = model_path.with_suffix(".download")
    try:
        with urllib.request.urlopen(model_url, timeout=60) as response:
            with temporary.open("wb") as target:
                while block := response.read(1024 * 1024):
                    target.write(block)
        verify_model(temporary, model=model)
        temporary.replace(model_path)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(reused=False, model_path=str(model_path), sha256=model_hash)


@lru_cache(maxsize=2)
def segmentation_session(model="u2netp", expected_sha256=None):
    """Nạp đúng checkpoint local, dùng lại một session CPU hai luồng."""
    path = verify_model(expected_sha256=expected_sha256, model=model)
    import onnxruntime as ort
    from rembg.sessions.u2net import U2netSession
    from rembg.sessions.u2netp import U2netpSession

    base_session = U2netpSession if model == "u2netp" else U2netSession

    class LocalU2NetSession(base_session):
        @classmethod
        def download_models(cls, *args, **kwargs):
            # Ghi đè bộ tải của rembg: suy luận chỉ được đọc tệp đã kiểm hash.
            return str(path)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return LocalU2NetSession(model, options, providers=["CPUExecutionProvider"])


def predict_mask(image, settings):
    """rembg chuẩn hóa RGB 320×320, chạy mạng và đổi mặt nạ về kích thước ảnh."""
    session = segmentation_session(settings["model"], settings["sha256"])
    return session.predict(image)[0].convert("L")


def remove_background(image, settings):
    """Ghép tiền cảnh lên nền trắng, giữ nguyên kích thước và vị trí đối tượng.

    Không cắt sát đối tượng để vẫn giữ ý nghĩa của hai khung full/center.
    Mặt nạ quá nhỏ/lớn sẽ giữ ảnh gốc và ghi rõ fallback; không nhận là tách đạt.
    Lỗi thiếu/sai mô hình được báo ra ngoài, không âm thầm dùng ảnh gốc.
    """
    started = perf_counter()
    threshold = int(settings.get("threshold", 128))
    minimum = float(settings.get("min_foreground_fraction", 0.005))
    maximum = float(settings.get("max_foreground_fraction", 0.995))
    if not 1 <= threshold <= 254 or not 0 <= minimum < maximum <= 1:
        raise ValueError("Ngưỡng kiểm tra mặt nạ không hợp lệ.")
    mask = predict_mask(image, settings)
    alpha = np.asarray(mask, dtype=np.uint8)
    if alpha.shape != (image.height, image.width):
        raise ValueError("Kích thước mặt nạ không khớp ảnh.")
    ratio = float(np.mean(alpha >= threshold))
    accepted = minimum <= ratio <= maximum
    debug = dict(
        enabled=True,
        model=settings["model"],
        model_sha256=settings["sha256"],
        accepted=accepted,
        foreground_fraction=ratio,
        threshold=threshold,
        mask_kind="foreground_alpha",
        semantic_scope="general_foreground_not_flower_only",
        fallback_reason=(
            None
            if accepted
            else "Mặt nạ tiền cảnh quá nhỏ hoặc gần kín ảnh; giữ ảnh gốc."
        ),
        elapsed_ms=1000 * (perf_counter() - started),
    )
    if not accepted:
        return image.copy(), mask, debug
    background = Image.new("RGB", image.size, "white")
    # Alpha mềm giữ chuyển tiếp ở mép cánh; không phải hộp crop hình chữ nhật.
    foreground = Image.composite(image.convert("RGB"), background, mask)
    return foreground, mask, debug
