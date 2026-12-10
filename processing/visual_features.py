"""Tạo hai khung ảnh và trích bốn vectơ từ trọng số local đã khóa."""

from functools import lru_cache
from time import perf_counter
from hashlib import file_digest
import numpy as np
from PIL import Image
from processing.features import BASE, CONFIG, prepare

VISUAL_DIMENSIONS = {
    "dino_full": 384,
    "dino_center": 384,
    "siglip_full": 768,
    "siglip_center": 768,
}
MODEL_SPECS = {model["name"]: model for model in CONFIG["visual"]["models"]}
ENCODER_LIBRARIES = ("numpy", "Pillow", "torch", "safetensors")


def unit_rows(array):
    # Chuẩn hóa độ dài L2 để tích vô hướng biểu diễn độ tương đồng cosin.
    a = np.asarray(array, dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError("Đặc trưng thị giác chứa NaN/Inf.")
    norms = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError("Đặc trưng thị giác có độ dài bằng0.")
    return (a / norms).astype("<f4")


def verify_encoder_file(spec):
    path = (BASE.parent / spec["model_path"]).resolve()
    if not path.is_relative_to(BASE / "weights"):
        raise ValueError("Đường dẫn trọng số nằm ngoài thư mục weights.")
    if not path.is_file():
        raise ValueError("Thiếu trọng số local: " + str(path))
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("Trọng số thị giác không khớp SHA-256: " + path.name)
    return path


@lru_cache(maxsize=2)
def encoder(name):
    # Dùng lại tensor đã kiểm, cùng một bản trọng số trên CPU cho mỗi bộ trích.
    import torch
    from safetensors.torch import load_file
    from processing.dino import dino_forward, validate_dino
    from processing.siglip import siglip_forward, validate_siglip

    forward, validate = {
        "dino": (dino_forward, validate_dino),
        "siglip": (siglip_forward, validate_siglip),
    }[name]
    torch.set_num_threads(2)
    weights = load_file(str(verify_encoder_file(MODEL_SPECS[name])), device="cpu")
    validate(weights)
    return forward, weights


def image_views(image):
    # Khung giữa giữ 75% chiều rộng và chiều cao của ảnh thật.
    w, h = image.size
    center = image.crop(
        (round(w * 0.125), round(h * 0.125), round(w * 0.875), round(h * 0.875))
    )
    return [image, center]


def views(data, config=CONFIG):

    rgb, valid, metadata = prepare(data, config)
    ys, xs = np.where(valid)
    image = Image.fromarray(rgb).crop(
        (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1))
    )
    return image_views(image), rgb, valid, metadata


def encode_images(images, name, batch_size=8, trace=None):
    # Resize theo đầu vào từng mô hình, chuẩn hóa kênh RGB, suy luận rồi chuẩn hóa L2.
    import torch

    forward, weights = encoder(name)
    spec = MODEL_SPECS[name]
    mean = np.array(spec["mean"], dtype=np.float32)
    std = np.array(spec["std"], dtype=np.float32)
    size = CONFIG["visual"]["input_sizes"][name]
    output = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            tensors = []
            for im in images[start : start + batch_size]:
                a = (
                    np.asarray(
                        im.resize((size, size), Image.Resampling.BICUBIC),
                        dtype=np.float32,
                    )
                    / 255.0
                )
                tensors.append(np.transpose((a - mean) / std, (2, 0, 1)))
            x = torch.from_numpy(np.stack(tensors))
            if trace is not None:
                trace("input", x)
            output.append(forward(x, weights, trace).numpy())
    raw = np.concatenate(output)
    normalized = unit_rows(raw)
    if trace is not None:
        trace("raw_vector", raw)
        trace("normalized_vector", normalized)
    return normalized


def extract_visual(data, config=CONFIG, trace=None):
    """Bốn vectơ/ảnh; tùy chọn tách nền trước khi chạy hai bộ mã hóa."""
    started = perf_counter()
    ims, rgb, valid, metadata = views(data, config)
    # valid luôn là hình chữ nhật ảnh thật; mask chỉ là mặt nạ đối tượng khi bật U²-Net.
    mask = valid
    alpha_mask = valid.astype(np.uint8) * 255
    segmentation = dict(
        enabled=False, accepted=False, mask_kind="valid_image_rectangle"
    )
    removal = config["visual"].get("background_removal", {})
    if removal.get("enabled", False):
        from processing.background_removal import remove_background

        foreground, alpha, segmentation = remove_background(ims[0], removal)
        ys, xs = np.where(valid)
        x, y = int(xs.min()), int(ys.min())
        w, h = foreground.size
        # Giữ hình học cũ: toàn ảnh thật và phép cắt giữa 75% mỗi chiều.
        ims = image_views(foreground)
        rgb = rgb.copy()
        rgb[y : y + h, x : x + w] = np.asarray(foreground)
        alpha_mask = np.zeros(valid.shape, np.uint8)
        alpha_mask[y : y + h, x : x + w] = np.asarray(alpha)
        mask = (alpha_mask >= removal["threshold"]) & valid
    metadata["background_removal"] = segmentation
    if trace is not None:
        trace("prepared", rgb)
        trace("full", np.asarray(ims[0]))
        trace("center", np.asarray(ims[1]))
    vectors = {}
    times = {}
    for name in MODEL_SPECS:
        t = perf_counter()
        if trace is None:
            v = encode_images(ims, name)
        else:
            v = encode_images(
                ims, name, trace=lambda key, x: trace(name + "." + key, x)
            )
        vectors[name + "_full"], vectors[name + "_center"] = v
        times[name + "_ms"] = 1000 * (perf_counter() - t)
    return dict(
        rgb=rgb,
        mask=mask,
        valid=valid,
        alpha_mask=alpha_mask,
        vectors=vectors,
        metadata=metadata,
        qa=dict(
            fallback=bool(segmentation.get("fallback_reason")),
            numeric_valid=True,
            semantic_status=(
                "general_foreground_segmentation"
                if segmentation["accepted"]
                else "full_frame_and_fixed_center_views_not_flower_segmentation"
            ),
            mask_kind=segmentation["mask_kind"],
            area_ratio=segmentation.get("foreground_fraction", 1.0),
        ),
        shape_debug={},
        timings_ms=dict(times, extraction_total=1000 * (perf_counter() - started)),
    )
