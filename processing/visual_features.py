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
    norms = np.sqrt(np.sum(a**2, axis=-1, keepdims=True))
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


@lru_cache(maxsize=1)
def load_dino_weights():
    """Chỉ đọc, kiểm SHA/kích thước và cache tensor DINO float32 trên CPU."""
    from safetensors.torch import load_file
    from processing.dino import validate_dino

    weights = load_file(str(verify_encoder_file(MODEL_SPECS["dino"])), device="cpu")
    validate_dino(weights)
    return weights


@lru_cache(maxsize=1)
def load_siglip_weights():
    """Chỉ đọc, kiểm SHA/kích thước và cache tensor SigLIP float32 trên CPU."""
    from safetensors.torch import load_file
    from processing.siglip import validate_siglip

    weights = load_file(str(verify_encoder_file(MODEL_SPECS["siglip"])), device="cpu")
    validate_siglip(weights)
    return weights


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


def prepare_image_batch(images, name):
    """Resize/chuẩn hóa RGB không đổi; trả tensor B×3×size×size."""
    import torch

    spec = MODEL_SPECS[name]
    mean = np.array(spec["mean"], dtype=np.float32)
    std = np.array(spec["std"], dtype=np.float32)
    size = CONFIG["visual"]["input_sizes"][name]
    tensors = []
    for image in images:
        rgb = np.asarray(
            image.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32
        ) / 255.0
        tensors.append(np.transpose((rgb - mean) / std, (2, 0, 1)))
    return torch.from_numpy(np.stack(tensors))


def extract_dino_features(images, batch_size=8, trace=None):
    """Ảnh PIL → dino_forward → L2 → mảng B×384."""
    import torch
    from processing.dino import dino_forward

    if not images or batch_size < 1:
        raise ValueError("Cần ảnh và batch_size dương.")
    torch.set_num_threads(2)
    weights = load_dino_weights()
    output = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            image_batch = prepare_image_batch(images[start : start + batch_size], "dino")
            if trace is not None:
                trace("input", image_batch)
            feature_vector = dino_forward(image_batch, weights, trace)
            output.append(feature_vector.numpy())
    raw_vectors = np.concatenate(output)
    normalized_vectors = unit_rows(raw_vectors)
    if trace is not None:
        trace("raw_vector", raw_vectors)
        trace("normalized_vector", normalized_vectors)
    return normalized_vectors


def extract_siglip_features(images, batch_size=8, trace=None):
    """Ảnh PIL → siglip_forward → L2 → mảng B×768."""
    import torch
    from processing.siglip import siglip_forward

    if not images or batch_size < 1:
        raise ValueError("Cần ảnh và batch_size dương.")
    torch.set_num_threads(2)
    weights = load_siglip_weights()
    output = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            image_batch = prepare_image_batch(images[start : start + batch_size], "siglip")
            if trace is not None:
                trace("input", image_batch)
            feature_vector = siglip_forward(image_batch, weights, trace)
            output.append(feature_vector.numpy())
    raw_vectors = np.concatenate(output)
    normalized_vectors = unit_rows(raw_vectors)
    if trace is not None:
        trace("raw_vector", raw_vectors)
        trace("normalized_vector", normalized_vectors)
    return normalized_vectors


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
    # Hai nhánh suy luận gọi trực tiếp; callback chỉ dùng để quan sát tensor.
    dino_trace = (
        None if trace is None else lambda key, tensor: trace("dino." + key, tensor)
    )
    siglip_trace = (
        None if trace is None else lambda key, tensor: trace("siglip." + key, tensor)
    )
    dino_started = perf_counter()
    dino_vectors = extract_dino_features(ims, trace=dino_trace)
    dino_ms = 1000 * (perf_counter() - dino_started)
    siglip_started = perf_counter()
    siglip_vectors = extract_siglip_features(ims, trace=siglip_trace)
    siglip_ms = 1000 * (perf_counter() - siglip_started)
    vectors = dict(
        dino_full=dino_vectors[0], dino_center=dino_vectors[1],
        siglip_full=siglip_vectors[0], siglip_center=siglip_vectors[1],
    )
    times = dict(dino_ms=dino_ms, siglip_ms=siglip_ms)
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
