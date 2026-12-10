"""Sửa mặt nạ bằng flood fill/GrabCut, không chạy mô hình học sâu."""

import cv2
import numpy as np
from PIL import Image


def border_pixels(rgb):
    return np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))


def border_background(candidate):
    """Chỉ coi các vùng màu nối ra biên là nền, giữ các lỗ kín trong đối tượng."""
    count, labels = cv2.connectedComponents(candidate.astype(np.uint8), 8)
    border = np.unique(
        np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    )
    return np.isin(labels, border[border != 0])


def points_mask(shape, strokes, thickness=3):
    """Nét giữ/bỏ theo tọa độ chuẩn hóa, được lưu cùng quyết định kiểm ảnh."""
    h, w = shape
    mask = np.zeros(shape, np.uint8)
    for stroke in strokes:
        pts = np.array(
            [[round(x * (w - 1)), round(y * (h - 1))] for x, y in stroke], np.int32
        )
        if len(pts) == 1:
            cv2.circle(mask, tuple(pts[0]), thickness, 255, -1)
        elif len(pts):
            cv2.polylines(mask, [pts], False, 255, thickness)
    return mask != 0


def connected_details(rgb, initial):
    """Giữ các biên sắc nối với đối tượng, đặc biệt cuống mảnh và gân lá."""
    smooth = cv2.GaussianBlur(rgb, (3, 3), 0.55)
    edges = cv2.Canny(smooth, 35, 90)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    network = (edges != 0) | initial
    _, labels = cv2.connectedComponents(network.astype(np.uint8), 8)
    seeds = np.unique(labels[initial])
    connected = np.isin(labels, seeds[seeds != 0])
    # Các vòng biên kín giữ cả phần trong lá/cánh, không chỉ đường viền.
    filled = connected.astype(np.uint8)
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    return filled != 0


def refine_mask(image, initial_alpha, settings=None):
    """Giữ lõi đối tượng; bổ sung phần cuống/lá bằng màu, biên và nét chỉ định.

    Các kiểm tra số chỉ phát hiện dấu hiệu lỗi. ``review_status`` được ghi riêng
    sau khi đối chiếu ảnh gốc/mặt nạ/kết quả, không suy ra từ diện tích.
    """
    settings = settings or {}
    rgb = np.asarray(image.convert("RGB"))
    alpha = np.asarray(initial_alpha, dtype=np.uint8)
    if alpha.shape != rgb.shape[:2]:
        raise ValueError("Mặt nạ sửa không cùng kích thước ảnh.")
    keep = points_mask(alpha.shape, settings.get("keep", []))
    reject = points_mask(alpha.shape, settings.get("reject", []), 5)
    border = border_pixels(rgb)
    white = float((border.min(1) >= 235).mean())
    black = float((border.max(1) <= 35).mean())
    force = settings.get("method")
    details = np.zeros(alpha.shape, bool)
    if force == "white_border" or (force is None and white >= 0.90):
        possible = (rgb.min(2) >= settings.get("white_threshold", 235)) & (
            np.ptp(rgb.astype(int), axis=2) < 24
        )
        foreground = ~border_background(possible)
        method = "border_connected_white"
    elif force == "black_border" or (force is None and black >= 0.90):
        dark = rgb.max(2) <= settings.get("black_threshold", 12)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            dark.astype(np.uint8), 8
        )
        large = [
            j
            for j in range(1, count)
            if stats[j, cv2.CC_STAT_AREA] > 0.005 * alpha.size
        ]
        foreground = ~np.isin(labels, large)
        foreground &= ~border_background(rgb.min(2) >= 245)
        method = "border_connected_black"
    else:
        labels = np.full(alpha.shape, cv2.GC_PR_BGD, np.uint8)
        initial = alpha >= 128
        if settings.get("edge_preservation", False) and not settings.get(
            "discard_initial", False
        ):
            details = connected_details(rgb, initial)
            initial |= details
        labels[
            cv2.dilate(initial.astype(np.uint8), np.ones((11, 11), np.uint8)) != 0
        ] = cv2.GC_PR_FGD
        if not settings.get("discard_initial", False):
            core = (
                cv2.erode((alpha >= 235).astype(np.uint8), np.ones((3, 3), np.uint8))
                != 0
            )
            labels[core] = cv2.GC_FGD
        h, w = alpha.shape
        margin = np.zeros(alpha.shape, bool)
        margin[:2] = margin[-2:] = True
        margin[:, :2] = margin[:, -2:] = True
        protected = (
            cv2.dilate(
                ((alpha >= 128) | keep).astype(np.uint8), np.ones((9, 9), np.uint8)
            )
            != 0
        )
        labels[margin & ~protected] = cv2.GC_BGD
        for ys, xs in (
            (slice(0, 3), slice(0, 3)),
            (slice(0, 3), slice(w - 3, w)),
            (slice(h - 3, h), slice(0, 3)),
            (slice(h - 3, h), slice(w - 3, w)),
        ):
            labels[ys, xs] = cv2.GC_BGD
        polygon = settings.get("polygon")
        if polygon:
            allowed = np.zeros(alpha.shape, np.uint8)
            pts = np.array(
                [[round(x * (w - 1)), round(y * (h - 1))] for x, y in polygon], np.int32
            )
            cv2.fillPoly(allowed, [pts], 1)
            labels[allowed == 0] = cv2.GC_BGD
        labels[keep] = cv2.GC_FGD
        labels[reject] = cv2.GC_BGD
        if not (labels == cv2.GC_FGD).any():
            raise ValueError("GrabCut cần ít nhất một nét giữ đối tượng.")
        cv2.setRNGSeed(20261210)
        cv2.grabCut(
            rgb,
            labels,
            None,
            np.zeros((1, 65)),
            np.zeros((1, 65)),
            settings.get("iterations", 5),
            cv2.GC_INIT_WITH_MASK,
        )
        foreground = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
        method = "grabcut_with_preservation_seeds"
    foreground[keep] = True
    foreground |= details
    foreground[reject] = False
    if not settings.get("discard_initial", False):
        foreground |= (alpha >= 200) & ~reject
    if settings.get("polygon"):
        allowed = np.zeros(alpha.shape, np.uint8)
        h, w = alpha.shape
        pts = np.array(
            [[round(x * (w - 1)), round(y * (h - 1))] for x, y in settings["polygon"]],
            np.int32,
        )
        cv2.fillPoly(allowed, [pts], 1)
        foreground &= allowed != 0
    # Bỏ đốm rời không thuộc đối tượng hoặc các nét giữ đã chỉ định.
    if settings.get("discard_initial", False):
        seeds = keep
    else:
        seeds = (alpha >= 128) | keep
    joined = cv2.morphologyEx(
        foreground.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    _, components = cv2.connectedComponents(joined, 8)
    retained = np.unique(components[seeds & foreground])
    foreground &= np.isin(components, retained[retained != 0])
    final = foreground.astype(np.uint8) * 255
    fraction = float(foreground.mean())
    qa = dict(
        method=method,
        foreground_fraction=fraction,
        white_border=white,
        black_border=black,
        preservation_seeds_kept=bool(foreground[keep].all()),
        initial_core_kept=(
            float(foreground[alpha >= 235].mean()) if (alpha >= 235).any() else None
        ),
        numeric_valid=0.005 < fraction < 0.995,
        review_status="pending_visual_review",
    )
    return Image.fromarray(final), qa


def apply_mask(image, alpha):
    return Image.composite(
        image.convert("RGB"), Image.new("RGB", image.size, "white"), alpha.convert("L")
    )
