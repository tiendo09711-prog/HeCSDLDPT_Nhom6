"""Hai cấu hình tiền xử lý độc lập, dùng chung bộ trích và công thức truy hồi."""

from copy import deepcopy
from processing.features import CONFIG

PROFILE_NAMES = {"original": "Ảnh gốc", "segmented": "Tách nền theo mô hình"}


def config_for_profile(profile="original"):
    if profile not in PROFILE_NAMES:
        raise ValueError("Cấu hình tiền xử lý không hợp lệ.")
    config = deepcopy(CONFIG)
    revision = config["visual"].pop("reviewed_gallery_revision", None)
    config["visual"]["background_removal"]["enabled"] = profile == "segmented"
    # Giữ ROI cũ ở nhánh gốc; nhánh mới đã dùng mặt nạ pixel nên không đoán ROI lần nữa.
    if profile == "segmented":
        if revision:
            config["visual"]["background_removal"]["gallery_revision"] = revision
        config["visual"]["query_region"]["enabled"] = False
        config["visual"].pop("descriptor_source_snapshot", None)
        config["visual"].pop("descriptor_source_proof", None)
    return config
