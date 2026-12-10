"""One visual method; exact top five, content-only distances."""

import numpy as np
from storage.database import load_gallery


def rank5(ids, distance):
    # Chọn đúng năm mã khác nhau theo khoảng cách; đồng hạng dùng image_id để ổn định.
    if len(ids) < 5:
        raise ValueError("Kho không đủ 5 ứng viên hợp lệ.")
    if len(set(ids)) != len(ids):
        raise ValueError("Ứng viên bị trùng ID.")
    if np.asarray(distance).shape != (len(ids),) or not np.isfinite(distance).all():
        raise ValueError("Điểm không hữu hạn hoặc không khớp ứng viên.")
    return np.lexsort((np.asarray(ids), np.asarray(distance)))[:5]


def search(
    data, mode=None, gallery=None, exclude_self=True, exclude_group=True, persist=True
):
    # Giữ API E1 hiện tại và chuyển truy vấn tới phương pháp thị giác kết hợp.
    from search.visual_retrieval import search_visual

    if mode not in (None, "E1"):
        raise ValueError("Hệ thống chỉ dùng phương pháp đặc trưng thị giác kết hợp.")
    return search_visual(
        data,
        gallery if gallery is not None else load_gallery(),
        exclude_self,
        exclude_group,
        persist,
    )
