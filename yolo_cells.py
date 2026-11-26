"""Phát hiện từng món trên poster menu bằng YOLO-World (zero-shot, không cần train).

YOLO chỉ dùng cho bước TÌM VỊ TRÍ món (ảnh món ăn). Tên/giá vẫn do VLM đọc.
Kết quả: danh sách ô theo thứ tự đọc, mỗi ô có
  - dish_bbox: box ảnh món do YOLO phát hiện
  - bbox:      ô món ước lượng (gồm cả vùng tên/giá), chia theo trung điểm giữa các món kề nhau
"""
from pathlib import Path

import numpy as np

MODELS_DIR = Path(__file__).resolve().parent / "models"
YOLO_WEIGHTS = MODELS_DIR / "yolov8s-worldv2.pt"
CLASSES = [
    "food dish", "bowl of food", "plate of food", "food in a plastic box", "sandwich",
    "snacks in plastic bags", "shredded dried meat", "fried pork rinds", "food",
]

_model = None


def _get_model():
    global _model
    if _model is None:
        from ultralytics import YOLOWorld  # import chậm (torch) -> chỉ nạp khi cần
        import ultralytics.nn.text_model as text_model

        # YOLO-World cần CLIP (ViT-B-32.pt) để mã hoá tên lớp; mặc định ultralytics tìm ở "./weights/clip"
        # theo thư mục đang chạy lệnh -> trỏ cố định vào models/ để chạy từ đâu cũng không tải lại 338 MB
        text_model.WEIGHTS_DIR = MODELS_DIR

        _model = YOLOWorld(str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolov8s-worldv2.pt")
        _model.set_classes(CLASSES)
    return _model


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b) -> float:
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def _cluster_1d(values: list[float], tol: float) -> list[int]:
    """Gom các giá trị gần nhau (cách < tol) thành cụm; trả nhãn cụm theo thứ tự tăng dần."""
    order = np.argsort(values)
    labels = [0] * len(values)
    cid, last = 0, None
    for i in order:
        if last is not None and values[i] - last > tol:
            cid += 1
        labels[i] = cid
        last = values[i]
    return labels


def detect_dishes(img_bgr, conf: float = 0.12) -> list[list[float]]:
    """Box ảnh món [x1,y1,x2,y2] sau khi lọc nhiễu."""
    res = _get_model().predict(img_bgr, conf=conf, iou=0.5, agnostic_nms=True, verbose=False)[0]
    boxes = [b for b in res.boxes.xyxy.tolist()]
    if not boxes:
        return []

    # 1) Bỏ box nằm gần như lọt trong box lớn hơn (một phần của cùng món: quả trứng, chén nước chấm...)
    boxes.sort(key=_area, reverse=True)
    kept: list[list[float]] = []
    for b in boxes:
        if any(_inter(b, k) >= 0.7 * _area(b) for k in kept):
            continue
        kept.append(b)

    # 2) Bỏ box quá nhỏ so với món điển hình (món phụ trang trí, chi tiết lẻ)
    med = float(np.median([_area(b) for b in kept]))
    kept = [b for b in kept if _area(b) >= 0.4 * med]
    if len(kept) < 3:
        return kept

    # 3) Bỏ box đứng lẻ 1 mình trên 1 hàng mà không thẳng cột nào (logo, hình minh hoạ ở header)
    med_w = float(np.median([b[2] - b[0] for b in kept]))
    med_h = float(np.median([b[3] - b[1] for b in kept]))
    cx = [(b[0] + b[2]) / 2 for b in kept]
    cy = [(b[1] + b[3]) / 2 for b in kept]
    rows = _cluster_1d(cy, 0.5 * med_h)
    cols = _cluster_1d(cx, 0.5 * med_w)
    row_sizes = {r: rows.count(r) for r in set(rows)}
    col_sizes = {c: cols.count(c) for c in set(cols)}
    if max(row_sizes.values()) >= 2:
        kept = [
            b for b, r, c in zip(kept, rows, cols)
            if not (row_sizes[r] == 1 and col_sizes[c] == 1)
        ]
    return kept


def _bounds(centers: list[float], lo_limit: float, hi_limit: float, half_default: float) -> list[tuple[float, float]]:
    """Biên mỗi phần tử theo trục: trung điểm với hàng xóm; 2 đầu nới bằng nửa khoảng cách trung bình."""
    order = np.argsort(centers)
    cs = [centers[i] for i in order]
    gaps = np.diff(cs)
    half = float(np.median(gaps)) / 2 if len(gaps) else half_default
    out = [None] * len(centers)
    for k, i in enumerate(order):
        lo = (cs[k - 1] + cs[k]) / 2 if k > 0 else cs[k] - half
        hi = (cs[k] + cs[k + 1]) / 2 if k < len(cs) - 1 else cs[k] + half
        out[i] = (max(lo_limit, lo), min(hi_limit, hi))
    return out


def build_cells_from_dishes(dishes: list[list[float]], img_w: int, img_h: int) -> list[dict]:
    """Xếp món theo hàng/cột và ước lượng ô (gồm cả tên/giá) cho từng món.
    Hàng được tính RIÊNG trong từng cột nên vẫn đúng khi các cột lệch nhau (vd ảnh chụp màn hình)."""
    if not dishes:
        return []
    med_w = float(np.median([b[2] - b[0] for b in dishes]))
    med_h = float(np.median([b[3] - b[1] for b in dishes]))
    cx = [(b[0] + b[2]) / 2 for b in dishes]
    cy = [(b[1] + b[3]) / 2 for b in dishes]

    col_lbl = _cluster_1d(cx, 0.5 * med_w)
    col_centers = {c: float(np.mean([x for x, l in zip(cx, col_lbl) if l == c])) for c in set(col_lbl)}
    col_ids = sorted(col_centers)
    col_x = _bounds([col_centers[c] for c in col_ids], 0, img_w, med_w * 0.75)
    col_range = dict(zip(col_ids, col_x))

    y_range: dict[int, tuple[float, float]] = {}
    for c in col_ids:
        idxs = [i for i, l in enumerate(col_lbl) if l == c]
        for i, yr in zip(idxs, _bounds([cy[i] for i in idxs], 0, img_h, med_h * 0.75)):
            y_range[i] = yr

    row_lbl = _cluster_1d(cy, 0.5 * med_h)
    items = sorted(range(len(dishes)), key=lambda i: (row_lbl[i], cx[i]))
    cells = []
    for n, i in enumerate(items, start=1):
        (x1, x2), (y1, y2) = col_range[col_lbl[i]], y_range[i]
        cells.append({
            "cell_id": n,
            "row": row_lbl[i] + 1,
            "col": col_ids.index(col_lbl[i]) + 1,
            "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
            "dish_bbox": [int(round(v)) for v in dishes[i]],
        })
    return cells


def detect_cells(img_bgr, min_dishes: int = 2) -> list[dict] | None:
    """Ô món từ YOLO; None nếu YOLO không đủ tin cậy (để quay về cách chia lưới)."""
    h, w = img_bgr.shape[:2]
    dishes = detect_dishes(img_bgr)
    if len(dishes) < min_dishes:
        return None
    return build_cells_from_dishes(dishes, w, h)
