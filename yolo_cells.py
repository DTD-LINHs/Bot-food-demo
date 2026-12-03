"""Phát hiện từng món trên poster menu bằng YOLO-World (zero-shot, không cần train).

YOLO chỉ dùng cho bước TÌM VỊ TRÍ món (ảnh món ăn). Tên/giá vẫn do VLM đọc.
Kết quả: danh sách ô theo thứ tự đọc, mỗi ô có
  - dish_bbox: box ảnh món do YOLO phát hiện
  - bbox:      ô món ước lượng (gồm cả vùng tên/giá), chia theo trung điểm giữa các món kề nhau
"""
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent / "models"
YOLO_WEIGHTS = MODELS_DIR / "yolov8s-worldv2.pt"
CLASSES = [
    "food dish", "bowl of food", "plate of food", "food in a plastic box", "sandwich",
    "snacks in plastic bags", "shredded dried meat", "fried pork rinds", "food",
    # đồ khô / bánh đóng túi nilon (menu bánh giòn, bánh kẹo): YOLO hay bỏ sót nếu chỉ có lớp "đĩa đồ ăn"
    "snack in a plastic bag", "crackers in a plastic bag", "packaged food", "rice crackers",
    "dried food in plastic wrap", "food photo",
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


def _fill_grid_gaps(kept: list[list[float]], weak: list[list[float]]) -> list[list[float]]:
    """Poster menu xếp theo lưới: nhận thêm box độ tin cậy THẤP nếu cùng cỡ với các món đã chắc chắn
    và thẳng hàng HOẶC thẳng cột với chúng, không chồng lên món đã có (vd bánh đóng túi nilon, YOLO chỉ 0.04-0.1)."""
    if len(kept) < 2:
        return kept
    med_w = float(np.median([b[2] - b[0] for b in kept]))
    med_h = float(np.median([b[3] - b[1] for b in kept]))
    med_a = med_w * med_h
    out = list(kept)
    for b in sorted(weak, key=_area, reverse=True):
        a = _area(b)
        if not (0.5 * med_a <= a <= 2.0 * med_a):
            continue
        if any(_inter(b, k) >= 0.3 * min(a, _area(k)) for k in out):
            continue
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        same_row = any(abs(cy - (k[1] + k[3]) / 2) < 0.35 * med_h for k in kept)
        same_col = any(abs(cx - (k[0] + k[2]) / 2) < 0.35 * med_w for k in kept)
        if same_row or same_col:
            out.append(b)
    return out


def detect_dishes(img_bgr, conf: float = 0.12, weak_conf: float = 0.03) -> list[list[float]]:
    """Box ảnh món [x1,y1,x2,y2] sau khi lọc nhiễu."""
    res = _get_model().predict(img_bgr, conf=weak_conf, iou=0.5, agnostic_nms=True, verbose=False)[0]
    all_boxes = list(zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()))
    boxes = [b for b, c in all_boxes if c >= conf]
    weak = [b for b, c in all_boxes if c < conf]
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
        return _fill_grid_gaps(kept, weak)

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
    return _fill_grid_gaps(kept, weak)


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


def detect_tiles(img_bgr, debug=False):
    """Cách thứ 2, không dùng YOLO: khung ảnh món = vùng chữ nhật lớn khác màu NỀN TRƠN của poster
    (vd menu bánh phồng: cả gói bánh là 1 món, YOLO lại bắt các chi tiết trong gói). None nếu không ra lưới đều."""
    h0, w0 = img_bgr.shape[:2]
    s = 900 / max(h0, w0)
    img = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img_bgr.copy()
    s = min(s, 1.0)
    h, w = img.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(3, int(0.015 * min(h, w)))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    diff = np.linalg.norm(lab - bg, axis=2)
    fg = (diff > 18).astype(np.uint8)
    k = max(3, int(0.006 * min(h, w)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((k * 2 + 1, k * 2 + 1), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    cands = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw * bh < 0.012 * w * h or bw > 0.9 * w or bh > 0.9 * h:
            continue
        fill = area / float(bw * bh)
        if fill < 0.6:
            continue
        cands.append([x, y, x + bw, y + bh, fill])
    if debug:
        print("cands", [[int(v) for v in c[:4]] + [round(c[4], 2)] for c in cands])
    if len(cands) < 2:
        return None
    # giữ nhóm cùng cỡ: diện tích & tỉ lệ khung gần trung vị
    areas = [(c[2] - c[0]) * (c[3] - c[1]) for c in cands]
    med_a = float(np.median(sorted(areas)[len(areas) // 2:]))  # trung vị nửa lớn
    asp = [(c[2] - c[0]) / (c[3] - c[1]) for c in cands]
    kept = [c for c, a, r in zip(cands, areas, asp) if 0.45 * med_a <= a <= 2.2 * med_a]
    if len(kept) < 2:
        return None
    med_r = float(np.median([(c[2] - c[0]) / (c[3] - c[1]) for c in kept]))
    kept = [c for c in kept if 0.6 * med_r <= (c[2] - c[0]) / (c[3] - c[1]) <= 1.65 * med_r]
    if len(kept) < 2:
        return None
    # lưới: mỗi khung phải chung hàng hoặc chung cột với khung khác
    mw = float(np.median([c[2] - c[0] for c in kept])); mh = float(np.median([c[3] - c[1] for c in kept]))
    cx = [(c[0] + c[2]) / 2 for c in kept]; cy = [(c[1] + c[3]) / 2 for c in kept]
    rows = _cluster_1d(cy, 0.35 * mh); cols = _cluster_1d(cx, 0.35 * mw)
    kept = [c for c, r, q in zip(kept, rows, cols) if rows.count(r) > 1 or cols.count(q) > 1]
    if len(kept) < 2:
        return None
    cover = sum((c[2] - c[0]) * (c[3] - c[1]) for c in kept) / float(w * h)
    if debug:
        print("kept", len(kept), "cover", round(cover, 2))
    if cover < 0.25:
        return None
    return [[c[0] / s, c[1] / s, c[2] / s, c[3] / s] for c in kept]


def detect_tile_cells(img_bgr) -> list[dict] | None:
    tiles = detect_tiles(img_bgr)
    if not tiles:
        return None
    h, w = img_bgr.shape[:2]
    return build_cells_from_dishes(tiles, w, h)


def detect_price_labels(img_bgr, debug=False):
    """Cách thứ 3: nhãn tên/giá ĐỎ CHỮ TRẮNG dưới mỗi ảnh món (mẫu menu có nhãn đỏ dưới mỗi món). Mỗi món đúng 1 nhãn nên không bị
    lẫn bởi hình in trên bao bì. Trả list box [x1,y1,x2,y2] (toạ độ ảnh gốc), hoặc None."""
    h0, w0 = img_bgr.shape[:2]
    s = min(1.0, 1000 / max(h0, w0))
    img = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = (((H <= 8) | (H >= 170)) & (S >= 120) & (V >= 70)).astype(np.uint8)
    white = ((S <= 60) & (V >= 190)).astype(np.uint8)
    # lấp chữ trắng nằm TRONG nhãn đỏ: đóng hình theo chiều ngang trước
    k = max(3, int(0.012 * w))
    m = cv2.morphologyEx(red, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, max(3, k // 2))))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, k // 2), max(3, k // 2))))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    cands = []
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if y < 0.07 * h:                       # banner tiêu đề + logo ớt
            continue
        if bw < 0.06 * w or bh < 0.012 * h or bw > 0.6 * w or bh > 0.12 * h:
            continue
        ar = bw / bh
        if not (1.4 <= ar <= 9):
            continue
        fill = area / float(bw * bh)
        if fill < 0.55:
            continue
        roi_w = white[y:y + bh, x:x + bw]
        wf = roi_w.mean()                      # tỉ lệ chữ trắng trong nhãn
        if not (0.04 <= wf <= 0.55):
            continue
        cands.append([x, y, x + bw, y + bh])
    if debug:
        print("cands", len(cands), cands)
    if len(cands) < 2:
        return None
    hs = [c[3] - c[1] for c in cands]; ws = [c[2] - c[0] for c in cands]
    mh, mw = float(np.median(hs)), float(np.median(ws))
    kept = [c for c in cands if 0.5 * mh <= c[3] - c[1] <= 1.9 * mh and 0.5 * mw <= c[2] - c[0] <= 1.9 * mw]
    if len(kept) < 2:
        return None
    cy = [(c[1] + c[3]) / 2 for c in kept]; cx = [(c[0] + c[2]) / 2 for c in kept]
    rows = _cluster_1d(cy, 0.6 * mh); cols = _cluster_1d(cx, 0.5 * mw)
    kept = [c for c, r, q in zip(kept, rows, cols) if rows.count(r) > 1 or cols.count(q) > 1]
    if len(kept) < 2:
        return None
    return [[c[0] / s, c[1] / s, c[2] / s, c[3] / s] for c in kept]


def detect_label_cells(img_bgr) -> list[dict] | None:
    """Ô món từ nhãn giá: ảnh món nằm NGAY TRÊN nhãn, từ đáy nhãn hàng trên xuống đáy nhãn của chính nó.
    Mỗi ô có thêm label_bbox để đọc tên/giá thẳng từ nhãn."""
    labels = detect_price_labels(img_bgr)
    if not labels:
        return None
    h, w = img_bgr.shape[:2]
    mh = float(np.median([b[3] - b[1] for b in labels]))
    row = _cluster_1d([(b[1] + b[3]) / 2 for b in labels], 0.6 * mh)
    rows = sorted(set(row), key=lambda r: min(b[1] for b, q in zip(labels, row) if q == r))
    tops = [min(b[1] for b, q in zip(labels, row) if q == r) for r in rows]
    bottoms = [max(b[3] for b, q in zip(labels, row) if q == r) for r in rows]
    photo_h = float(np.median(np.diff(tops))) - mh if len(rows) > 1 else 1.1 * float(np.median([b[2] - b[0] for b in labels]))
    pairs = []
    for b, q in zip(labels, row):
        k = rows.index(q)
        top = bottoms[k - 1] if k > 0 else max(0.0, b[1] - photo_h)
        lw = b[2] - b[0]
        pairs.append(([max(0.0, b[0] - 0.1 * lw), top, min(float(w), b[2] + 0.1 * lw), b[3]], b))
    cells = build_cells_from_dishes([d for d, _ in pairs], w, h)
    for c in cells:
        d, lab = min(pairs, key=lambda pr: sum(abs(u - v) for u, v in zip(pr[0], c["dish_bbox"])))
        c["label_bbox"] = [int(round(v)) for v in lab]
    return cells
