"""Đọc nét đánh dấu của khách trên ảnh menu và tính tổng tiền.

Luồng (theo sơ đồ: init menu -> xử lý nét -> map ô -> tổng tiền):
1. Nhận ra ảnh đơn hàng thuộc menu nào: so khớp đặc trưng ORB với từng poster gốc, tìm homography
   (chịu được ảnh chụp màn hình bị cắt/lệch, phóng to/thu nhỏ).
2. Tách nét khách vẽ: ảnh đơn hàng TRỪ poster gốc đã căn khớp -> phần chênh lệch chính là nét vẽ
   (không phụ thuộc màu bút, kể cả bút trắng).
3. Map nét vào ô món theo vị trí (bbox ô trong từ điển menu `menus.json`).
   Tên món + giá lấy từ từ điển, KHÔNG cho VLM đọc lại tên.
4. Nhận dạng nét của từng ô: chữ số -> số lượng; khoanh / tick -> số lượng 1 (VLM chỉ nhìn nét đã tách).
5. Tổng tiền = Σ giá × số lượng.
"""
import base64
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from openai import OpenAI

from grid_extract import cell_price_options, imread, imwrite
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

BASE_DIR = Path(__file__).resolve().parent
MENU_JSON = BASE_DIR / "menus.json"
POSTERS_DIR = BASE_DIR / "data" / "posters"
VLM_MODEL = os.environ.get("VLM_MODEL", "gpt-4.1")
# Cách vẽ ảnh nét gửi VLM: "auto", "mask" (mask nhị phân), "gray" (theo mức chênh màu thật), "none" (chỉ ảnh gốc)
STROKE_RENDER = os.environ.get("STROKE_RENDER", "auto")  # auto: bút sáng màu -> gray, bút màu -> mask

MIN_INLIERS = 60          # dưới mức này coi như không nhận ra menu
DIFF_THRESHOLD = 38.0     # ngưỡng chênh lệch màu (Lab) chắc chắn là nét vẽ
DIFF_WEAK = 22.0          # ngưỡng yếu: chỉ giữ khi nối liền với nét chắc chắn (bút trắng, nét mờ)
MIN_MARK_AREA = 0.0015    # diện tích tối thiểu của 1 nét, tính theo tỉ lệ diện tích ảnh


def _sampling_kwargs() -> dict:
    if VLM_MODEL.startswith(("gpt-5", "o3", "o4")):
        return {"reasoning_effort": os.environ.get("VLM_REASONING", "low")}
    return {"temperature": 0}


# ---------------------------------------------------------------- 1. nhận menu + căn khớp
class MenuIndex:
    def __init__(self, menu_json: Path = MENU_JSON, posters_dir: Path = POSTERS_DIR):
        data = json.loads(menu_json.read_text(encoding="utf-8"))
        self.orb = cv2.ORB_create(4000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.menus = {}
        for m in data:
            img = imread(str(posters_dir / m["image"]))
            if img is None or not m.get("cells"):
                continue
            kp, des = self.orb.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
            self.menus[m["image"]] = {"img": img, "cells": m["cells"], "kp": kp, "des": des}

    def match(self, order_bgr):
        """Trả (tên poster, homography poster->ảnh đơn, số inlier) của poster khớp nhất."""
        kp_o, des_o = self.orb.detectAndCompute(cv2.cvtColor(order_bgr, cv2.COLOR_BGR2GRAY), None)
        best = (None, None, 0)
        if des_o is None:
            return best
        for name, m in self.menus.items():
            pairs = self.bf.knnMatch(m["des"], des_o, k=2)
            good = [a for a, b in (p for p in pairs if len(p) == 2) if a.distance < 0.75 * b.distance]
            if len(good) < 10:
                continue
            src = np.float32([m["kp"][g.queryIdx].pt for g in good])
            dst = np.float32([kp_o[g.trainIdx].pt for g in good])
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
            n = int(inl.sum()) if inl is not None else 0
            if H is not None and n > best[2]:
                best = (name, H, n)
        return best


# ---------------------------------------------------------------- 2. tách nét vẽ
def extract_mark_mask(order_bgr, poster_bgr, H) -> np.ndarray:
    """Mask nét khách vẽ (toạ độ ảnh đơn hàng): chênh lệch màu giữa ảnh đơn và poster đã căn khớp."""
    h, w = order_bgr.shape[:2]
    warped = cv2.warpPerspective(poster_bgr, H, (w, h))
    valid = cv2.warpPerspective(np.full(poster_bgr.shape[:2], 255, np.uint8), H, (w, h))
    valid = cv2.erode(valid, np.ones((7, 7), np.uint8))

    a = cv2.GaussianBlur(cv2.cvtColor(order_bgr, cv2.COLOR_BGR2LAB).astype(np.float32), (5, 5), 0)
    b = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32), (5, 5), 0)
    diff = np.sqrt(((a - b) ** 2).sum(axis=2))
    diff[valid == 0] = 0

    # Ngưỡng kép (kiểu Canny): điểm chênh mạnh chắc chắn là nét; điểm chênh yếu chỉ giữ khi nối liền với
    # điểm chênh mạnh. Cần cho bút trắng trên nền sáng (chênh màu thấp, nét dễ bị đứt nếu chỉ dùng 1 ngưỡng).
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    strong = cv2.morphologyEx(((diff > DIFF_THRESHOLD) * 255).astype(np.uint8), cv2.MORPH_OPEN, k5)
    weak = cv2.morphologyEx(((diff > DIFF_WEAK) * 255).astype(np.uint8), cv2.MORPH_OPEN, k5)
    n, lbl = cv2.connectedComponents(weak)
    keep_ids = np.unique(lbl[(strong > 0) & (lbl > 0)])
    mask = np.isin(lbl, keep_ids).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros_like(mask)
    min_area = MIN_MARK_AREA * h * w
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lbl == i] = 255
    return keep


# ---------------------------------------------------------------- 3. map nét vào ô
N_RAYS = 36
RING_COVERAGE = 0.7       # tỉ lệ hướng (trong số tia hợp lệ) chạm nét để coi là ô được khoanh
RING_MAX_GAP = 6          # khoảng hở liên tiếp tối đa (số tia, 6 tia = 60°)


def assign_marks_poster(mask, H, cells: list[dict], poster_shape, order_shape) -> dict[int, np.ndarray]:
    """Gán nét cho ô, làm trong TOẠ ĐỘ POSTER. Trả {cell_id: mask nét của ô (toạ độ poster)}.

    - Vòng khoanh: phóng N_RAYS tia từ tâm ô; ô được khoanh nếu gần như mọi hướng đều chạm nét và không có
      khoảng hở lớn. Chịu được vòng bị đứt nét, và vòng bị ảnh cắt mất 1 phần (tia đi ra ngoài vùng ảnh thì bỏ
      qua). Chỉ tính nét có tâm khung bao nằm quanh chính ô đó -> vòng khoanh của ô bên cạnh không bị tính.
    - Nét còn lại (chữ số, dấu tick...): gán cho ô chứa tâm khung bao của nét."""
    ph, pw = poster_shape[:2]
    oh, ow = order_shape[:2]
    Hinv = np.linalg.inv(H)
    mask_p = cv2.warpPerspective(mask, Hinv, (pw, ph), flags=cv2.INTER_NEAREST)
    valid_p = cv2.warpPerspective(np.full((oh, ow), 255, np.uint8), Hinv, (pw, ph), flags=cv2.INTER_NEAREST)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask_p)
    centers = {i: (stats[i, 0] + stats[i, 2] / 2, stats[i, 1] + stats[i, 3] / 2) for i in range(1, n)}

    def near_cell(i, c, grow=0.15):
        x1, y1, x2, y2 = c["bbox"]
        gx, gy = (x2 - x1) * grow, (y2 - y1) * grow
        cx, cy = centers[i]
        return x1 - gx <= cx <= x2 + gx and y1 - gy <= cy <= y2 + gy

    # 1 nét có thể thuộc NHIỀU ô được khoanh (vd 2 vòng khoanh chạm nhau thành 1 nét liền)
    ring_owner: dict[int, set] = {}
    for c in cells:
        x1, y1, x2, y2 = c["bbox"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        R = 0.7 * max(x2 - x1, y2 - y1)
        hits = []          # True/False/None (None = tia ra ngoài ảnh trước khi chạm nét)
        hit_comps = set()
        for k in range(N_RAYS):
            ang = 2 * np.pi * k / N_RAYS
            dx, dy = np.cos(ang), np.sin(ang)
            res = False
            for t in np.arange(0.05 * R, R, 1.0):
                x, y = int(round(cx + dx * t)), int(round(cy + dy * t))
                if not (0 <= x < pw and 0 <= y < ph) or valid_p[y, x] == 0:
                    res = None
                    break
                i = lbl[y, x]
                if i and near_cell(i, c):
                    res = True
                    hit_comps.add(i)
            hits.append(res)
        valid = [h for h in hits if h is not None]
        if len(valid) < N_RAYS // 3:
            continue
        coverage = sum(valid) / len(valid)
        gap = run = 0
        for h in hits + hits:  # vòng tròn -> duyệt 2 lần để bắt khoảng hở vắt qua đầu/cuối
            run = run + 1 if h is False else 0
            gap = max(gap, run)
        if coverage >= RING_COVERAGE and gap <= RING_MAX_GAP:
            for i in hit_comps:
                ring_owner.setdefault(i, set()).add(c["cell_id"])

    owner: dict[int, set] = dict(ring_owner)
    for i in range(1, n):
        if i in owner:
            continue
        cx, cy = centers[i]
        inside = [c for c in cells if c["bbox"][0] <= cx <= c["bbox"][2] and c["bbox"][1] <= cy <= c["bbox"][3]]
        if inside:
            owner[i] = {inside[0]["cell_id"]}

    by_id = {c["cell_id"]: c for c in cells}
    out: dict[int, np.ndarray] = {}
    for i, cids in owner.items():
        comp = (lbl == i).astype(np.uint8) * 255
        for cid in cids:
            part = comp
            if len(cids) > 1:  # nét dùng chung nhiều ô -> mỗi ô chỉ lấy phần nét quanh ô đó
                x1, y1, x2, y2 = by_id[cid]["bbox"]
                gx, gy = int((x2 - x1) * 0.35), int((y2 - y1) * 0.35)
                part = np.zeros_like(comp)
                ys, ye, xs, xe = max(0, y1 - gy), min(ph, y2 + gy), max(0, x1 - gx), min(pw, x2 + gx)
                part[ys:ye, xs:xe] = comp[ys:ye, xs:xe]
            out[cid] = part if cid not in out else cv2.bitwise_or(out[cid], part)
    return out


# ---------------------------------------------------------------- 4. nhận dạng nét
DIGIT_HINT = (
    "Kiểu viết số của người Việt: số 1 thường có MÓC DÀI chéo ở đầu và GẠCH NGANG ở chân, trông như chữ "
    "'Λ' hoặc '1' có đế -> vẫn là 1, KHÔNG phải 2 hay 4. Nét móc có thể chạm vào gạch chân tạo thành HÌNH TAM "
    "GIÁC KHÉP KÍN (nét tô dày còn lỗ trống bên trong) -> vẫn là 1.\n"
    "Cách phân biệt 1 và 4: ở số 4 nét đứng kéo dài XUỐNG DƯỚI nét ngang (nét ngang cắt ngang thân số, ở khoảng "
    "giữa chiều cao). Ở số 1 có đế, nét ngang nằm Ở ĐÁY, không có phần nét nào thò xuống dưới nét ngang.\n"
    "Số 2 có phần trên CONG TRÒN như móc câu rồi mới tới nét ngang ở đáy. Số 3 có thể viết đầu phẳng (như 'Ʒ').\n"
)

RECOG_PROMPT = (
    "Khách hàng vẽ tay lên một ô món trong menu để đặt món. Ảnh 1 là NÉT VẼ TAY đã được tách riêng "
    "(màu đen trên nền trắng). Ảnh 2 là ảnh gốc của vùng đó trên menu (nét vẽ có màu).\n"
    "Phân loại nét vẽ:\n"
    "- 'number': chữ số viết tay (số lượng muốn đặt). Đọc giá trị số.\n"
    "- 'circle': vòng khoanh quanh món.\n"
    "- 'tick': dấu tích (✓).\n"
    "- 'cross': dấu X / gạch xoá.\n"
    "- 'other': nét khác.\n"
    "Lưu ý phân biệt chữ số '1' (nét đứng, có thể có móc trên và gạch chân) với dấu tích ✓ "
    "(nét ngắn đi xuống rồi nét dài đi lên chéo sang phải). Nếu vừa khoanh vừa có chữ số thì type='number'.\n"
    + DIGIT_HINT +
    'Chỉ trả về JSON: {"mark_type": "number|circle|tick|cross|other", "number": <số nguyên hoặc null>}'
)


def _b64_part(img) -> dict:
    ok, buf = cv2.imencode(".png", img)
    return {"type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode(), "detail": "high"}}


def stroke_strength(order_p, poster_bgr) -> np.ndarray:
    """Mức chênh màu (Lab) giữa ảnh đơn (đã đưa về khung poster) và poster, KHÔNG làm mờ:
    dùng để vẽ ảnh nét gửi VLM với đúng độ dày nét và giữ lỗ trống bên trong chữ số."""
    a = cv2.cvtColor(order_p, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(poster_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return np.sqrt(((a - b) ** 2).sum(axis=2))


def _is_light_ink(order_bgr, cell_mask) -> bool:
    """Bút trắng / sáng màu: sáng và gần như không có màu. Với loại bút này mask nhị phân bị phình
    (viền sáng quanh nét cũng vượt ngưỡng) nên lấp mất lỗ trong chữ số."""
    lab = cv2.cvtColor(order_bgr, cv2.COLOR_BGR2LAB)
    px = lab[cv2.erode(cell_mask, np.ones((5, 5), np.uint8)) > 0]
    if len(px) < 20:
        return False
    L, a, b = np.median(px[:, 0]), np.median(px[:, 1]), np.median(px[:, 2])
    return L > 200 and abs(a - 128) < 15 and abs(b - 128) < 15


def _mark_crops(order_bgr, cell_mask, pad: float = 0.15, min_side: int = 384, strength=None):
    ys, xs = np.nonzero(cell_mask)
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    px, py = int((x2 - x1) * pad) + 4, int((y2 - y1) * pad) + 4
    h, w = cell_mask.shape
    x1, y1, x2, y2 = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
    mode = STROKE_RENDER
    if mode == "auto":
        mode = "gray" if (strength is not None and _is_light_ink(order_bgr, cell_mask)) else "mask"
    if mode == "gray" and strength is not None:
        # Vẽ nét theo mức chênh màu thật, chỉ trong vùng quanh mask: giữ đúng độ dày nét và lỗ trống bên trong
        # chữ số (mask nhị phân bị phình, lấp lỗ -> số 1 có móc chạm đế trông như số 4)
        near = cv2.dilate(cell_mask, np.ones((5, 5), np.uint8))[y1:y2, x1:x2] > 0
        d = np.clip((strength[y1:y2, x1:x2] - DIFF_WEAK) * 6, 0, 255)
        d[~near] = 0
        strokes = cv2.cvtColor((255 - d).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        strokes = np.full((y2 - y1, x2 - x1, 3), 255, np.uint8)
        strokes[cell_mask[y1:y2, x1:x2] > 0] = (0, 0, 0)
    photo = order_bgr[y1:y2, x1:x2]
    s = max(1.0, min_side / max(1, min(y2 - y1, x2 - x1)))
    if s > 1:
        size = (int((x2 - x1) * s), int((y2 - y1) * s))
        strokes = cv2.resize(strokes, size, interpolation=cv2.INTER_CUBIC if mode == "gray" else cv2.INTER_NEAREST)
        photo = cv2.resize(photo, size, interpolation=cv2.INTER_CUBIC)
    return strokes, photo


def recognize_mark(client: OpenAI, order_bgr, cell_mask, strength=None) -> dict:
    strokes, photo = _mark_crops(order_bgr, cell_mask, strength=strength)
    resp = client.chat.completions.create(
        model=VLM_MODEL,
        **_sampling_kwargs(),
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": [
            {"type": "text", "text": RECOG_PROMPT},
            {"type": "text", "text": "Ảnh 1 (nét đã tách):"}, _b64_part(strokes),
            {"type": "text", "text": "Ảnh 2 (ảnh gốc):"}, _b64_part(photo),
        ]}],
    )
    return _parse_mark(json.loads(resp.choices[0].message.content or "{}"))


BATCH_PROMPT = (
    "Khách hàng vẽ tay lên các ô món trong menu để đặt món. Mỗi ô đánh dấu có 2 ảnh: NÉT VẼ đã tách riêng "
    "(đen trên nền trắng) và ẢNH GỐC vùng đó (nét vẽ có màu). Tất cả nét do CÙNG MỘT NGƯỜI vẽ: hãy so sánh các "
    "nét với nhau (vd số 1 và số 2 của cùng người viết) để đọc cho nhất quán.\n"
    "Với mỗi ô, phân loại: 'number' (chữ số viết tay = số lượng, đọc giá trị), 'circle' (khoanh), "
    "'tick' (dấu tích ✓), 'cross' (dấu X), 'other'. Nếu vừa khoanh vừa có chữ số thì 'number'.\n"
    "Phân biệt chữ số '1' với dấu tích ✓ (nét ngắn đi xuống rồi nét dài đi lên chéo sang phải).\n"
    + DIGIT_HINT +
    'Chỉ trả về JSON: {{"marks": [{{"cell": <số ô>, "mark_type": "...", "number": <số nguyên hoặc null>}}, ...]}} '
    "cho đủ các ô: {cells}."
)


def _parse_mark(data: dict) -> dict:
    mtype = data.get("mark_type") if data.get("mark_type") in {"number", "circle", "tick", "cross", "other"} else "other"
    num = data.get("number")
    try:
        num = int(num) if num is not None else None
    except (TypeError, ValueError):
        num = None
    return {"mark_type": mtype, "number": num}


def recognize_marks_batch(client: OpenAI, order_bgr, marked: dict[int, np.ndarray], strength=None) -> dict[int, dict]:
    """Nhận dạng nét của tất cả ô trong 1 đơn bằng 1 lần gọi: cùng một người viết nên VLM so được
    nét số 1 / số 2... của chính người đó với nhau (đọc 1 ô riêng lẻ hay nhầm '1' kiểu có móc thành 2/4)."""
    content = [{"type": "text", "text": BATCH_PROMPT.format(cells=sorted(marked))}]
    for cid in sorted(marked):
        strokes, photo = _mark_crops(order_bgr, marked[cid], min_side=256, strength=strength)
        if STROKE_RENDER != "none":
            content += [{"type": "text", "text": f"Ô {cid} - nét đã tách:"}, _b64_part(strokes)]
        content += [{"type": "text", "text": f"Ô {cid} - ảnh gốc:"}, _b64_part(photo)]
    resp = client.chat.completions.create(
        model=VLM_MODEL, **_sampling_kwargs(), response_format={"type": "json_object"},
        messages=[{"role": "user", "content": content}],
    )
    data = json.loads(resp.choices[0].message.content or "{}")
    out = {}
    for m in data.get("marks") or []:
        try:
            out[int(m.get("cell"))] = _parse_mark(m)
        except (TypeError, ValueError):
            continue
    return out


# ---------------------------------------------------------------- 5. ghép lại + tổng tiền
def read_order(client: OpenAI, index: MenuIndex, img_path: Path, vis_out: Path | None = None,
               match: tuple | None = None) -> dict:
    """match: kết quả index.match(ảnh) đã tính sẵn (để khỏi chạy ORB 2 lần khi gọi từ process_order)."""
    order = imread(str(img_path))
    if order is None:
        raise FileNotFoundError(img_path)
    menu_name, H, inliers = match if match is not None else index.match(order)
    if menu_name is None or inliers < MIN_INLIERS:
        return {"image": img_path.name, "menu": None, "match_inliers": inliers, "items": [],
                "total_vnd": 0, "needs_check": True, "note": "Không nhận ra menu"}

    menu = index.menus[menu_name]
    poster = menu["img"]
    ph, pw = poster.shape[:2]
    mask = extract_mark_mask(order, poster, H)
    marked = assign_marks_poster(mask, H, menu["cells"], poster.shape, order.shape)
    # Đưa ảnh đơn hàng về khung poster để crop nét theo đúng toạ độ ô
    order_p = cv2.warpPerspective(order, np.linalg.inv(H), (pw, ph))
    strength = stroke_strength(order_p, poster)
    cells = {c["cell_id"]: c for c in menu["cells"]}

    def job(cid):
        try:
            return cid, recognize_mark(client, order_p, marked[cid], strength)
        except Exception as e:
            print(f"   [!] Lỗi nhận dạng nét ô {cid}: {e}")
            return cid, {"mark_type": "other", "number": None}

    recog = {}
    if marked:
        try:
            recog = recognize_marks_batch(client, order_p, marked, strength)
        except Exception as e:
            print(f"   [!] Lỗi nhận dạng nét cả đơn: {e}")
    missing = [cid for cid in sorted(marked) if cid not in recog]
    with ThreadPoolExecutor(max_workers=4) as ex:
        recog.update(dict(ex.map(job, missing)))

    items, needs_check = [], False
    for cid in sorted(marked):
        c, r = cells[cid], recog[cid]
        qty = r["number"] if r["mark_type"] == "number" and r["number"] and r["number"] > 0 else 1
        # Dấu X: khách Việt hay dùng để CHỌN món, nhưng cũng có thể là gạch xoá -> vẫn tính, gắn cờ kiểm tra
        opts = cell_price_options(c)
        # Món có nhiều mức giá: nét khoanh/số không cho biết khách chọn mức nào -> tạm tính mức thấp nhất, gắn cờ
        flag = (r["mark_type"] in {"other", "cross"} or (r["mark_type"] == "number" and not r["number"])
                or c.get("price_vnd") is None or len(opts) > 1)
        needs_check |= flag
        items.append({
            "cell_id": cid,
            "name": c.get("name"),
            "price_vnd": c.get("price_vnd"),
            "price_options_vnd": opts,
            "qty": qty,
            "mark_type": r["mark_type"],
            "subtotal_vnd": (c.get("price_vnd") or 0) * qty,
        })

    if vis_out:
        vis = order_p.copy()
        allm = np.zeros((ph, pw), np.uint8)
        for m in marked.values():
            allm = cv2.bitwise_or(allm, m)
        vis[allm > 0] = (0, 0, 255)
        for c in menu["cells"]:
            x1, y1, x2, y2 = c["bbox"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0) if c["cell_id"] in marked else (170, 170, 170), 2)
            it = next((it for it in items if it["cell_id"] == c["cell_id"]), None)
            if it:
                cv2.putText(vis, f"x{it['qty']}", (x1 + 6, y1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        vis_out.parent.mkdir(parents=True, exist_ok=True)
        imwrite(str(vis_out), vis)

    return {
        "image": img_path.name,
        "menu": menu_name,
        "match_inliers": inliers,
        "items": items,
        "total_vnd": sum(it["subtotal_vnd"] for it in items),
        "needs_check": needs_check,
    }


def main():
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Thiếu biến môi trường OPENAI_API_KEY")
    client = OpenAI()
    index = MenuIndex()
    imgs = sorted(p for p in (BASE_DIR / "data" / "phone_annotated").glob("*")
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    results = []
    for p in imgs:
        res = read_order(client, index, p, vis_out=BASE_DIR / "outputs" / "vis_debug" / "marks" / p.name)
        flag = " [CHECK]" if res["needs_check"] else ""
        desc = ", ".join(f"#{it['cell_id']}x{it['qty']}" for it in res["items"])
        print(f"{p.name[:24]}… menu={res['menu']} | {desc} | tổng {res['total_vnd']:,}đ{flag}")
        results.append(res)
    out = BASE_DIR / "outputs" / "pred_orders.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu {out.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
