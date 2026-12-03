import base64
import json
import os
import re
from pathlib import Path
import cv2
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

# Model đọc ảnh (đổi qua biến môi trường VLM_MODEL). gpt-4.1 đọc tên món chính xác nhất trong các model đã thử
def imread(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread không mở được đường dẫn có dấu tiếng Việt trên Windows ('MENU BÁNH 1.png') -> đọc bytes rồi decode."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags) if data.size else None


def imwrite(path, img, params=None) -> bool:
    """Ghi ảnh, hỗ trợ đường dẫn có dấu tiếng Việt (cv2.imwrite trên Windows thì không)."""
    ext = Path(path).suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img, params or [])
    if ok:
        buf.tofile(str(path))
    return bool(ok)


VLM_MODEL = os.environ.get("VLM_MODEL", "gpt-4.1")


def _sampling_kwargs() -> dict:
    """gpt-5 / o-series là model suy luận: không nhận temperature, dùng reasoning_effort thay thế."""
    if VLM_MODEL.startswith(("gpt-5", "o3", "o4")):
        return {"reasoning_effort": os.environ.get("VLM_REASONING", "low")}
    return {"temperature": 0}

LAYOUT_PROMPT = """Bạn là bộ phân tích bố cục ảnh menu/bảng giá đồ ăn.
Hãy quan sát ảnh và xác định xem các món ăn có được xếp theo dạng lưới (hàng x cột) không.
Nếu có lưới món ăn:
- "is_grid": true
- "rows": số HÀNG món ăn = số tầng món xếp chồng từ TRÊN xuống DƯỚI (số nguyên >= 1)
- "cols": số CỘT món ăn = số món nằm cạnh nhau từ TRÁI sang PHẢI trên cùng một hàng (số nguyên >= 1)
  Hãy đếm cẩn thận, đừng nhầm lẫn hàng và cột. rows * cols phải bằng tổng số món.
- "items": danh sách TÊN TẤT CẢ các món trong lưới, theo thứ tự đọc (trái->phải, trên->dưới).
  Liệt kê đủ từng món, không gộp, không bỏ sót (dùng để kiểm tra số lượng món).
- "roi_norm": [x1, y1, x2, y2] theo tỷ lệ từ 0.0 đến 1.0 của ảnh, bao trùm TOÀN BỘ vùng món ăn KÈM THEO TÊN MÓN VÀ GIÁ CỦA TỪNG MÓN:
  + x1, x2: từ mép trái cột đầu đến mép phải cột cuối (bao gồm cả chữ tên/giá nằm ngang bên cạnh/dưới).
  + y1: ngay dưới tiêu đề chính của menu.
  + y2: xuống tới hết dòng tên món/giá của hàng cuối cùng (chỉ chừa phần thông tin liên hệ/footer ở đáy poster nếu có).
Nếu bố cục lộn xộn, dạng danh sách chữ tự do hoặc không thành lưới đều:
- đặt "is_grid": false.

Chỉ trả về JSON hợp lệ theo cấu trúc (thay <...> bằng giá trị đo được từ CHÍNH ảnh này, không sao chép ví dụ):
{
  "is_grid": true,
  "rows": <int>,
  "cols": <int>,
  "items": ["<tên món 1>", "<tên món 2>", ...],
  "roi_norm": [<x1>, <y1>, <x2>, <y2>]
}"""


def encode_b64(img_path: Path) -> str:
    return base64.b64encode(img_path.read_bytes()).decode("utf-8")


def detect_layout_with_vlm(client: OpenAI, img_path: Path) -> dict:
    b64 = encode_b64(img_path)
    resp = client.chat.completions.create(
        model=VLM_MODEL,
        **_sampling_kwargs(),
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": LAYOUT_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
                    },
                ],
            }
        ],
    )
    data = json.loads(resp.choices[0].message.content or "{}")
    if not data.get("is_grid"):
        return {"is_grid": False}

    rows = max(1, int(data.get("rows", 1)))
    cols = max(1, int(data.get("cols", 1)))
    roi = data.get("roi_norm", [0.05, 0.15, 0.95, 0.95])
    if not (isinstance(roi, list) and len(roi) == 4):
        roi = [0.05, 0.15, 0.95, 0.95]

    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in roi]
    if x2 <= x1:
        x1, x2 = 0.05, 0.95
    if y2 <= y1:
        y1, y2 = 0.15, 0.95

    items = data.get("items")
    items = [str(s) for s in items] if isinstance(items, list) else []

    return {
        "is_grid": True,
        "rows": rows,
        "cols": cols,
        "n_items": len(items) or None,
        "items": items,
        "roi_norm": [x1, y1, x2, y2],
    }


def _periodicity(prof: np.ndarray, n: int) -> float:
    """Tự tương quan chuẩn hoá của profile tại bước len/n (lặp n lần). Càng gần 1 càng tuần hoàn."""
    if n <= 1:
        return 0.0
    prof = prof - prof.mean()
    lag = len(prof) / n
    best = -1.0
    for L in range(max(1, int(lag * 0.9)), int(lag * 1.1) + 1):
        if L >= len(prof):
            break
        a, b = prof[:-L], prof[L:]
        d = float(np.linalg.norm(a) * np.linalg.norm(b))
        if d > 0:
            best = max(best, float(a @ b / d))
    return best


def _edge_profiles(img_bgr, roi_norm: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Profile độ lớn cạnh trong ROI: (theo trục x, theo trục y)."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = roi_norm
    X1, X2 = int(x1 * w), max(int(x1 * w) + 2, int(x2 * w))
    Y1, Y2 = int(y1 * h), max(int(y1 * h) + 2, int(y2 * h))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mag = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))[Y1:Y2, X1:X2]
    k = np.ones(5) / 5
    return np.convolve(mag.mean(axis=0), k, mode="same"), np.convolve(mag.mean(axis=1), k, mode="same")


def _best_count(prof: np.ndarray, max_n: int = 6, strong: float = 0.5, rel: float = 0.85) -> tuple[int | None, dict]:
    """Chọn số lần lặp n theo độ tuần hoàn. Lấy n LỚN NHẤT có điểm >= rel*max, vì nếu
    lưới thật có 4 hàng thì bước 2 hàng cũng tuần hoàn (sóng hài). Trả None nếu không đủ tin cậy."""
    scores = {n: _periodicity(prof, n) for n in range(2, max_n + 1)}
    top = max(scores.values())
    if top < strong:
        return None, scores
    return max(n for n, s in scores.items() if s >= rel * top), scores


def resolve_grid_shape(img_bgr, layout: dict) -> dict:
    """VLM hay đếm sai/nhầm hàng-cột. Kết hợp:
    - cols: đo bằng độ tuần hoàn theo trục x (ổn định vì chiều ngang ROI ít sai).
    - rows: ưu tiên ceil(số món VLM liệt kê / cols); nếu không có danh sách món (cache cũ)
      thì giữ rows của VLM trừ khi ảnh cho thấy rõ một số hàng khác."""
    px, py = _edge_profiles(img_bgr, layout["roi_norm"])
    vlm_rows, vlm_cols = layout["rows"], layout["cols"]

    cv_cols, _ = _best_count(px, strong=0.3)
    cols = cv_cols or vlm_cols

    n_items = layout.get("n_items")
    if n_items:
        rows = max(1, -(-n_items // cols))
        source = "n_items"
    else:
        cv_rows, row_scores = _best_count(py)
        vlm_ok = row_scores.get(vlm_rows, 0.0) >= 0.3 if vlm_rows > 1 else False
        rows = vlm_rows if (vlm_ok or cv_rows is None) else cv_rows
        source = "vlm" if rows == vlm_rows else "cv"

    out = {**layout, "rows": rows, "cols": cols, "shape_source": source}
    if (rows, cols) != (vlm_rows, vlm_cols):
        out["vlm_shape"] = [vlm_rows, vlm_cols]
    return out


def refine_roi_bottom(img_bgr, rows: int, roi_norm: list[float]) -> list[float]:
    """VLM thường trả y2 quá ngắn -> lưới bị nén, hàng cuối mất tên/giá.
    Ước lượng bước hàng (pitch) thật bằng tự tương quan profile cạnh theo trục dọc,
    rồi đặt y2 = y1 + rows * pitch. Chỉ nới rộng, không thu hẹp ROI."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = roi_norm
    X1, X2 = int(x1 * w), max(int(x1 * w) + 1, int(x2 * w))
    Y1, Y2 = int(y1 * h), int(y2 * h)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    prof = cv2.magnitude(gx, gy)[:, X1:X2].mean(axis=1)
    prof = np.convolve(prof, np.ones(5) / 5, mode="same")
    seg = prof[Y1:] - prof[Y1:].mean()

    p0 = (Y2 - Y1) / rows
    lo = max(10, int(p0 * 0.8))
    hi = int(min(p0 * 1.5, (h - Y1) / rows))
    best, best_lag = -np.inf, p0
    for lag in range(lo, hi + 1):
        n = min(len(seg) - lag, int(lag * rows))
        if n <= lag // 2:
            continue
        s = float(np.dot(seg[:n], seg[lag:lag + n]) / n)
        if s > best:
            best, best_lag = s, lag

    new_y2 = min(1.0, (Y1 + rows * best_lag) / h)
    return [x1, y1, x2, max(y2, new_y2)]


def build_grid_boxes(img_w: int, img_h: int, rows: int, cols: int, roi_norm: list[float]) -> list[dict]:
    rx1, ry1, rx2, ry2 = roi_norm
    x0, y0 = int(round(rx1 * img_w)), int(round(ry1 * img_h))
    x1, y1 = int(round(rx2 * img_w)), int(round(ry2 * img_h))
    cw = (x1 - x0) / cols
    ch = (y1 - y0) / rows

    cells = []
    idx = 1
    for r in range(rows):
        for c in range(cols):
            bx1 = int(round(x0 + c * cw))
            by1 = int(round(y0 + r * ch))
            bx2 = int(round(x0 + (c + 1) * cw))
            by2 = int(round(y0 + (r + 1) * ch))
            cells.append({
                "cell_id": idx,
                "row": r + 1,
                "col": c + 1,
                "bbox": [bx1, by1, bx2, by2],
            })
            idx += 1
    return cells


def _parse_one_price(part: str) -> int | None:
    """'20k' -> 20000, '20.000đ' -> 20000, '2,5k' -> 2500, '25' -> 25000 (menu viết tắt nghìn)."""
    m = re.search(r"(\d+(?:[.,]\d+)*)\s*(k|nghìn|ngàn)?", part)
    if not m:
        return None
    num_s, unit = m.group(1), m.group(2)
    if unit:
        return int(round(float(num_s.replace(",", ".")) * 1000))
    # Không có 'k': dấu . , là phân cách hàng nghìn (20.000 / 20,000)
    num = int(re.sub(r"[.,]", "", num_s))
    return num * 1000 if num < 1000 else num


def price_options_vnd(raw_price) -> list[int]:
    """Mọi mức giá của món (VNĐ), tăng dần: '25K - 30K' -> [25000, 30000], '20.000đ/phần' -> [20000].
    Bỏ hậu tố '/phần', '/bịch'. Rỗng nếu không đọc được."""
    if raw_price is None:
        return []
    s = str(raw_price).strip().lower()
    if not s or s == "null":
        return []
    s = s.split("/")[0]  # bỏ '/phần', '/bịch'
    parts = [p for p in re.split(r"\s*(?:-|–|—|~|đến|to)\s*", s) if re.search(r"\d", p)]
    return sorted({v for v in (_parse_one_price(p) for p in parts) if v is not None})


def normalize_price_vnd(raw_price) -> int | None:
    """Giá mặc định của món = mức thấp nhất (món có 2 mức giá: xem price_options_vnd)."""
    opts = price_options_vnd(raw_price)
    return opts[0] if opts else None


def read_cell_info(
    client: OpenAI,
    crop_bgr,
    avoid_names: list[str] | None = None,
    candidates: list[str] | None = None,
    allow_null: bool = False,
    marked: bool = False,
) -> dict:
    ok, buf = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    if not ok:
        return {"name": None, "price_raw": None, "price_vnd": None}
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

    hint = ""
    if avoid_names:
        hint += (
            " Các món sau ĐÃ thuộc về ô khác, KHÔNG được trả lại: "
            + "; ".join(avoid_names) + "."
        )
    if candidates:
        hint += " Tên món nhiều khả năng là một trong: " + "; ".join(candidates) + "."
    if allow_null:
        hint += " Nếu trong vùng cắt KHÔNG nhìn thấy chữ tên của món cần đọc thì trả \"name\": null, không đoán."

    if marked:
        intro = (
            "Đây là 1 vùng cắt từ menu đồ ăn. Món cần đọc là món có ảnh nằm trong KHUNG MÀU HỒNG "
            "(khung do hệ thống vẽ thêm, không phải của menu). Vùng cắt có thể lẫn món/chữ của ô bên cạnh. "
            "Đọc tên món và giá gắn với CHÍNH món trong khung hồng "
            "(nhãn có thể nằm ngay trên, ngay dưới hoặc cạnh khung; chú ý cả số giá nhỏ, "
            "chữ nghiêng, huy hiệu/tag giá). Bỏ qua chữ thuộc các món khác. "
        )
    else:
        intro = (
            "Đây là 1 vùng cắt từ menu đồ ăn vặt dạng lưới. Vùng cắt được nới rộng nên có thể "
            "lẫn một phần món/chữ của ô bên trên hoặc bên dưới. "
            "Chỉ đọc món ăn có ảnh nằm ở GIỮA vùng cắt: tên món và giá gắn với chính món đó "
            "(nhãn có thể nằm ngay dưới, ngay trên hoặc cạnh ảnh món; chú ý cả số giá nhỏ, "
            "chữ nghiêng, huy hiệu/tag giá). Bỏ qua chữ thuộc món bị cắt dở ở mép trên/dưới. "
        )

    resp = client.chat.completions.create(
        model=VLM_MODEL,
        **_sampling_kwargs(),
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            intro
                            + "Tên món phải chép NGUYÊN VĂN toàn bộ chữ của tiêu đề món, kể cả các chữ nhỏ/khác "
                            "kiểu chữ đứng trước hoặc sau như 'Thêm', 'Combo', 'Set', 'Ly', 'Hộp' "
                            "(vd ghi 'Thêm Tóp Mỡ' thì trả 'Thêm Tóp Mỡ', không rút gọn thành 'Tóp Mỡ'). "
                            "Không đưa giá hay mô tả phụ (vd 'Trộn + Top Mỡ') vào tên. "
                            "Nếu có khoảng giá thì giữ nguyên dạng ghi trên ảnh (vd '20K - 25K')."
                            + hint + " "
                            'Chỉ trả về JSON: {"name": "tên món", "price": "giá ghi trên ảnh hoặc null"}'
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
                    },
                ],
            }
        ],
    )
    data = json.loads(resp.choices[0].message.content or "{}")
    price_raw = data.get("price")
    return {
        "name": data.get("name"),
        "price_raw": price_raw,
        "price_vnd": normalize_price_vnd(price_raw),
    }


def draw_numbered_marks(img_bgr, cells: list[dict], target_long_side: int = 1400):
    """Phóng ảnh cho chữ rõ hơn rồi đánh dấu + đánh số từng ảnh món (set-of-marks).
    Chỉ vẽ 4 GÓC vuông thay vì khung kín: khung kín hay đè lên chữ tên/giá nằm sát ảnh món
    (vd 'BÚN THỊT XÀO CHẢ' ở ảnh 8, '15K' ở ảnh 9) làm VLM đọc mất chữ.
    Trả (ảnh đã vẽ, hệ số phóng)."""
    h, w = img_bgr.shape[:2]
    s = max(1.0, target_long_side / max(h, w))
    out = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_LANCZOS4) if s > 1 else img_bgr.copy()
    th = max(2, int(round(3 * s / 2)))
    for c in cells:
        x1, y1, x2, y2 = [int(round(v * s)) for v in c["dish_bbox"]]
        L = int(0.18 * min(x2 - x1, y2 - y1))
        for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(out, (cx, cy), (cx + dx * L, cy), MARK_COLOR, th)
            cv2.line(out, (cx, cy), (cx, cy + dy * L), MARK_COLOR, th)
        label = str(c["cell_id"])
        fs = 0.6 * s
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.rectangle(out, (x1, y1), (x1 + tw + 10, y1 + tht + 10), MARK_COLOR, -1)
        cv2.putText(out, label, (x1 + 5, y1 + tht + 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th)
    return out, s


def _closeup(marked, scale: float, dish_bbox, img_w: int, img_h: int,
             expand_x: float = 0.9, expand_y: float = 0.75, min_short: int = 640):
    """Ảnh cận cảnh quanh 1 món (đủ rộng để chứa nhãn tên/giá nhiều dòng ở trên/dưới/bên cạnh)."""
    x1, y1, x2, y2 = dish_bbox
    dw, dh = x2 - x1, y2 - y1
    X1, Y1 = max(0, x1 - expand_x * dw), max(0, y1 - expand_y * dh)
    X2, Y2 = min(img_w, x2 + expand_x * dw), min(img_h, y2 + expand_y * dh)
    crop = marked[int(Y1 * scale):int(Y2 * scale), int(X1 * scale):int(X2 * scale)]
    short = min(crop.shape[:2])
    if 0 < short < min_short:
        f = min_short / short
        crop = cv2.resize(crop, (int(crop.shape[1] * f), int(crop.shape[0] * f)), interpolation=cv2.INTER_LANCZOS4)
    return crop


def _img_part(img_bgr, detail: str = "high") -> dict:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": detail}}


SIDE_VI = {
    "above": "PHÍA TRÊN", "below": "PHÍA DƯỚI", "left": "BÊN TRÁI", "right": "BÊN PHẢI",
    "overlay": "ĐÈ LÊN / BÊN TRONG",
}

LAYOUT_READ_PROMPT = (
    "Đây là poster menu đồ ăn. Hệ thống đã đánh dấu ẢNH của từng món bằng 4 GÓC VUÔNG MÀU HỒNG và một ô số "
    "màu hồng ở góc trên trái (các số: {ids}). Dấu do hệ thống vẽ, không phải của menu.\n"
    "Với MỖI số, xác định nhãn tên/giá in trên poster thuộc về món đó và cho biết:\n"
    "- side: nhãn nằm ở phía nào so với ảnh món: 'above' (trên), 'below' (dưới), 'left' (trái), "
    "'right' (phải), 'overlay' (chữ đè lên/bên trong ảnh món).\n"
    "- name, price: nội dung nhãn (đọc sơ bộ).\n"
    "Cách gán nhãn: quan sát quy luật bố cục của poster (mỗi món một nhãn, nhãn thường cùng một phía với ảnh "
    "món cho cả hàng/cột) và giữ nhất quán. Mỗi nhãn chỉ thuộc về ĐÚNG MỘT món. Nhãn nhỏ của món phụ/trang trí "
    "không có khung số (vd một chén canh nhỏ) thì KHÔNG gán cho số nào.\n"
    'Chỉ trả về JSON: {{"items": [{{"id": 1, "side": "below", "name": "...", "price": "... hoặc null"}}, ...]}} '
    "với đủ tất cả các số."
)

ITEM_PROMPT = (
    "Đây là ảnh cận cảnh quanh MÓN SỐ {cid} trong một poster menu (ảnh món được đánh dấu bằng 4 góc vuông "
    "hồng và ô số {cid}; dấu do hệ thống vẽ).\n"
    "Nhãn tên/giá của món này nằm ở {side_vi} ảnh món. Bản đọc sơ bộ từ ảnh nhỏ: tên '{name}', giá '{price}' "
    "(có thể sai chính tả, sai dấu hoặc thiếu dòng).\n"
    "Hãy đọc lại CHÍNH XÁC nhãn đó từ ảnh cận cảnh:\n"
    "- Chép ĐÚNG NHƯ IN từng ký tự và dấu, kể cả khi trông như sai chính tả hoặc khác cách viết thông thường "
    "(vd in 'TOP MỠ' thì giữ 'TOP', in 'CUỘN' thì giữ 'CUỘN', in 'ĐỎ' thì giữ 'ĐỎ'). "
    "Phân biệt kỹ BÒ/BƠ, TRẮNG/TRỨNG, TRỘN/CUỐN.\n"
    "- Tên có thể xuống 2-3 dòng: ghép ĐỦ các dòng của nhãn. Dòng có giá có thể chứa phần cuối của tên "
    "(vd 'BÁNH TRÁNG LỤI' / 'MẮM ME 25K' -> name 'BÁNH TRÁNG LỤI MẮM ME', price '25K').\n"
    "- Nếu ảnh có nhãn khác (của món kề bên), BỎ QUA: chọn nhãn nằm đúng {side_vi} món số {cid} và khớp nhất "
    "với bản đọc sơ bộ.\n"
    "- Giữ các chữ như 'Thêm', 'Combo' trong tên. Bỏ số thứ tự đầu dòng ('1.', 'I.').\n"
    "- price CHỈ chứa số tiền đúng như in (vd '25K', '20K - 25K', '20.000đ', '5K/Bịch'); không có thì null.\n"
    'Chỉ trả về JSON: {{"name": "...", "price": "... hoặc null"}}'
)


REREAD_PROMPT = (
    "Đây là ảnh cận cảnh quanh MÓN SỐ {cid} trong một poster menu (ảnh món được đánh dấu bằng 4 góc vuông "
    "hồng và ô số {cid}; dấu do hệ thống vẽ). Nhãn tên/giá của món này nằm ở {side_vi} ảnh món.\n"
    "Lần đọc trước ra tên '{dup}', nhưng tên đó TRÙNG với một món khác trên cùng poster. Poster này có nhiều "
    "món tên gần giống nhau, thường CHỈ KHÁC MỘT CHỮ (vd 'cuộn ĐỎ' / 'cuộn DẺO', 'sợi' / 'dẻo', 'BÒ' / 'BƠ'). "
    "Có thể món này đúng là '{dup}', cũng có thể khác một chữ.\n"
    "Hãy đọc lại TỪNG CHỮ của nhãn nằm đúng {side_vi} món số {cid} (bỏ qua nhãn của món kề bên), chép ĐÚNG NHƯ IN "
    "từng ký tự và dấu, không suy đoán theo lần đọc trước. Tên có thể xuống 2-3 dòng: ghép đủ các dòng.\n"
    "price CHỈ chứa số tiền đúng như in (vd '25K', '20K - 25K'); không có thì null.\n"
    'Chỉ trả về JSON: {{"name": "...", "price": "... hoặc null"}}'
)


def reread_duplicates_yolo(client: OpenAI, img_bgr, cells: list[dict]) -> None:
    """YOLO: các ô trùng tên -> đọc lại từng ô bằng ảnh cận cảnh, KHÔNG đưa bản đọc sơ bộ (bản sơ bộ đọc trên
    ảnh thu nhỏ hay lẫn 2 tên gần giống nhau, vd 'cuộn đỏ' / 'cuộn dẻo', và kéo bước cận cảnh đọc theo)."""
    groups: dict[str, list[dict]] = {}
    for c in cells:
        if c.get("name"):
            groups.setdefault(_norm_name(c["name"]), []).append(c)
    dups = [c for g in groups.values() if len(g) > 1 for c in g]
    if not dups:
        return
    h, w = img_bgr.shape[:2]
    marked, scale = draw_numbered_marks(img_bgr, cells)
    dishes = {c["cell_id"]: c["dish_bbox"] for c in cells}
    for c in dups:
        cid, side = c["cell_id"], c.get("side") if c.get("side") in SIDE_VI else "below"
        region = directional_region(dishes[cid], side, [d for k, d in dishes.items() if k != cid], w, h)
        crop = _crop_scaled(marked, scale, region, min_short=900)
        try:
            data = _chat_json(client, [
                {"type": "text", "text": REREAD_PROMPT.format(cid=cid, side_vi=SIDE_VI[side], dup=c["name"])},
                _img_part(crop),
            ])
        except Exception as e:
            print(f"   [!] Lỗi đọc lại món {cid}: {e}")
            continue
        if data.get("name"):
            if _norm_name(data["name"]) != _norm_name(c["name"]):
                print(f"   -> Ô {cid}: '{c['name']}' -> '{data['name']}'")
            _apply_info(c, {"name": data["name"], "price_raw": data.get("price") or c.get("price_raw")})


def _chat_json(client: OpenAI, content: list) -> dict:
    resp = client.chat.completions.create(
        model=VLM_MODEL,
        **_sampling_kwargs(),
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": content}],
    )
    return json.loads(resp.choices[0].message.content or "{}")


def _overlap_ratio(a1, a2, b1, b2) -> float:
    inter = max(0.0, min(a2, b2) - max(a1, b1))
    return inter / max(1e-6, min(a2 - a1, b2 - b1))


def directional_region(dish, side: str, others: list, img_w: int, img_h: int) -> list[float]:
    """Vùng cận cảnh: ảnh món + phần mở rộng CHỈ về phía có nhãn, dừng gần mép món kề bên theo hướng đó
    để không lẫn nhãn của món khác."""
    x1, y1, x2, y2 = dish
    dw, dh = x2 - x1, y2 - y1
    X1, Y1, X2, Y2 = x1 - 0.12 * dw, y1 - 0.12 * dh, x2 + 0.12 * dw, y2 + 0.12 * dh

    def gap(direction: str) -> float | None:
        best = None
        for o in others:
            if direction in ("below", "above") and _overlap_ratio(x1, x2, o[0], o[2]) < 0.3:
                continue
            if direction in ("left", "right") and _overlap_ratio(y1, y2, o[1], o[3]) < 0.3:
                continue
            g = {"below": o[1] - y2, "above": y1 - o[3], "right": o[0] - x2, "left": x1 - o[2]}[direction]
            if g > -0.2 * (dh if direction in ("below", "above") else dw):
                best = g if best is None else min(best, g)
        return best

    if side in ("below", "above"):
        g = gap(side)
        ext = dh if g is None else min(dh, max(0.25 * dh, g + 0.1 * dh))
        X1, X2 = x1 - 0.3 * dw, x2 + 0.3 * dw
        if side == "below":
            Y2 = y2 + ext
        else:
            Y1 = y1 - ext
    elif side in ("left", "right"):
        g = gap(side)
        ext = 1.4 * dw if g is None else min(1.4 * dw, max(0.4 * dw, g + 0.1 * dw))
        Y1, Y2 = y1 - 0.2 * dh, y2 + 0.2 * dh
        if side == "right":
            X2 = x2 + ext
        else:
            X1 = x1 - ext
    else:  # overlay / không rõ: mở đều mọi phía
        X1, Y1, X2, Y2 = x1 - 0.5 * dw, y1 - 0.5 * dh, x2 + 0.5 * dw, y2 + 0.5 * dh
    return [max(0, X1), max(0, Y1), min(img_w, X2), min(img_h, Y2)]


def _crop_scaled(marked, scale: float, region, min_short: int = 640):
    X1, Y1, X2, Y2 = region
    crop = marked[int(Y1 * scale):int(Y2 * scale), int(X1 * scale):int(X2 * scale)]
    short = min(crop.shape[:2])
    if 0 < short < min_short:
        f = min_short / short
        crop = cv2.resize(crop, (int(crop.shape[1] * f), int(crop.shape[0] * f)), interpolation=cv2.INTER_LANCZOS4)
    return crop


def read_all_marked(client: OpenAI, img_bgr, cells: list[dict], workers: int = 4) -> dict[int, dict]:
    """Đọc tên/giá 2 bước:
    1) 1 lần gọi trên TOÀN POSTER đã đánh số: gán nhãn cho từng số + nhãn nằm phía nào (trên/dưới/trái/phải).
       Nhìn toàn cảnh thì gán nhãn đúng, nhưng ảnh bị thu nhỏ (768px) nên chữ hay sai.
    2) Mỗi món 1 lần gọi (song song) với ảnh cận cảnh CHỈ mở về phía có nhãn (loại nhãn món kề bên)
       + bản đọc sơ bộ làm mốc -> đọc lại chữ chính xác."""
    from concurrent.futures import ThreadPoolExecutor

    h, w = img_bgr.shape[:2]
    marked, scale = draw_numbered_marks(img_bgr, cells)
    ids = [c["cell_id"] for c in cells]

    first: dict[int, dict] = {}
    try:
        data = _chat_json(client, [
            {"type": "text", "text": LAYOUT_READ_PROMPT.format(ids=ids)},
            _img_part(marked),
        ])
        for it in data.get("items") or []:
            try:
                first[int(it.get("id"))] = it
            except (TypeError, ValueError):
                continue
    except Exception as e:
        print(f"   [!] Lỗi bước đọc toàn poster: {e}")

    dishes = {c["cell_id"]: c["dish_bbox"] for c in cells}

    # Phía nhãn thường giống nhau trong cùng một hàng. Ô nào lệch hẳn đa số (vd ảnh 8: nhãn món phụ
    # 'CANH CÀ CHUA' bị gán cho ô 2 với side='overlay' trong khi cả hàng là 'below') thì theo đa số
    # và bỏ bản đọc sơ bộ (đang sai) để bước 2 tự đọc lại.
    from collections import Counter
    for c in cells:
        f = first.setdefault(c["cell_id"], {})
        peers = [first.get(o["cell_id"], {}).get("side") for o in cells
                 if o["row"] == c["row"] and o["cell_id"] != c["cell_id"]]
        peers = [s for s in peers if s in SIDE_VI]
        if len(peers) >= 2:
            side, cnt = Counter(peers).most_common(1)[0]
            if cnt == len(peers) and f.get("side") != side:
                first[c["cell_id"]] = {"side": side}

    def job(c):
        cid = c["cell_id"]
        f = first.get(cid, {})
        side = f.get("side") if f.get("side") in SIDE_VI else "overlay"
        region = directional_region(dishes[cid], side, [d for k, d in dishes.items() if k != cid], w, h)
        try:
            data = _chat_json(client, [
                {"type": "text", "text": ITEM_PROMPT.format(
                    cid=cid, side_vi=SIDE_VI[side], name=f.get("name") or "?", price=f.get("price") or "?")},
                _img_part(_crop_scaled(marked, scale, region)),
            ])
        except Exception as e:
            print(f"   [!] Lỗi đọc món {cid}: {e}")
            data = {}
        name = data.get("name") or f.get("name")
        price_raw = data.get("price") if data.get("name") else f.get("price")
        if not name:
            return cid, None
        return cid, {"name": name, "price_raw": price_raw, "price_vnd": normalize_price_vnd(price_raw), "side": side}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return {cid: info for cid, info in ex.map(job, cells) if info is not None}


COUNT_PROMPT = (
    "Đây là poster menu/bảng giá. Đếm số MÓN được bán trên poster: mỗi món là một sản phẩm có ảnh và giá riêng "
    "(thường mỗi món có đúng 1 nhãn giá). Không tính tiêu đề, logo, banner khuyến mãi, ảnh trang trí.\n"
    'Chỉ trả về JSON: {"count": <số nguyên>}'
)


def count_items_vlm(client: OpenAI, img_bgr) -> int | None:
    s = min(1.0, 1400 / max(img_bgr.shape[:2]))
    small = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
    try:
        return int(_chat_json(client, [{"type": "text", "text": COUNT_PROMPT}, _img_part(small)]).get("count"))
    except Exception as e:
        print(f"   [!] Lỗi đếm số món: {e}")
        return None


LABEL_PROMPT = (
    "Đây là NHÃN của 1 món trong menu (thường nền đỏ chữ trắng): gồm TÊN món và GIÁ.\n"
    "Chép ĐÚNG NHƯ IN từng chữ và dấu tiếng Việt, ghép đủ các dòng của tên. price CHỈ chứa số tiền như in "
    "(vd '25K', '79K/HŨ', '20K - 25K'); phần chữ khác (vd 'HŨ 700GR', '*10') để trong tên. Không có giá thì null.\n"
    'Chỉ trả về JSON: {"name": "...", "price": "... hoặc null"}'
)


def read_labels(client: OpenAI, img_bgr, cells: list[dict], workers: int = 4) -> dict[int, dict]:
    """Đọc tên/giá thẳng từ ảnh cắt của nhãn (đã biết chính xác vị trí) -> không lẫn chữ in trên bao bì."""
    from concurrent.futures import ThreadPoolExecutor

    h, w = img_bgr.shape[:2]

    def job(c):
        x1, y1, x2, y2 = c["label_bbox"]
        px, py = int(0.04 * (x2 - x1)), int(0.15 * (y2 - y1))
        crop = img_bgr[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
        f = max(1.0, 160 / max(1, crop.shape[0]))
        if f > 1:
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        try:
            data = _chat_json(client, [{"type": "text", "text": LABEL_PROMPT}, _img_part(crop)])
        except Exception as e:
            print(f"   [!] Lỗi đọc nhãn món {c['cell_id']}: {e}")
            return c["cell_id"], None
        return c["cell_id"], ({"name": data["name"], "price_raw": data.get("price")} if data.get("name") else None)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return {cid: info for cid, info in ex.map(job, cells) if info}


def choose_cells(client: OpenAI, img_bgr) -> tuple[list[dict] | None, str]:
    """Ô món từ 3 cách độc lập: YOLO (bắt ảnh món ăn), khung ảnh trên nền trơn (bắt cả gói hàng), nhãn giá đỏ
    (mẫu menu có nhãn đỏ dưới mỗi món). Chỉ có YOLO, hoặc YOLO = khung ảnh -> YOLO
    như trước. Còn lại: VLM đếm số món có giá, chọn cách ra đúng số đó (ưu tiên nhãn > YOLO > khung ảnh)."""
    from yolo_cells import detect_label_cells, detect_tile_cells

    cand = {"labels": detect_label_cells(img_bgr), "yolo": detect_cells_yolo(img_bgr), "tiles": detect_tile_cells(img_bgr)}
    cnt = {k: len(v or []) for k, v in cand.items()}
    if not cnt["labels"] and (not cnt["tiles"] or cnt["yolo"] == cnt["tiles"]):
        return cand["yolo"], "yolo"
    n = count_items_vlm(client, img_bgr)
    print(f"   nhãn giá {cnt['labels']} ô, YOLO {cnt['yolo']} ô, khung ảnh {cnt['tiles']} ô, VLM đếm {n} món")
    for k in ("labels", "yolo", "tiles"):
        if cnt[k] and cnt[k] == n:
            return cand[k], k
    print("   [!] Không cách nào khớp số món VLM đếm -> CẦN KIỂM TRA ảnh grid và sửa tay")
    for k in ("yolo", "labels", "tiles"):
        if cand[k]:
            return cand[k], k
    return None, "yolo"


def detect_cells_yolo(img_bgr) -> list[dict] | None:
    """Ô món từ YOLO-World; None nếu chưa cài ultralytics hoặc YOLO không tìm đủ món."""
    try:
        from yolo_cells import detect_cells
    except ImportError as e:
        print(f"   [!] Không dùng được YOLO ({e}), chuyển sang chia lưới")
        return None
    return detect_cells(img_bgr)


def _norm_name(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


MARK_COLOR = (255, 0, 255)  # BGR hồng/magenta


def _crop(img, bbox, pad_px: int, vpad: int, mark: list[int] | None = None):
    """Cắt vùng quanh ô; nếu có `mark` (box ảnh món từ YOLO) thì vẽ khung hồng quanh món cần đọc."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    cx1, cy1 = max(0, x1 - pad_px), max(0, y1 - vpad)
    cx2, cy2 = min(w, x2 + pad_px), min(h, y2 + vpad)
    if mark:
        mx1, my1, mx2, my2 = mark
        cx1, cy1 = max(0, min(cx1, mx1 - 6)), max(0, min(cy1, my1 - 6))
        cx2, cy2 = min(w, max(cx2, mx2 + 6)), min(h, max(cy2, my2 + 6))
        crop = img[cy1:cy2, cx1:cx2].copy()
        cv2.rectangle(crop, (mx1 - cx1 - 3, my1 - cy1 - 3), (mx2 - cx1 + 3, my2 - cy1 + 3), MARK_COLOR, 3)
        return crop
    return img[cy1:cy2, cx1:cx2]


_UNIT = r"(?:k|đ|vnđ|vnd|nghìn|ngàn)"
PRICE_RE = re.compile(
    rf"\d[\d.,]*\s*{_UNIT}?(?:\s*(?:-|–|—|~|đến)\s*\d[\d.,]*\s*{_UNIT}?)?(?:\s*/\s*[^\s\d]+)?",
    re.IGNORECASE,
)


PRICE_WITH_UNIT_RE = re.compile(rf"\d[\d.,]*\s*{_UNIT}(?![a-zà-ỹ])", re.IGNORECASE)


def split_name_price(name, price_raw):
    """VLM đôi khi để phần cuối tên lẫn vào giá (vd price 'MẮM ME 25K').
    Giữ trong price_raw đúng phần số tiền, chữ còn lại nối vào cuối tên."""
    if not price_raw:
        # Ngược lại: giá dính trong tên, ô giá trống (vd 'COMBO 3 MÓN 59K *10').
        # Chỉ nhận số CÓ đơn vị tiền (K/đ/nghìn) để không cắt nhầm số thuộc tên món.
        m = PRICE_WITH_UNIT_RE.search(str(name or ""))
        if not m:
            return name, price_raw
        rest = re.sub(r"\s+", " ", (name[:m.start()] + " " + name[m.end():])).strip(" -:|,.")
        return rest or name, m.group(0).strip()
    s = str(price_raw)
    m = PRICE_RE.search(s)
    if not m:
        return name, price_raw
    extra = (s[:m.start()] + " " + s[m.end():]).strip(" -:|,.\n\t")
    extra = re.sub(r"\s+", " ", extra)
    if extra and extra.lower() not in str(name or "").lower():
        name = f"{name} {extra}".strip() if name else extra
    return name, m.group(0).strip()


def _apply_info(cell: dict, info: dict) -> None:
    name, price_raw = split_name_price(info.get("name"), info.get("price_raw"))
    if name:
        name = re.sub(r"\s+", " ", str(name)).strip()  # VLM hay giữ xuống dòng của nhãn nhiều dòng
    cell["name"] = name
    cell["price_raw"] = price_raw
    cell["price_vnd"] = normalize_price_vnd(price_raw)
    cell["price_options_vnd"] = price_options_vnd(price_raw)


def resolve_duplicate_names(client: OpenAI, img, cells: list[dict], layout: dict, pad_px: int) -> None:
    """Crop nới rộng chồng lấn ô kề nên 2 ô có thể cùng đọc ra 1 món (và mất món khác).
    Đọc lại các ô bị trùng bằng crop sát ô (không nới dọc), kèm danh sách món đã thuộc ô khác
    và (nếu có) các món VLM liệt kê mà chưa ô nào nhận."""
    groups: dict[str, list[dict]] = {}
    for c in cells:
        if c.get("name"):
            groups.setdefault(_norm_name(c["name"]), []).append(c)
    dups = [c for g in groups.values() if len(g) > 1 for c in g]
    if not dups:
        return

    dup_ids = {c["cell_id"] for c in dups}
    taken = [c["name"] for c in cells if c["cell_id"] not in dup_ids and c.get("name")]
    taken_norm = {_norm_name(n) for n in taken}
    candidates = [n for n in layout.get("items") or [] if _norm_name(n) not in taken_norm] or None

    for c in dups:
        mark = c.get("dish_bbox")
        info = read_cell_info(
            client,
            _crop(img, c["bbox"], pad_px, 0, mark=mark),
            avoid_names=taken,
            candidates=candidates,
            allow_null=True,
            marked=bool(mark),
        )
        # Crop sát ô có thể không chứa nhãn (vd nhãn nằm phía trên ảnh món) -> giữ kết quả cũ
        if info.get("name"):
            _apply_info(c, info)

    # Còn trùng sau khi đọc lại -> báo để kiểm tra tay
    names = [_norm_name(c["name"]) for c in cells if c.get("name")]
    still = {n for n in names if names.count(n) > 1}
    if still:
        print(f"   [!] Vẫn còn tên món trùng, cần kiểm tra: {sorted(still)}")


def run_for_image(
    client: OpenAI,
    img_path: Path,
    layout_cache: dict,
    vis_out: Path | None = None,
    pad_px: int = 8,
    vpad_ratio: float = 0.35,
    method: str = "auto",
) -> dict:
    """method: 'auto' (YOLO trước, không được thì chia lưới), 'yolo', hoặc 'grid'."""
    img = imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Không mở được ảnh: {img_path}")
    h, w = img.shape[:2]

    cells = None
    if method in ("auto", "yolo"):
        cells, how = choose_cells(client, img) if method == "auto" else (detect_cells_yolo(img), "yolo")
        if cells:
            layout = {
                "method": how,
                "rows": max(c["row"] for c in cells),
                "cols": max(c["col"] for c in cells),
            }
        elif method == "yolo":
            return {"image": img_path.name, "layout": {"method": "yolo", "found": 0}, "cells": []}

    if not cells:
        if img_path.name in layout_cache:
            layout = layout_cache[img_path.name]
        else:
            layout = detect_layout_with_vlm(client, img_path)
            layout_cache[img_path.name] = layout

        if not layout.get("is_grid"):
            return {"image": img_path.name, "layout": layout, "cells": []}

        layout = resolve_grid_shape(img, layout)
        roi = refine_roi_bottom(img, layout["rows"], layout["roi_norm"])
        layout = {**layout, "method": "grid", "roi_refined": roi}
        cells = build_grid_boxes(w, h, layout["rows"], layout["cols"], roi)

    vis = img.copy()
    use_yolo = layout.get("method") in ("yolo", "tiles", "labels")  # cả 3 đều có dish_bbox cho từng món
    if layout.get("method") == "labels":
        batch = read_labels(client, img, cells)
    else:
        batch = read_all_marked(client, img, cells) if use_yolo else {}

    for cell in cells:
        x1, y1, x2, y2 = cell["bbox"]
        mark = cell.get("dish_bbox")
        if cell["cell_id"] in batch:
            _apply_info(cell, batch[cell["cell_id"]])
            cell["side"] = batch[cell["cell_id"]].get("side")
        else:
            # Chia lưới, hoặc VLM bỏ sót số này: đọc riêng từng ô.
            # Nới mạnh theo chiều dọc (chồng lấn ô kề) vì tên/giá có thể nằm trên hoặc dưới ảnh món
            vpad = int(round((y2 - y1) * vpad_ratio))
            crop = _crop(img, cell["bbox"], pad_px, vpad, mark=mark)
            _apply_info(cell, read_cell_info(client, crop, marked=bool(mark)))

        if mark:
            cv2.rectangle(vis, tuple(mark[:2]), tuple(mark[2:]), MARK_COLOR, 1)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            vis,
            f"#{cell['cell_id']}",
            (x1 + 6, y1 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 200, 0),
            2,
        )

    if use_yolo:
        # Ô trùng tên: đọc lại cận cảnh không neo vào bản sơ bộ; còn trùng thì cảnh báo để kiểm tra tay
        reread_duplicates_yolo(client, img, cells)
        names = [_norm_name(c["name"]) for c in cells if c.get("name")]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            print(f"   [!] Tên món trùng, cần kiểm tra: {dup}")
    else:
        resolve_duplicate_names(client, img, cells, layout, pad_px)

    if vis_out:
        vis_out.parent.mkdir(parents=True, exist_ok=True)
        imwrite(str(vis_out), vis)

    for c in cells:
        c.pop("dish_bbox", None)  # chỉ dùng nội bộ, giữ format output gọn
        c.pop("side", None)
        c.pop("label_bbox", None)
    return {"image": img_path.name, "layout": layout, "cells": cells}


def cell_price_options(cell: dict) -> list[int]:
    """Các mức giá của 1 ô trong menus.json (tương thích file cũ chưa có price_options_vnd)."""
    opts = cell.get("price_options_vnd") or price_options_vnd(cell.get("price_raw"))
    if not opts and cell.get("price_vnd") is not None:
        opts = [cell["price_vnd"]]
    return opts


if __name__ == "__main__":
    # python grid_extract.py                 -> setup lại TẤT CẢ poster trong data/posters/ (ghi đè menus.json)
    # python grid_extract.py image12.jpg ... -> chỉ setup các poster này, GỘP vào menus.json (menu khác giữ nguyên)
    import sys

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Thiếu biến môi trường OPENAI_API_KEY")

    base_dir = Path(__file__).resolve().parent
    posters_dir = base_dir / "data" / "posters"
    menus_path = base_dir / "menus.json"
    cache_path = base_dir / "grid_layouts_cache.json"
    layout_cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    only = [Path(a).name for a in sys.argv[1:]]
    if only:
        missing = [f for f in only if not (posters_dir / f).exists()]
        if missing:
            raise SystemExit(f"Không thấy trong data/posters/: {missing}")
        files = only
    else:
        files = sorted((p.name for p in posters_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}),
                       key=lambda n: (len(n), n))

    client = OpenAI()
    new = {}
    for fname in files:
        print(f"Đang xử lý {fname}...")
        res = run_for_image(client, posters_dir / fname, layout_cache=layout_cache,
                            vis_out=base_dir / "outputs" / "vis_debug" / f"grid_{fname}")
        print(f"-> Layout: {res['layout']} | Số ô: {len(res['cells'])}")
        for c in res["cells"]:
            print(f"   #{c['cell_id']:>2} {c['name']} | {c['price_raw']}")
        new[fname] = res

    old = json.loads(menus_path.read_text(encoding="utf-8")) if (only and menus_path.exists()) else []
    merged = [new.pop(m["image"], m) for m in old] + list(new.values())
    cache_path.write_text(json.dumps(layout_cache, ensure_ascii=False, indent=2), encoding="utf-8")
    menus_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Xong! menus.json có {len(merged)} menu. Kiểm tra tên/giá ở trên, sai thì sửa thẳng trong menus.json.")
