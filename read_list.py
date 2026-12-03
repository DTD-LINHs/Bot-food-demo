"""Đọc đơn hàng VIẾT TAY dạng danh sách "tên món - số lượng : giá" (kiểu 3) và tính tổng tiền.

1. VLM chép lại danh sách: tên món (điền đủ phần dòng gạch ngang "______" = giống phần đầu dòng trên),
   số lượng, giá khách ghi; bỏ qua chữ bị gạch xoá.
2. So khớp tên với từ điển menu (`menus.json`) bằng code: theo từ, không phân biệt dấu,
   chịu lỗi chính tả nhẹ, cộng điểm khi giá khách ghi trùng giá menu (phân biệt 'Đặc biệt' 35K với
   'Đầy ụ đặc biệt' 28K, 'Sate mỡ hành' 20K với 'Sate mỡ hành phi' 22K).
3. Tổng tiền tính theo GIÁ MENU. Món có nhiều mức giá (vd '25K - 30K'): khách ghi đúng 1 mức thì lấy mức đó;
   giá khách ghi không thuộc mức nào, hoặc không ghi giá cho món nhiều mức -> gắn cờ kiểm tra.
"""
import argparse
import base64
import json
import os
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import cv2
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from grid_extract import cell_price_options, imread, normalize_price_vnd

BASE_DIR = Path(__file__).resolve().parent
MENU_JSON = BASE_DIR / "menus.json"
VLM_MODEL = os.environ.get("VLM_MODEL", "gpt-4.1")
MIN_MATCH_SCORE = 0.6

TRANSCRIBE_PROMPT = (
    "BƯỚC 1 - Phân loại ảnh, trả trong trường 'kind':\n"
    "- 'handwritten_list': khách TỰ VIẾT TAY danh sách món lên giấy/ghi chú (chữ viết tay là nội dung chính).\n"
    "- 'printed_menu': ảnh/chụp một MENU IN SẴN của quán (tên món, giá, ảnh món được in/thiết kế), "
    "có thể có nét khoanh, tick, gạch hoặc số viết tay đè lên.\n"
    "- 'other': không phải đơn đặt món.\n"
    "Nếu kind KHÁC 'handwritten_list' thì trả \"items\": [] và dừng.\n\n"
    "BƯỚC 2 - Nếu là 'handwritten_list': đây là đơn đặt món VIẾT TAY bằng tiếng Việt. Mỗi dòng thường có dạng "
    "'tên món - số lượng : giá' (vd 'Bánh tráng trộn sate tỏi - 1 : 20k').\n"
    "Quy ước:\n"
    "- Dòng bắt đầu bằng đường gạch ngang '______' nghĩa là phần đầu tên GIỐNG dòng phía trên "
    "(thường là tên nhóm, vd 'Bánh tráng trộn'). Hãy ghép lại thành tên đầy đủ "
    "(vd dòng trên 'Bánh tráng trộn sate tỏi', dòng dưới '______ sate mỡ hành' -> 'Bánh tráng trộn sate mỡ hành').\n"
    "- Bỏ qua chữ/số bị gạch xoá hoặc bôi đen.\n"
    "- Số lượng là số đứng sau dấu '-' (trước dấu ':'). Lưu ý số 1 viết tay có thể có móc dài ở đầu.\n"
    "- Giá giữ nguyên như viết (vd '20k').\n"
    "- 'raw': chép NGUYÊN VĂN dòng như khách viết.\n"
    "- 'name': tên món đầy đủ, viết lại ĐÚNG CHÍNH TẢ tiếng Việt theo ý khách. Chữ viết tay hay bị đọc nhầm "
    "(vd nét 'tr' viết ngắn trông như 'n': 'nộn' thực ra là 'trộn'; 'cuôn' là 'cuốn'; 'mở' là 'mỡ') -> sửa lại "
    "thành từ đúng, dựa vào ngữ cảnh món ăn và danh sách tên món của quán bên dưới.\n"
    "{vocab}"
    'Chỉ trả về JSON: {{"kind": "handwritten_list|printed_menu|other", "items": [{{"raw": "nguyên văn dòng", "name": "tên đầy đủ đúng chính tả", '
    '"qty": <số nguyên>, "price": "giá ghi hoặc null"}}, ...]}}'
)


def _sampling_kwargs() -> dict:
    if VLM_MODEL.startswith(("gpt-5", "o3", "o4")):
        return {"reasoning_effort": os.environ.get("VLM_REASONING", "low")}
    return {"temperature": 0}


def transcribe(client: OpenAI, img_path: Path, vocab: list[str] | None = None,
               max_side: int = 2000) -> tuple[str, list[dict]]:
    """Trả (kind, items). kind: 'handwritten_list' | 'printed_menu' | 'other'."""
    img = imread(str(img_path))
    if img is None:
        raise FileNotFoundError(img_path)
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    resp = client.chat.completions.create(
        model=VLM_MODEL,
        **_sampling_kwargs(),
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": [
            {"type": "text", "text": TRANSCRIBE_PROMPT.format(vocab=(
                "Tên món trong menu của quán (tham khảo chính tả; khách có thể viết thêm tên nhóm phía trước như "
                "'Bánh tráng trộn', 'Bánh tráng cuốn'): " + "; ".join(vocab) + "\n") if vocab else "")},
            {"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(), "detail": "high"}},
        ]}],
    )
    data = json.loads(resp.choices[0].message.content or "{}")
    items = []
    for it in data.get("items") or []:
        try:
            qty = int(it.get("qty"))
        except (TypeError, ValueError):
            qty = None
        items.append({"raw": it.get("raw"), "name": it.get("name") or "", "qty": qty, "price_raw": it.get("price")})
    kind = data.get("kind") if data.get("kind") in {"handwritten_list", "printed_menu", "other"} else "handwritten_list"
    return kind, items


# ---------------------------------------------------------------- so khớp tên
def _strip(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def _tokens(s: str) -> list[str]:
    return re.findall(r"\w+", _strip(s or ""))


def _tok_eq(a: str, b: str) -> bool:
    return a == b or (min(len(a), len(b)) >= 3 and SequenceMatcher(None, a, b).ratio() >= 0.8)


def match_score(written: str, menu_name: str, written_price: int | None, menu_prices: list[int]) -> float:
    """Tỉ lệ từ của tên menu có trong tên khách viết (+ ưu tiên khớp nhiều từ hơn, + giá trùng 1 mức giá của món)."""
    w, m = _tokens(written), _tokens(menu_name)
    if not m:
        return 0.0
    hit = sum(1 for t in m if any(_tok_eq(t, x) for x in w))
    score = hit / len(m) + 0.05 * hit
    if written_price and written_price in menu_prices:
        score += 0.3
    return score


def match_items(items: list[dict], cells: list[dict]) -> tuple[list[dict], float]:
    out, total_score = [], 0.0
    for it in items:
        wp = normalize_price_vnd(it["price_raw"])
        ranked = sorted(cells, key=lambda c: match_score(it["name"], c["name"] or "", wp, cell_price_options(c)),
                        reverse=True)
        best = ranked[0] if ranked else None
        opts = cell_price_options(best) if best else []
        sc = match_score(it["name"], best["name"] or "", wp, opts) if best else 0.0
        total_score += sc
        ok = best is not None and sc >= MIN_MATCH_SCORE
        # Món có nhiều mức giá: khách ghi đúng 1 mức thì lấy mức đó, không thì tạm tính mức thấp nhất
        price = (wp if wp in opts else best.get("price_vnd")) if ok else None
        qty = it["qty"] if it["qty"] and it["qty"] > 0 else None
        notes = []
        if not ok:
            notes.append("không khớp món nào trong menu")
        if qty is None:
            notes.append("không đọc được số lượng")
        if ok and wp and wp not in opts:
            notes.append(f"giá ghi {wp:,}đ khác giá menu {' / '.join(f'{o:,}đ' for o in opts) or '?'}")
        elif ok and not wp and len(opts) > 1:
            notes.append(f"món có {len(opts)} mức giá ({' / '.join(f'{o:,}đ' for o in opts)}), "
                         f"khách không ghi giá -> tạm tính {price:,}đ")
        out.append({
            "written": it["name"] or it["raw"],
            "raw": it["raw"],
            "written_name": it["name"],
            "cell_id": best["cell_id"] if ok else None,
            "name": best["name"] if ok else None,
            "price_vnd": price,
            "price_options_vnd": opts if ok else [],
            "written_price_vnd": wp,
            "qty": qty,
            "subtotal_vnd": (price or 0) * (qty or 0),
            "match_score": round(sc, 2),
            "note": "; ".join(notes) or None,
        })
    return out, total_score / max(1, len(items))


def read_list_order(client: OpenAI, img_path: Path, menu: str | None = None) -> dict:
    menus = {m["image"]: m["cells"] for m in json.loads(MENU_JSON.read_text(encoding="utf-8")) if m.get("cells")}
    candidates = [menu] if menu else list(menus)
    vocab = sorted({c["name"] for name in candidates for c in menus[name] if c.get("name")})
    kind, items = transcribe(client, img_path, vocab)
    if kind != "handwritten_list":
        # Menu in sẵn mà không khớp poster nào đã setup (hoặc ảnh không phải đơn): KHÔNG tự tính tiền
        return {"image": img_path.name, "image_kind": kind, "menu": None, "menu_match_avg": 0.0, "items": [],
                "total_vnd": 0, "written_total_vnd": 0, "needs_check": True}
    best = max(((name, *match_items(items, menus[name])) for name in candidates), key=lambda t: t[2])
    menu_name, matched, avg = best
    return {
        "image": img_path.name,
        "image_kind": kind,
        "menu": menu_name,
        "menu_match_avg": round(avg, 2),
        "items": matched,
        "total_vnd": sum(i["subtotal_vnd"] for i in matched),
        "written_total_vnd": sum((i["written_price_vnd"] or 0) * (i["qty"] or 0) for i in matched),
        "needs_check": any(i["note"] for i in matched),
    }


def main():
    ap = argparse.ArgumentParser(description="Đọc đơn viết tay dạng danh sách và tính tổng tiền")
    ap.add_argument("images", nargs="*", help="ảnh đơn viết tay (mặc định: data/handwritten_orders/*)")
    ap.add_argument("--menu", help="tên poster menu trong menus.json (mặc định: tự chọn)")
    args = ap.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Thiếu biến môi trường OPENAI_API_KEY")
    client = OpenAI()
    paths = [Path(p) for p in args.images] or sorted(
        p for p in (BASE_DIR / "data" / "handwritten_orders").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    results = []
    for p in paths:
        r = read_list_order(client, p, args.menu)
        if r["image_kind"] != "handwritten_list":
            print(f"{p.name}: không phải danh sách viết tay ({r['image_kind']}) -> bỏ qua")
            results.append(r)
            continue
        print(f"{p.name}: menu={r['menu']} | tổng {r['total_vnd']:,}đ (khách ghi {r['written_total_vnd']:,}đ)"
              f"{' [CHECK]' if r['needs_check'] else ''}")
        for i in r["items"]:
            print(f"   {i['written']!s:45.45} -> {i['name']} x{i['qty']} = {i['subtotal_vnd']:,}đ"
                  f"{'  (' + i['note'] + ')' if i['note'] else ''}")
        results.append(r)
    out = BASE_DIR / "outputs" / "pred_list_orders.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu {out.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
