"""Cửa vào chung của bot: nhận 1 ảnh đơn hàng -> tự chọn cách đọc -> trả món, số lượng, tổng tiền.

Cách chọn nhánh:
- Ảnh khớp với một poster menu đã setup (ORB + RANSAC, số inlier >= MIN_INLIERS)
  -> kiểu 1/2: khách ghi số / khoanh / tick lên menu  -> read_marks.read_order
- Không khớp menu nào
  -> kiểu 3: danh sách viết tay "tên món - SL : giá"   -> read_list.read_list_order
- Ảnh là menu in sẵn nhưng không khớp menu nào đã setup (hoặc không phải đơn)
  -> KHÔNG tự tính tiền, order_type = 'printed_menu' / 'other', needs_check = True, reply báo khách.

Kết quả đã được chuẩn hoá về cùng một dạng (xem `_item`), kèm `reply` là câu trả lời gửi khách.

Chạy: python process_order.py ảnh1.jpg ảnh2.png ...   (cần biến môi trường OPENAI_API_KEY)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from read_list import read_list_order
from grid_extract import imread
from read_marks import MENU_JSON, MIN_INLIERS, MenuIndex, read_order

BASE_DIR = Path(__file__).resolve().parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# Ảnh không đọc được theo thiết kế (bước ①: menu phải được setup trước) -> báo, KHÔNG tự tính tiền
UNSUPPORTED_REPLY = {
    "printed_menu": {
        "note": "menu in sẵn không khớp menu nào đã setup",
        "reply": "Menu này chưa có trong hệ thống nên mình chưa tính tiền tự động được. "
                 "Quán sẽ kiểm tra đơn và phản hồi bạn ngay nhé.",
    },
    "other": {
        "note": "ảnh không phải đơn đặt món",
        "reply": "Mình chưa nhận ra đơn đặt món trong ảnh. Bạn gửi ảnh menu đã đánh dấu món, "
                 "hoặc danh sách 'tên món - số lượng' giúp mình nhé.",
    },
}

_client: OpenAI | None = None
_index: MenuIndex | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Thiếu biến môi trường OPENAI_API_KEY")
        _client = OpenAI()
    return _client


_index_mtime: float | None = None


def _get_index() -> MenuIndex:
    """Nạp từ điển menu + poster, dùng lại cho mọi đơn. Tự nạp lại khi menus.json thay đổi
    (thêm menu mới / sửa tay tên, giá) -> không phải tắt bật lại app.py."""
    global _index, _index_mtime
    mtime = MENU_JSON.stat().st_mtime
    if _index is None or mtime != _index_mtime:
        _index, _index_mtime = MenuIndex(), mtime
    return _index


def _item(name, price, qty, subtotal, note=None, **extra) -> dict:
    return {"name": name, "price_vnd": price, "qty": qty, "subtotal_vnd": subtotal, "note": note, **extra}


def _mark_note(it: dict) -> str | None:
    if it["mark_type"] == "cross":
        return "đánh dấu X — chọn món hay gạch bỏ?"
    if it["mark_type"] == "other":
        return "không rõ nét đánh dấu, tạm tính 1"
    if it.get("price_vnd") is None:
        return "món chưa có giá"
    opts = it.get("price_options_vnd") or []
    if len(opts) > 1:
        return f"món có {len(opts)} mức giá ({' / '.join(_vnd(o) for o in opts)}), tạm tính {_vnd(it['price_vnd'])}"
    return None


def _vnd(v: int) -> str:
    return f"{v:,}đ".replace(",", ".")


def _reply(res: dict) -> str:
    if not res["items"]:
        return "Mình chưa đọc được món nào trong ảnh, bạn gửi lại ảnh rõ hơn giúp mình nhé."
    lines = ["Đơn của bạn:"]
    for it in res["items"]:
        name = it["name"] or f"(chưa rõ món: {it.get('written')})"
        price = _vnd(it["price_vnd"]) if it["price_vnd"] is not None else "?đ"
        lines.append(f"- {name} x{it['qty'] if it['qty'] is not None else '?'} ({price}) = {_vnd(it['subtotal_vnd'])}"
                     + (f"  [cần xác nhận: {it['note']}]" if it["note"] else ""))
    lines.append(f"Tổng: {_vnd(res['total_vnd'])}")
    if res["needs_check"]:
        lines.append("(Có món cần xác nhận lại, quán sẽ kiểm tra trước khi chốt đơn.)")
    return "\n".join(lines)


def process_order(img_path: str | Path, vis_out: Path | None = None) -> dict:
    img_path = Path(img_path)
    img = imread(str(img_path))
    if img is None:
        raise FileNotFoundError(img_path)
    client, index = _get_client(), _get_index()
    match = index.match(img)
    inliers = match[2]

    if match[0] is not None and inliers >= MIN_INLIERS:
        raw = read_order(client, index, img_path, vis_out=vis_out, match=match)
        items = [_item(it["name"], it["price_vnd"], it["qty"], it["subtotal_vnd"], _mark_note(it),
                       cell_id=it["cell_id"], mark_type=it["mark_type"],
                       price_options_vnd=it["price_options_vnd"]) for it in raw["items"]]
        res = {"order_type": "menu_marks", "menu": raw["menu"]}
    else:
        raw = read_list_order(client, img_path)
        if raw["image_kind"] != "handwritten_list":
            msg = UNSUPPORTED_REPLY[raw["image_kind"]]
            return {"image": img_path.name, "order_type": raw["image_kind"], "menu": None,
                    "menu_match_inliers": inliers, "items": [], "total_vnd": 0, "needs_check": True,
                    "note": msg["note"], "reply": msg["reply"]}
        items = [_item(it["name"], it["price_vnd"], it["qty"], it["subtotal_vnd"], it["note"],
                       cell_id=it["cell_id"], written=it["written"], match_score=it["match_score"],
                       price_options_vnd=it["price_options_vnd"], written_price_vnd=it["written_price_vnd"])
                 for it in raw["items"]]
        res = {"order_type": "handwritten_list", "menu": raw["menu"],
               "written_total_vnd": raw["written_total_vnd"]}

    res = {
        "image": img_path.name,
        **res,
        "menu_match_inliers": inliers,
        "items": items,
        "total_vnd": sum(it["subtotal_vnd"] for it in items),
        "needs_check": raw["needs_check"] or not items,
    }
    res["reply"] = _reply(res)
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap =argparse.ArgumentParser(description="Bot food: đọc ảnh đơn hàng và tính tổng tiền")
    ap.add_argument("images", nargs="*", help="ảnh đơn (mặc định: data/phone_annotated/* + data/handwritten_orders/*)")
    ap.add_argument("--out", default="pred_all_orders.json")
    args = ap.parse_args()
    paths = [Path(p) for p in args.images] or sorted(
        p for d in ("phone_annotated", "handwritten_orders") for p in (BASE_DIR / "data" / d).glob("*")
        if p.suffix.lower() in IMG_EXTS)
    results = []
    for p in paths:
        r = process_order(p, vis_out=BASE_DIR / "outputs" / "vis_debug" / "process" / p.name)
        print(f"== {p.name} [{r['order_type']}, menu={r['menu']}, inliers={r['menu_match_inliers']}]")
        print(r["reply"])
        results.append(r)
    out = BASE_DIR / "outputs" / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu {out.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
