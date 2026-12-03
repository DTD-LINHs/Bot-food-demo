"""Trang sửa ô menu (/menus): xem các ô hệ thống tự chia, kéo/vẽ/xoá ô, sửa tên + giá, lưu vào menus.json.

Setup tự động không đúng được với mọi mẫu poster -> mỗi menu chỉ setup 1 lần nên người kiểm tra lại ở đây.
Server đọc đơn (process_order) tự nạp lại menus.json sau khi lưu, không cần khởi động lại.
"""
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from grid_extract import _apply_info, choose_cells, imread, read_cell_info, run_for_image
from process_order import IMG_EXTS, _get_client

BASE_DIR = Path(__file__).resolve().parent
POSTERS_DIR = BASE_DIR / "data" / "posters"
MENU_JSON = BASE_DIR / "menus.json"
BACKUP_JSON = BASE_DIR / "_archive" / "menus_autobackup.json"
_lock = threading.Lock()

router = APIRouter()


def _poster_path(image: str) -> Path:
    p = (POSTERS_DIR / image).resolve()
    if POSTERS_DIR.resolve() not in p.parents or not p.is_file() or p.suffix.lower() not in IMG_EXTS:
        raise HTTPException(404, "Không có poster này trong data/posters/")
    return p


def _load() -> list[dict]:
    return json.loads(MENU_JSON.read_text(encoding="utf-8")) if MENU_JSON.exists() else []


def _cells_out(cells: list[dict]) -> list[dict]:
    return [{"bbox": c["bbox"], "name": c.get("name") or "", "price_raw": c.get("price_raw") or ""} for c in cells]


@router.get("/api/menu/list")
def menu_list():
    done = {m["image"]: len(m.get("cells") or []) for m in _load()}
    files = [p for p in POSTERS_DIR.rglob("*") if p.suffix.lower() in IMG_EXTS]
    top = {p.name for p in files if p.parent == POSTERS_DIR}
    # ảnh trong thư mục con trùng tên với ảnh đã chép ra data/posters/ -> chỉ hiện 1 bản (bản ngoài)
    posters = sorted(p.relative_to(POSTERS_DIR).as_posix() for p in files if p.parent == POSTERS_DIR or p.name not in top)
    # menu đã setup lên đầu cho dễ tìm
    return sorted(({"image": p, "cells": done.get(p)} for p in posters), key=lambda x: (x["cells"] is None, x["image"]))


@router.get("/api/menu/poster/{image:path}")
def menu_poster(image: str):
    return FileResponse(_poster_path(image))


@router.get("/api/menu/get/{image:path}")
def menu_get(image: str):
    _poster_path(image)
    for m in _load():
        if m["image"] == image:
            return {"image": image, "saved": True, "layout": m.get("layout"), "cells": _cells_out(m.get("cells") or [])}
    return {"image": image, "saved": False, "cells": []}


@router.post("/api/menu/auto/{image:path}")
def menu_auto(image: str, names: bool = True):
    """Đề xuất ô tự động. names=True: setup đầy đủ (chia ô + đọc tên/giá, ~30-60s); False: chỉ chia ô (nhanh)."""
    p = _poster_path(image)
    client = _get_client()
    if names:
        res = run_for_image(client, p, layout_cache={})
        return {"image": image, "saved": False, "layout": res["layout"], "cells": _cells_out(res["cells"])}
    cells, how = choose_cells(client, imread(p))
    return {"image": image, "saved": False, "layout": {"method": how}, "cells": _cells_out(cells or [])}


class ReadReq(BaseModel):
    bboxes: list[list[float]]


@router.post("/api/menu/read/{image:path}")
def menu_read(image: str, req: ReadReq):
    """Đọc tên/giá cho các ô (đã sửa tay) bằng ảnh cắt của chính ô đó."""
    img = imread(_poster_path(image))
    h, w = img.shape[:2]
    client = _get_client()

    def job(b):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 5 or y2 - y1 < 5:
            return {"name": "", "price_raw": ""}
        crop = img[y1:y2, x1:x2]
        f = max(1.0, 640 / max(1, min(crop.shape[:2])))
        if f > 1:
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        try:
            info = read_cell_info(client, crop)
        except Exception as e:  # 1 ô lỗi không làm hỏng cả lượt
            return {"name": "", "price_raw": "", "error": str(e)}
        cell = {}
        _apply_info(cell, info)
        return {"name": cell.get("name") or "", "price_raw": cell.get("price_raw") or ""}

    with ThreadPoolExecutor(max_workers=4) as ex:
        return list(ex.map(job, req.bboxes))


class SaveCell(BaseModel):
    bbox: list[float]
    name: str = ""
    price_raw: str = ""


class SaveReq(BaseModel):
    cells: list[SaveCell]


def _order_cells(cells: list[SaveCell]) -> list[dict]:
    """Đánh số lại theo thứ tự đọc: hàng (trên -> dưới) rồi cột (trái -> phải)."""
    from yolo_cells import _cluster_1d

    if not cells:
        return []
    boxes = [[int(round(v)) for v in c.bbox] for c in cells]
    mh = float(np.median([b[3] - b[1] for b in boxes]))
    cy = [(b[1] + b[3]) / 2 for b in boxes]
    row = _cluster_1d(cy, 0.5 * mh)
    rank = {r: k for k, r in enumerate(sorted(set(row), key=lambda r: min(y for y, q in zip(cy, row) if q == r)))}
    order = sorted(range(len(cells)), key=lambda i: (rank[row[i]], boxes[i][0]))
    out, col_in_row = [], {}
    for n, i in enumerate(order, start=1):
        r = rank[row[i]]
        col_in_row[r] = col_in_row.get(r, 0) + 1
        cell = {"cell_id": n, "row": r + 1, "col": col_in_row[r], "bbox": boxes[i]}
        _apply_info(cell, {"name": cells[i].name.strip() or None, "price_raw": cells[i].price_raw.strip() or None})
        out.append(cell)
    return out


@router.post("/api/menu/save/{image:path}")
def menu_save(image: str, req: SaveReq):
    _poster_path(image)
    cells = _order_cells(req.cells)
    with _lock:
        data = _load()
        if MENU_JSON.exists():
            BACKUP_JSON.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(MENU_JSON, BACKUP_JSON)
        old = next((m for m in data if m["image"] == image), None)
        layout = dict((old or {}).get("layout") or {})
        layout.update({"edited": True, "rows": max((c["row"] for c in cells), default=0),
                       "cols": max((c["col"] for c in cells), default=0)})
        entry = {"image": image, "layout": layout, "cells": cells}
        data = [entry if m["image"] == image else m for m in data] if old else data + [entry]
        if not cells:  # lưu rỗng = gỡ menu khỏi hệ thống
            data = [m for m in data if m["image"] != image]
        tmp = MENU_JSON.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(MENU_JSON)
    return {"image": image, "saved": bool(cells), "layout": layout, "cells": _cells_out(cells)}


@router.get("/menus", response_class=HTMLResponse)
def menus_page():
    return PAGE


PAGE = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sửa ô menu</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1b;--muted:#6b6a66;--line:#e4e2dc;--accent:#c2410c;--box:#16a34a;--sel:#c026d3;--warn:#b45309}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{padding:12px 20px;border-bottom:1px solid var(--line);background:var(--card);display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header h1{margin:0;font-size:18px}
header a{color:var(--accent);text-decoration:none;font-size:13px}
select,button,input{font:inherit}
select{padding:7px;border:1px solid var(--line);border-radius:8px;background:#fff;min-width:260px;max-width:100%}
button{border:0;border-radius:8px;padding:7px 12px;background:#eee;cursor:pointer;font-weight:600}
button.primary{background:var(--accent);color:#fff}
button:disabled{opacity:.5;cursor:default}
main{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(320px,1fr);gap:16px;padding:16px 20px}
@media(max-width:900px){main{grid-template-columns:1fr;padding:12px}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}
.tools{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
#status{color:var(--muted);font-size:13px}
#status.err{color:#b91c1c}
#stage{position:relative;user-select:none;touch-action:none;line-height:0;cursor:crosshair}
#stage img{width:100%;display:block;border-radius:6px}
.box{position:absolute;border:2px solid var(--box);background:rgba(22,163,74,.08);cursor:move}
.box.sel{border-color:var(--sel);background:rgba(192,38,211,.12);z-index:2}
.box .id{position:absolute;left:0;top:0;background:var(--box);color:#fff;font:600 12px/1 system-ui;padding:3px 5px}
.box.sel .id{background:var(--sel)}
.h{position:absolute;width:12px;height:12px;background:#fff;border:2px solid var(--sel);display:none}
.box.sel .h{display:block}
.h.nw{left:-7px;top:-7px;cursor:nwse-resize}.h.ne{right:-7px;top:-7px;cursor:nesw-resize}
.h.sw{left:-7px;bottom:-7px;cursor:nesw-resize}.h.se{right:-7px;bottom:-7px;cursor:nwse-resize}
.draft{position:absolute;border:2px dashed var(--sel);pointer-events:none}
table{width:100%;border-collapse:collapse}
td,th{padding:5px 4px;border-bottom:1px solid var(--line);vertical-align:middle;text-align:left}
th{font-size:12px;color:var(--muted)}
td input{width:100%;padding:5px 6px;border:1px solid var(--line);border-radius:6px}
td.n{width:28px;font-weight:600;color:var(--muted)}
td.p{width:96px}
tr.sel td{background:#fdf4ff}
tr.warn input.name,tr.warn input.price{border-color:#f59e0b;background:#fffbeb}
.help{color:var(--muted);font-size:12.5px;margin:8px 0 0;line-height:1.6}
.dirty{color:var(--warn);font-weight:600}
</style></head>
<body>
<header>
  <h1>✏️ Sửa ô menu</h1>
  <select id="poster"></select>
  <span id="info" class="help" style="margin:0"></span>
  <a href="/">← Trang tính tiền</a>
</header>
<main>
  <section class="card">
    <div class="tools">
      <button id="autoGrid" title="Chỉ chia ô, nhanh">Tự chia ô</button>
      <button id="autoAll" title="Chia ô + đọc tên/giá, 30-60 giây">Tự chia ô + đọc tên</button>
      <button id="del" disabled>Xoá ô đang chọn</button>
      <button id="clear">Xoá hết ô</button>
      <span id="status"></span>
    </div>
    <div id="stage"><img id="img" alt="" draggable="false"></div>
    <p class="help">Kéo trên vùng trống để <b>vẽ ô mới</b> · Kéo ô để <b>di chuyển</b> · Kéo 4 góc của ô đang chọn để <b>đổi cỡ</b> ·
      <b>Delete</b> xoá ô đang chọn. Mỗi ô nên bao cả <b>ảnh món + tên + giá</b> (nét khách khoanh/ghi số nằm trong ô nào thì tính cho món đó).</p>
  </section>
  <section class="card">
    <div class="tools">
      <button id="readSel" disabled>Đọc lại tên/giá ô đang chọn</button>
      <button id="readAll">Đọc lại tên/giá tất cả</button>
      <button id="save" class="primary">Lưu</button>
      <span id="dirty"></span>
    </div>
    <table><thead><tr><th>#</th><th>Tên món</th><th>Giá</th></tr></thead><tbody id="rows"></tbody></table>
    <p class="help">Giá ghi như trên poster: <code>25K</code>, <code>20K - 25K</code> (món 2 mức giá), <code>79K/HŨ</code>.
      Ô vàng = thiếu tên hoặc giá. Bấm <b>Lưu</b> sẽ đánh số lại theo thứ tự đọc (trái → phải, trên → dưới) và ghi vào <code>menus.json</code>;
      trang tính tiền dùng được ngay. Lưu khi không còn ô nào = gỡ menu khỏi hệ thống.</p>
  </section>
</main>
<script>
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
let image = null, cells = [], sel = -1, dirty = false, natW = 1, natH = 1, list = [];

function status(t, err){ $("#status").textContent = t || ""; $("#status").className = err ? "err" : ""; }
function setDirty(v){ dirty = v; $("#dirty").innerHTML = v ? '<span class="dirty">● Chưa lưu</span>' : ""; }
const scale = () => $("#img").clientWidth / natW;
const enc = s => s.split("/").map(encodeURIComponent).join("/");

async function api(url, opts){
  const r = await fetch(url, opts);
  if(!r.ok) throw new Error((await r.json().catch(()=>({}))).detail || r.statusText);
  return r.json();
}

async function loadList(keep){
  list = await api("/api/menu/list");
  $("#poster").innerHTML = list.map(p => `<option value="${esc(p.image)}">${p.cells ? "✓ " : "· "}${esc(p.image)}${p.cells ? ` (${p.cells} ô)` : ""}</option>`).join("");
  const want = keep || new URLSearchParams(location.search).get("image") || (list[0] && list[0].image);
  if(want){ $("#poster").value = want; }
}

async function openPoster(img){
  if(dirty && !confirm("Menu đang sửa chưa lưu. Bỏ thay đổi?")){ $("#poster").value = image; return; }
  image = img; sel = -1; setDirty(false);
  history.replaceState(null, "", "?image=" + encodeURIComponent(img));
  status("Đang tải…");
  const d = await api("/api/menu/get/" + enc(img));
  cells = d.cells;
  $("#info").textContent = d.saved ? `Đã có trong hệ thống · ${d.cells.length} ô` + (d.layout && d.layout.edited ? " · đã sửa tay" : "") : "Chưa setup: bấm “Tự chia ô + đọc tên” hoặc vẽ ô bằng tay";
  $("#img").onload = () => { natW = $("#img").naturalWidth; natH = $("#img").naturalHeight; render(); status(""); };
  $("#img").src = "/api/menu/poster/" + enc(img);
}

function render(){
  const s = scale();
  document.querySelectorAll("#stage .box").forEach(e => e.remove());
  cells.forEach((c, i) => {
    const [x1, y1, x2, y2] = c.bbox, b = document.createElement("div");
    b.className = "box" + (i === sel ? " sel" : "");
    b.style.cssText = `left:${x1*s}px;top:${y1*s}px;width:${(x2-x1)*s}px;height:${(y2-y1)*s}px`;
    b.innerHTML = `<span class="id">${i+1}</span>` + ["nw","ne","sw","se"].map(h => `<span class="h ${h}" data-h="${h}"></span>`).join("");
    b.dataset.i = i;
    $("#stage").append(b);
  });
  $("#rows").innerHTML = cells.map((c, i) => `<tr data-i="${i}" class="${i === sel ? "sel" : ""} ${(!c.name || !c.price_raw) ? "warn" : ""}">
      <td class="n">${i+1}</td><td><input class="name" data-i="${i}" value="${esc(c.name)}"></td>
      <td class="p"><input class="price" data-i="${i}" value="${esc(c.price_raw)}"></td></tr>`).join("") ||
    `<tr><td colspan="3" class="help">Chưa có ô nào.</td></tr>`;
  $("#del").disabled = $("#readSel").disabled = sel < 0;
}

function select(i){ sel = i; render(); if(i >= 0){ const r = document.querySelector(`tr[data-i="${i}"]`); r && r.scrollIntoView({block:"nearest"}); } }

// ---- chuột: vẽ / kéo / đổi cỡ (toạ độ lưu theo pixel ảnh gốc)
let drag = null;
function pt(e){ const r = $("#stage").getBoundingClientRect(), s = scale();
  return [Math.min(natW, Math.max(0, (e.clientX - r.left) / s)), Math.min(natH, Math.max(0, (e.clientY - r.top) / s))]; }
$("#stage").addEventListener("pointerdown", e => {
  if(!image) return;
  $("#stage").setPointerCapture(e.pointerId);
  const p = pt(e), boxEl = e.target.closest(".box");
  if(boxEl){
    const i = +boxEl.dataset.i; select(i);
    drag = {mode: e.target.dataset.h || "move", i, start: p, orig: cells[i].bbox.slice()};
  } else {
    select(-1);
    const d = document.createElement("div"); d.className = "draft"; $("#stage").append(d);
    drag = {mode: "new", start: p, el: d};
  }
});
$("#stage").addEventListener("pointermove", e => {
  if(!drag) return;
  const [x, y] = pt(e), [sx, sy] = drag.start, s = scale();
  if(drag.mode === "new"){
    const [x1, y1, x2, y2] = [Math.min(sx, x), Math.min(sy, y), Math.max(sx, x), Math.max(sy, y)];
    drag.el.style.cssText = `left:${x1*s}px;top:${y1*s}px;width:${(x2-x1)*s}px;height:${(y2-y1)*s}px`;
    drag.cur = [x1, y1, x2, y2]; return;
  }
  let [x1, y1, x2, y2] = drag.orig; const dx = x - sx, dy = y - sy;
  if(drag.mode === "move"){
    const w = x2 - x1, h = y2 - y1;
    x1 = Math.min(natW - w, Math.max(0, x1 + dx)); y1 = Math.min(natH - h, Math.max(0, y1 + dy)); x2 = x1 + w; y2 = y1 + h;
  } else {
    if(drag.mode.includes("w")) x1 = Math.min(x2 - 10, x1 + dx);
    if(drag.mode.includes("e")) x2 = Math.max(x1 + 10, x2 + dx);
    if(drag.mode.includes("n")) y1 = Math.min(y2 - 10, y1 + dy);
    if(drag.mode.includes("s")) y2 = Math.max(y1 + 10, y2 + dy);
  }
  cells[drag.i].bbox = [x1, y1, x2, y2].map(Math.round); drag.moved = true;
  const b = document.querySelector(`.box[data-i="${drag.i}"]`);
  b.style.cssText = `left:${x1*s}px;top:${y1*s}px;width:${(x2-x1)*s}px;height:${(y2-y1)*s}px`;
});
$("#stage").addEventListener("pointerup", () => {
  if(!drag) return;
  if(drag.mode === "new"){
    drag.el.remove();
    const b = drag.cur;
    if(b && (b[2]-b[0]) * scale() > 12 && (b[3]-b[1]) * scale() > 12){
      cells.push({bbox: b.map(Math.round), name: "", price_raw: ""}); setDirty(true); select(cells.length - 1);
    }
  } else if(drag.moved){ setDirty(true); }
  drag = null;
});
window.addEventListener("resize", () => image && render());

// ---- bảng tên/giá
$("#rows").addEventListener("input", e => {
  const i = +e.target.dataset.i; if(isNaN(i)) return;
  cells[i][e.target.classList.contains("name") ? "name" : "price_raw"] = e.target.value; setDirty(true);
  e.target.closest("tr").classList.toggle("warn", !cells[i].name || !cells[i].price_raw);
});
$("#rows").addEventListener("focusin", e => { const i = +e.target.dataset.i; if(!isNaN(i) && i !== sel){ sel = i;
  document.querySelectorAll(".box").forEach(b => b.classList.toggle("sel", +b.dataset.i === i));
  document.querySelectorAll("#rows tr").forEach(r => r.classList.toggle("sel", +r.dataset.i === i));
  $("#del").disabled = $("#readSel").disabled = false; } });

function delSel(){ if(sel < 0) return; cells.splice(sel, 1); sel = -1; setDirty(true); render(); }
$("#del").onclick = delSel;
document.addEventListener("keydown", e => { if((e.key === "Delete") && document.activeElement.tagName !== "INPUT") delSel(); });
$("#clear").onclick = () => { if(cells.length && confirm("Xoá hết ô của menu này?")){ cells = []; sel = -1; setDirty(true); render(); } };

async function busy(label, fn){
  document.querySelectorAll("button").forEach(b => b.disabled = true); status(label);
  try{ await fn(); status(""); } catch(err){ status("Lỗi: " + err.message, true); }
  document.querySelectorAll("button").forEach(b => b.disabled = false); render();
}
async function auto(names){
  if(cells.length && !confirm("Thay các ô hiện tại bằng ô tự động?")) return;
  await busy(names ? "Đang chia ô và đọc tên/giá (30–60 giây)…" : "Đang chia ô…", async () => {
    const d = await api(`/api/menu/auto/${enc(image)}?names=${names}`, {method: "POST"});
    cells = d.cells; sel = -1; setDirty(true);
    status(`Cách chia: ${d.layout && d.layout.method} · ${cells.length} ô`);
  });
}
$("#autoGrid").onclick = () => auto(false);
$("#autoAll").onclick = () => auto(true);
async function read(idx){
  await busy(`Đang đọc tên/giá ${idx.length} ô…`, async () => {
    const out = await api("/api/menu/read/" + enc(image), {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({bboxes: idx.map(i => cells[i].bbox)})});
    idx.forEach((i, k) => { if(out[k].name){ cells[i].name = out[k].name; cells[i].price_raw = out[k].price_raw; } });
    setDirty(true);
  });
}
$("#readSel").onclick = () => sel >= 0 && read([sel]);
$("#readAll").onclick = () => cells.length && read(cells.map((_, i) => i));
$("#save").onclick = () => busy("Đang lưu…", async () => {
  const d = await api("/api/menu/save/" + enc(image), {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({cells})});
  cells = d.cells; sel = -1; setDirty(false);
  $("#info").textContent = d.saved ? `Đã lưu · ${cells.length} ô · đã sửa tay` : "Đã gỡ menu khỏi hệ thống";
  await loadList(image);
});
$("#poster").onchange = e => openPoster(e.target.value);
window.addEventListener("beforeunload", e => { if(dirty){ e.preventDefault(); e.returnValue = ""; } });
loadList().then(() => $("#poster").value && openPoster($("#poster").value)).catch(err => status("Lỗi: " + err.message, true));
</script>
</body></html>"""
