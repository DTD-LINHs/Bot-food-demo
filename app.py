"""Giao diện demo Bot food: nạp ảnh đơn hàng -> danh sách món đã order + tổng tiền.

Chạy:  python app.py      rồi mở http://127.0.0.1:8000  (sửa ô menu: http://127.0.0.1:8000/menus)
(Key OpenAI lấy từ .env như các script khác.)
"""
import base64
import time
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from menu_editor import router as menu_router
from process_order import IMG_EXTS, _get_client, _get_index, process_order

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "outputs" / "uploads"
VIS_DIR = BASE_DIR / "outputs" / "vis_debug" / "web"
SAMPLE_DIRS = ["phone_annotated", "handwritten_orders"]

app = FastAPI(title="Bot food demo")
app.include_router(menu_router)  # trang sửa ô menu: /menus


@app.on_event("startup")
def _warmup():
    _get_client()
    _get_index()  # nạp từ điển menu + poster 1 lần để lần bấm đầu tiên không bị chậm


def _run(path: Path) -> dict:
    vis = VIS_DIR / f"{path.stem}_{uuid.uuid4().hex[:6]}.jpg"
    t0 = time.time()
    res = process_order(path, vis_out=vis)
    res["seconds"] = round(time.time() - t0, 1)
    if vis.exists():  # ảnh căn trên poster: nét khách vẽ tô đỏ, ô được chọn khung xanh (chỉ kiểu 1/2)
        res["vis_jpg"] = base64.b64encode(vis.read_bytes()).decode()
    return res


@app.post("/api/order")
def api_order(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in IMG_EXTS:
        raise HTTPException(400, "Chỉ nhận ảnh .jpg, .jpeg, .png, .webp")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}{ext}"
    path.write_bytes(file.file.read())
    return _run(path)


@app.get("/api/samples")
def api_samples():
    return [f"{d}/{p.name}" for d in SAMPLE_DIRS for p in sorted((BASE_DIR / "data" / d).glob("*"))
            if p.suffix.lower() in IMG_EXTS]


def _sample_path(name: str) -> Path:
    d, _, f = name.partition("/")
    p = (BASE_DIR / "data" / d / f).resolve()
    if d not in SAMPLE_DIRS or p.parent != (BASE_DIR / "data" / d).resolve() or not p.is_file():
        raise HTTPException(404, "Không có ảnh mẫu này")
    return p


@app.get("/api/sample-image/{name:path}")
def api_sample_image(name: str):
    return FileResponse(_sample_path(name))


@app.post("/api/sample/{name:path}")
def api_sample(name: str):
    return _run(_sample_path(name))


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


PAGE = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bot food demo</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1b;--muted:#6b6a66;--line:#e4e2dc;--accent:#c2410c;--ok:#15803d;--warn:#b45309;--warnbg:#fef3c7}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{padding:18px 24px;border-bottom:1px solid var(--line);background:var(--card);display:flex;align-items:baseline;gap:12px}
header h1{margin:0;font-size:20px}
header span{color:var(--muted);font-size:14px}
main{display:grid;grid-template-columns:minmax(300px,1fr) minmax(340px,1.2fr);gap:20px;padding:20px 24px;max-width:1300px;margin:0 auto}
@media(max-width:860px){main{grid-template-columns:1fr;padding:16px}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px}
h2{font-size:15px;margin:0 0 12px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
#drop{border:2px dashed var(--line);border-radius:10px;padding:26px;text-align:center;cursor:pointer;color:var(--muted);transition:.15s}
#drop.over,#drop:hover{border-color:var(--accent);color:var(--accent);background:#fff7ed}
#preview{display:none;margin-top:14px;width:100%;max-height:520px;object-fit:contain;border-radius:8px;border:1px solid var(--line);background:#fafafa}
.row{display:flex;gap:10px;margin-top:14px;flex-wrap:wrap;align-items:center}
button{font:inherit;border:0;border-radius:8px;padding:10px 18px;background:var(--accent);color:#fff;font-weight:600;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
select{font:inherit;padding:9px;border:1px solid var(--line);border-radius:8px;background:#fff;min-width:0;flex:1}
.muted{color:var(--muted);font-size:13px}
.badge{display:inline-block;padding:3px 10px;border-radius:99px;font-size:13px;font-weight:600;background:#eef2ff;color:#3730a3;margin-right:6px}
.badge.warn{background:var(--warnbg);color:var(--warn)}
.badge.ok{background:#dcfce7;color:var(--ok)}
table{width:100%;border-collapse:collapse;margin-top:12px}
th,td{padding:9px 6px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-size:13px;color:var(--muted);font-weight:600}
td.n,th.n{text-align:right;white-space:nowrap}
tr.flag td{background:#fffbeb}
.note{display:block;color:var(--warn);font-size:13px;margin-top:2px}
.written{display:block;color:var(--muted);font-size:13px}
.total{display:flex;justify-content:space-between;font-size:20px;font-weight:700;padding:14px 6px 4px}
.msg{white-space:pre-wrap;background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:12px;margin-top:14px;font-size:14px}
.empty{color:var(--muted);text-align:center;padding:40px 0}
.spin{display:inline-block;width:16px;height:16px;border:2px solid #fff;border-right-color:transparent;border-radius:50%;animation:s .8s linear infinite;vertical-align:-3px;margin-right:6px}
@keyframes s{to{transform:rotate(360deg)}}
details{margin-top:14px}
details img{width:100%;border-radius:8px;border:1px solid var(--line);margin-top:8px}
.err{color:#b91c1c}
</style></head>
<body>
<header><h1>🍜 Bot food</h1><span>Nạp ảnh đơn hàng → danh sách món & tổng tiền</span><a href="/menus" style="margin-left:auto;color:var(--accent);text-decoration:none;font-size:14px">✏️ Sửa ô menu</a></header>
<main>
  <section class="card">
    <h2>Ảnh đơn hàng</h2>
    <div id="drop">Kéo thả ảnh vào đây, hoặc <b>bấm để chọn ảnh</b><br>
      <span class="muted">Menu đã khoanh / tick / ghi số, hoặc danh sách viết tay</span></div>
    <input id="file" type="file" accept="image/*" hidden>
    <div class="row">
      <select id="samples"><option value="">— hoặc chọn ảnh mẫu —</option></select>
    </div>
    <img id="preview" alt="">
    <div class="row">
      <button id="go" disabled>Tính tiền</button>
      <span id="status" class="muted"></span>
    </div>
  </section>
  <section class="card">
    <h2>Món đã order</h2>
    <div id="result"><div class="empty">Chưa có đơn. Nạp ảnh rồi bấm “Tính tiền”.</div></div>
  </section>
</main>
<script>
const $ = s => document.querySelector(s);
const vnd = v => v == null ? "?" : v.toLocaleString("vi-VN") + "đ";
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const TYPE = {menu_marks:"Đánh dấu trên menu", handwritten_list:"Danh sách viết tay",
              printed_menu:"Menu chưa setup", other:"Không phải đơn"};
let picked = null;   // {file} hoặc {sample}

function pickFile(f){
  if(!f || !f.type.startsWith("image/")) return;
  picked = {file:f}; $("#samples").value = "";
  $("#preview").src = URL.createObjectURL(f); $("#preview").style.display = "block";
  $("#go").disabled = false; $("#status").textContent = f.name;
}
$("#drop").onclick = () => $("#file").click();
$("#file").onchange = e => pickFile(e.target.files[0]);
["dragover","dragenter"].forEach(ev => $("#drop").addEventListener(ev, e => {e.preventDefault(); $("#drop").classList.add("over")}));
["dragleave","drop"].forEach(ev => $("#drop").addEventListener(ev, e => {e.preventDefault(); $("#drop").classList.remove("over")}));
$("#drop").addEventListener("drop", e => pickFile(e.dataTransfer.files[0]));
document.addEventListener("paste", e => { const f = [...e.clipboardData.files][0]; if(f) pickFile(f); });

fetch("/api/samples").then(r => r.json()).then(list => {
  for(const s of list){ const o = document.createElement("option"); o.value = s; o.textContent = s; $("#samples").append(o); }
});
$("#samples").onchange = e => {
  const s = e.target.value; if(!s) return;
  picked = {sample:s};
  $("#preview").src = "/api/sample-image/" + encodeURI(s); $("#preview").style.display = "block";
  $("#go").disabled = false; $("#status").textContent = s;
};

$("#go").onclick = async () => {
  if(!picked) return;
  $("#go").disabled = true; $("#go").innerHTML = '<span class="spin"></span>Đang đọc đơn…';
  $("#result").innerHTML = '<div class="empty">Đang xử lý, thường mất 5–20 giây…</div>';
  try{
    let r;
    if(picked.file){ const fd = new FormData(); fd.append("file", picked.file); r = await fetch("/api/order", {method:"POST", body:fd}); }
    else r = await fetch("/api/sample/" + encodeURI(picked.sample), {method:"POST"});
    if(!r.ok) throw new Error((await r.json().catch(()=>({}))).detail || r.statusText);
    render(await r.json());
  }catch(err){ $("#result").innerHTML = `<div class="empty err">Lỗi: ${esc(err.message)}</div>`; }
  $("#go").disabled = false; $("#go").textContent = "Tính tiền";
};

function render(d){
  let h = `<div><span class="badge">${esc(TYPE[d.order_type] || d.order_type)}</span>` +
          (d.needs_check ? '<span class="badge warn">Cần quán xác nhận</span>' : '<span class="badge ok">OK</span>') +
          `<span class="muted">${d.menu ? "Menu: " + esc(d.menu) + " · " : ""}${d.seconds}s</span></div>`;
  if(d.items.length){
    h += `<table><thead><tr><th>Món</th><th class="n">Đơn giá</th><th class="n">SL</th><th class="n">Thành tiền</th></tr></thead><tbody>`;
    for(const it of d.items){
      const opts = (it.price_options_vnd || []).length > 1 ? `<span class="written">Các mức giá: ${it.price_options_vnd.map(vnd).join(" / ")}</span>` : "";
      const written = it.written && it.written !== it.name ? `<span class="written">Khách viết: “${esc(it.written)}”</span>` : "";
      h += `<tr class="${it.note ? "flag" : ""}"><td><b>${esc(it.name || "(không khớp món nào)")}</b>${written}${opts}` +
           `${it.note ? `<span class="note">⚠ ${esc(it.note)}</span>` : ""}</td>` +
           `<td class="n">${vnd(it.price_vnd)}</td><td class="n">${it.qty ?? "?"}</td><td class="n">${vnd(it.subtotal_vnd)}</td></tr>`;
    }
    h += `</tbody></table><div class="total"><span>Tổng cộng</span><span>${vnd(d.total_vnd)}</span></div>`;
  }
  h += `<div class="muted" style="margin-top:12px">Tin nhắn bot gửi khách:</div><div class="msg">${esc(d.reply)}</div>`;
  if(d.vis_jpg) h += `<details><summary class="muted">Xem nét khách vẽ đã nhận diện (đỏ) và ô được chọn (xanh)</summary><img src="data:image/jpeg;base64,${d.vis_jpg}"></details>`;
  $("#result").innerHTML = h;
}
</script>
</body></html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
