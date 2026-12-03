# Bot food demo: hướng dẫn chạy từ đầu

Khách gửi ảnh đơn hàng, bot trả về danh sách món, số lượng và tổng tiền.
Bot đọc được 3 kiểu đơn:

1. Ghi số vào ô món trên menu. Số ghi vào là số lượng.
2. Khoanh tròn hoặc tick vào món trên menu. Mỗi món được tính số lượng 1.
3. Danh sách viết tay theo dạng `tên món - số lượng : giá`.

## 1. Cài đặt (làm 1 lần)

Cần Python 3.10 trở lên. Đã chạy thử trên Python 3.14.

```bash
pip install -r requirements.txt
```

Tạo file `.env` trong thư mục dự án, nội dung:

```
OPENAI_API_KEY=sk-...
```

Các script tự đọc key từ `.env`, không cần đặt biến môi trường.
Muốn đổi model thì thêm dòng `VLM_MODEL=...` vào `.env`. Mặc định là `gpt-4.1`, model cho kết quả tốt nhất trong các lần thử.

Hai file model `models/yolov8s-worldv2.pt` và `models/clip/ViT-B-32.pt` đã có sẵn.
Nếu thiếu, `ultralytics` sẽ tự tải về ở lần chạy đầu.

## 2. Cấu trúc thư mục

```
bot_food_demo/
├── process_order.py        # lệnh chính: đọc mọi loại đơn
├── read_marks.py           # kiểu 1, 2: đơn đánh dấu trên menu
├── read_list.py            # kiểu 3: danh sách viết tay
├── grid_extract.py         # setup menu: sinh menus.json
├── yolo_cells.py           # YOLO tìm vị trí ô món (grid_extract dùng)
├── menus.json              # từ điển menu: vị trí ô, tên món, giá
├── grid_layouts_cache.json # cache bố cục (dự phòng khi YOLO không tìm được ô)
├── data/
│   ├── posters/            # ảnh menu gốc, chưa đánh dấu (BẮT BUỘC giữ lại)
│   ├── phone_annotated/    # ảnh test kiểu 1, 2
│   └── handwritten_orders/ # ảnh test kiểu 3
├── models/
│   ├── yolov8s-worldv2.pt  # YOLO-World
│   └── clip/ViT-B-32.pt    # CLIP cho YOLO-World (338 MB)
├── outputs/                # kết quả pred_*.json + ảnh debug vis_debug/ (xoá thoải mái)
└── _archive/               # code/kết quả của cách làm cũ, không còn dùng
```

## 3. Setup menu (mỗi menu làm 1 lần)

Thêm một menu mới:

1. Chép ảnh menu gốc (chưa đánh dấu) vào `data/posters/`, ví dụ `image12.jpg`.
2. Chạy:

```bash
python grid_extract.py image12.jpg
```

Script chỉ xử lý ảnh này, mất khoảng 1 phút. YOLO tìm vị trí các ô món, sau đó GPT đọc tên món và giá trong từng ô.
Kết quả được **gộp** vào `menus.json`, các menu khác giữ nguyên.
Script in ra tên và giá từng ô. Ảnh kiểm tra được lưu ở `outputs/vis_debug/grid_image12.jpg`, mỗi ô có khung xanh và số thứ tự.

Chạy `python grid_extract.py` không kèm tên file thì script setup lại **tất cả** poster và **ghi đè** `menus.json`. Lệnh này mất vài phút, và các chỗ đã sửa tay sẽ bị mất.

**Nếu tên hoặc giá bị đọc sai:**

- Mở `menus.json`, tìm `"image": "image12.jpg"`, sửa thẳng `name` hoặc `price_raw` / `price_vnd` / `price_options_vnd` của ô bị sai. Số ô (`cell_id`) khớp với số trong ảnh kiểm tra.
- Không cần tắt bật lại `app.py`: lần tính tiền tiếp theo sẽ tự nạp lại `menus.json`.
- Hai ô bị đọc ra cùng tên thì script tự đọc lại riêng hai ô đó. Nếu vẫn trùng, script in cảnh báo `[!] Tên món trùng`, khi đó sửa tay như trên.

### Sửa ô menu bằng giao diện

Setup tự động chưa đúng với mọi mẫu poster: menu nhiều chữ hoặc hình trang trí có thể bị chia ô sai. Khi đó dùng trang sửa ô:

1. Chạy `python app.py`, mở http://127.0.0.1:8000/menus (hoặc bấm **✏️ Sửa ô menu** ở trang tính tiền).
2. Chọn poster. Dấu ✓ là menu đã có trong hệ thống.
3. Với poster chưa setup, bấm **Tự chia ô + đọc tên** (30–60 giây) để có bản đề xuất. **Tự chia ô** chỉ chia ô, nhanh hơn.
4. Sửa ô trên ảnh:
   - kéo trên vùng trống để vẽ ô mới;
   - kéo ô để di chuyển, kéo 4 góc để đổi cỡ;
   - phím Delete để xoá ô.

   Mỗi ô nên bao cả ảnh món, tên và giá.
5. Sửa tên và giá ở bảng bên phải, hoặc bấm **Đọc lại tên/giá** để GPT đọc lại từ đúng ô đó.
6. Bấm **Lưu**. Trang đánh số ô lại theo thứ tự đọc rồi ghi vào `menus.json`. Trang tính tiền dùng được ngay, không cần khởi động lại.

Mỗi lần lưu, bản `menus.json` trước đó được giữ ở `_archive/menus_autobackup.json`. Lưu khi không còn ô nào thì menu bị gỡ khỏi hệ thống.

Lưu ý: ảnh poster phải giữ nguyên trong `data/posters/`. Bước đọc đơn cần ảnh gốc để so với ảnh khách gửi.

## 4. Đọc đơn hàng

Đọc một hoặc nhiều ảnh:

```bash
python process_order.py duong_dan/anh_don.jpg
```

Không truyền ảnh nào thì script chạy hết `data/phone_annotated/` và `data/handwritten_orders/`:

```bash
python process_order.py
```

Script tự chọn cách đọc:

- **Ảnh khớp một menu đã setup** thì đọc theo kiểu 1 và 2. Script căn ảnh khách gửi trùng lên poster gốc rồi tách nét khách vẽ. Nét nằm ở ô nào thì tính cho món đó. Cuối cùng GPT đọc nét đó là số, vòng khoanh, tick hay dấu X.
- **Không khớp menu nào** thì đọc theo kiểu 3. GPT chép lại danh sách viết tay, sau đó code dò từng dòng với tên món trong từ điển menu.
- **Menu in sẵn nhưng chưa setup**, hoặc ảnh không phải đơn đặt món: bot **không tự tính tiền**. Kết quả có `order_type` là `printed_menu` hoặc `other` và `needs_check = true`. Bot trả lời khách là menu chưa có trong hệ thống. Muốn bot đọc được menu này thì setup nó theo bước 3.

Mỗi ảnh in ra câu trả lời gửi khách, ví dụ:

```
Đơn của bạn:
- Bánh tráng trộn tóp mỡ x1 (25.000đ) = 25.000đ
- Bánh mì nướng x1 (15.000đ) = 15.000đ  [cần xác nhận: đánh dấu X — chọn món hay gạch bỏ?]
Tổng: 40.000đ
(Có món cần xác nhận lại, quán sẽ kiểm tra trước khi chốt đơn.)
```

Kết quả đầy đủ được ghi vào `outputs/pred_all_orders.json`.
Ảnh kiểm tra nằm ở `outputs/vis_debug/process/`: nét khách vẽ tô đỏ, ô được chọn có khung xanh.

Đơn có `needs_check = true` nghĩa là có món quán cần xem lại trước khi chốt. Các trường hợp:

- đơn có dấu X;
- không đọc rõ nét đánh dấu;
- món viết tay không khớp món nào trong menu;
- giá khách ghi khác giá trên menu;
- món có 2 mức giá (ví dụ `25K - 30K`) mà không biết khách chọn mức nào.

**Món có 2 mức giá.** Trong `menus.json`, mỗi món có `price_options_vnd` (mọi mức giá) và `price_vnd` (mức thấp nhất).

- Đơn viết tay (kiểu 3): khách ghi đúng một trong các mức thì lấy mức đó, không gắn cờ. Khách không ghi giá, hoặc ghi giá không thuộc mức nào, thì tạm tính mức thấp nhất và gắn cờ.
- Đơn đánh dấu trên menu (kiểu 1, 2): nét khoanh không cho biết mức giá, nên luôn tạm tính mức thấp nhất và gắn cờ.

## Giao diện demo

```bash
python app.py
```

Mở trình duyệt vào http://127.0.0.1:8000. Có 3 cách nạp ảnh: kéo thả, bấm để chọn file, hoặc dán bằng Ctrl+V. Cũng có thể chọn ảnh mẫu trong ô danh sách. Bấm **Tính tiền** để xem kết quả.

Kết quả gồm:
- bảng món đã order: tên món, đơn giá, số lượng, thành tiền;
- tổng cộng;
- cảnh báo cho món cần xác nhận;
- tin nhắn bot gửi khách.

Với đơn đánh dấu trên menu, có thể mở xem nét khách vẽ mà hệ thống đã nhận diện.

Ảnh tải lên được lưu ở `outputs/uploads/`.

## 5. Gọi từ code (khi gắn vào bot)

```python
from process_order import process_order

res = process_order("anh_khach_gui.jpg")
res["reply"]        # câu trả lời gửi khách
res["total_vnd"]    # tổng tiền
res["items"]        # mỗi món: name, price_vnd, qty, subtotal_vnd, note
res["order_type"]   # "menu_marks" (kiểu 1 và 2) hoặc "handwritten_list" (kiểu 3)
res["needs_check"]  # True nếu quán cần xác nhận
```

Từ điển menu và poster được nạp một lần, các lần gọi sau dùng lại.

## 6. Chạy riêng từng phần (khi debug)

```bash
python read_marks.py    # chỉ kiểu 1 và 2, chạy data/phone_annotated/, ghi outputs/pred_orders.json
python read_list.py     # chỉ kiểu 3, chạy data/handwritten_orders/, ghi outputs/pred_list_orders.json
python read_list.py anh.png --menu image1.jpg   # chỉ định menu cho đơn viết tay
```

## 7. Kết quả trên bộ test

- Từ điển menu: đúng 66/68 tên món và 68/68 giá. Hai tên sai đều chỉ lệch một dấu.
- Đơn kiểu 1 và 2: đúng cả 18/18 đơn, cả món lẫn số lượng.
- Đơn kiểu 3: ảnh `list_01.png` đúng cả 6 món, tổng 258.000đ.

**Giới hạn:** toàn bộ ảnh test kiểu 1 và 2 đều được vẽ đè lên đúng file ảnh poster.
Chưa thử với ảnh chụp menu in trên giấy. Ảnh chụp thật bị lệch sáng, cong giấy, sai màu, nên việc tách nét có thể bị nhiễu.
