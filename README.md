# Tìm kiếm ảnh bông hoa theo nội dung

Ứng dụng local nhận một ảnh và trả đúng năm ảnh xếp giảm dần độ tương đồng. Chỉ dùng một bộ thuộc tính gồm **đặc trưng thị giác tự giám sát** và **đặc trưng thị giác học từ ảnh và văn bản**, trọng số 0,5/0,5. Tên tệp và nhãn hoa chỉ để hiển thị, đánh giá; không tham gia tính điểm.

## Phạm vi bản mã nguồn trên GitHub

Repository không chứa trọng số `models/**/*.safetensors`, dữ liệu local trong `data/`, kết quả chạy trong `artifacts/`, bản sao lưu, môi trường Python hoặc thông tin kết nối trong `.local/`. Các tệp này vẫn được giữ trên máy hiện tại; clone repository riêng sẽ chưa đủ để chạy demo.

Nguồn mô hình, revision và SHA-256 được giữ trong `config.json`; thẻ mô hình và cấu hình ở `models/dino/` và `models/siglip/`. Khi chuẩn bị máy khác, cần tải trọng số từ đúng nguồn công khai và revision này, đặt tại `models/dino/model.safetensors` và `models/siglip/model.safetensors`, rồi kiểm SHA-256. Dữ liệu ảnh, manifest và CSDL local cần được chuẩn bị riêng theo phạm vi bàn giao. Runtime chỉ đọc trọng số local, không tự tải mô hình.

## Chạy trên máy hiện tại

Từ PowerShell ở gốc workspace:

```powershell
Set-Location Ma_nguon
.venv/Scripts/python.exe -B -X utf8 mysql_admin.py start
.venv/Scripts/python.exe -B -X utf8 app.py
```

Mở http://127.0.0.1:8501, chọn ảnh và bấm **Tìm 5 ảnh tương đồng**. Trong **Giải thích kết quả**, có hai khoảng cách, phép cộng điểm, các tích tọa độ và tổng theo đoạn để tính lại. Ctrl+C dừng web; MySQL chạy riêng. Khởi động lại web sau khi tạo phiên dữ liệu mới. Các script Start_Demo.ps1 và Start_Database.ps1 nằm trong thư mục mã nguồn.

MySQL Community Server 8.4.3 / InnoDB chạy tại 127.0.0.1:3307, CSDL hecsdl_flowers. Thông tin kết nối chỉ lưu trong `.local/`; không đưa vào báo cáo hoặc nhật ký. Runtime đọc ảnh kết quả và đặc trưng từ MySQL, không dùng SQLite. Trọng số mô hình ở `models/`, đã khóa phiên và mã băm; suy luận không tải tệp hoặc gọi dịch vụ bên ngoài.

## Bộ thuộc tính và cách tính

- Nhóm tự giám sát dùng bộ mã hóa ảnh DINOv2 small có register: 384 giá trị/khung.
- Nhóm học từ ảnh và văn bản dùng nhánh ảnh SigLIP2 base: 768 giá trị/khung.
- Mỗi ảnh có khung toàn vùng hợp lệ và khung giữa khoảng 75% mỗi chiều: đúng bốn vectơ, tổng 2.304 giá trị. Mô hình được giữ cố định, không huấn luyện bằng nhãn hoa trong kho.
- Cả hai nhóm phản ánh chung các mẫu thị giác từ ảnh. Chúng không phải histogram màu, lưới nhị phân hoặc phép đếm cánh đổi tên.

Chuẩn hóa vectơ: `z = a / sqrt(sum(a_j²))`. Với từng nhóm, so bốn cặp toàn/giữa, lấy cosin lớn nhất: `c_m = max(sum(zq_j × zi_j))`. Vectơ được chuẩn hóa float32 nên tổng bình phương xấp xỉ 1. Khoảng cách `d_m = (1 - clip(c_m,-1,1))/2`; tổng `D = 0.5*d_1 + 0.5*d_2`; điểm `S = 1-D`.

Nếu biên truy vấn đủ trắng và tìm được hộp vùng phù hợp, trích thêm nhánh vùng rồi chọn **trọn nhánh có tổng D nhỏ hơn** cho từng ảnh kho. Giữ nhánh gốc khi bằng điểm. Không ghép khoảng cách tốt nhất của hai nhánh khác nhau. Các ngưỡng ở `white_foreground_crop` chỉ để chọn hộp, không tạo đặc trưng màu lưu kho.

Loại tự khớp byte và nhóm trùng đã gắn; quét toàn bộ ứng viên. Sắp theo `(D, image_id)` rồi lấy năm mã khác nhau, trước khi làm tròn. Thiếu năm ứng viên hoặc ảnh không hợp lệ sẽ báo lỗi. S không phải xác suất cùng loài.

## Dữ liệu và phiên xử lý

Phiên hiện tại **s_f4fc0e9186c20efd**, pipeline **p_5490846000f93fb9**: **1.041 ảnh, 124 nhãn thư mục, 4.164 vectơ**. Mỗi loại `dino_full`, `dino_center`, `siglip_full`, `siglip_center` có 1.041 bản ghi. Vectơ lưu `<f4`, bốn byte/số; `region_id=NULL`. Bảng `image_region` và các cột màu/hình dạng của `query_hit` chỉ giữ lịch sử; lượt mới không tạo vùng gallery và đặt các cột cũ NULL. Hai khoảng cách mới nằm trong `feature_trace_json`.

Danh mục nguồn ở `data/source_manifest.json`. Mã nhập kho kiểm đường dẫn, byte ảnh, loại/chiều/mã băm vectơ, mô hình và thư viện; ghi phiên xử lý, đặc trưng và snapshot trong giao dịch. Ảnh mới được trích lại. Vectơ nguồn cũ chỉ được dùng khi bằng chứng tương đương tại `data/visual_reuse_proof.json` khớp mã trích, tham số, mô hình, thư viện, ảnh và mã băm từng vectơ. Lần thu gọn giữ nguyên bốn vectơ của toàn bộ ảnh; ba ảnh được trích lại cho sai khác 0. Chạy nhập lại cùng dữ liệu kiểm toàn vẹn rồi trả `reused=true`.

Các phương pháp cũ đã được bỏ khỏi module chạy, CLI và API. Mã nội bộ E1 chỉ giữ để tương thích bản ghi và lời gọi cũ của chính phương pháp đang dùng. Không có tham số chọn phương pháp trên CLI hoặc giao diện. SQL migration và dữ liệu cũ giữ nguyên để đọc lịch sử; bản phục hồi mã trước thu gọn ở `../Docs/analysis/0005/single_method/_recovery/`.

Lệnh quản trị `migrate` cũ chỉ trả hướng dẫn sang bộ nhập hiện tại; không chạy lại thao tác chuyển SQLite lịch sử. Việc dựng trên máy sạch chưa được nghiệm thu.

```powershell
.venv/Scripts/python.exe -B -X utf8 cli.py ingest
.venv/Scripts/python.exe -B -X utf8 cli.py inspect
.venv/Scripts/python.exe -B -X utf8 cli.py search --image 'C:/duong-dan/anh-moi.png'
.venv/Scripts/python.exe -B -X utf8 cli.py inspect-query q_ab92f88d245c47ee
.venv/Scripts/python.exe -B -X utf8 cli.py evaluate
.venv/Scripts/python.exe -B -X utf8 -m pytest tests -q -p no:cacheprovider
```

`evaluate` là phép kiểm nội bộ trên vectơ ảnh kho, loại chính ảnh và nhóm trùng; chỉ dùng khung toàn/giữa, không có nhánh vùng truy vấn. Không gọi kết quả đó là đánh giá ảnh mới độc lập hoặc thời gian suy luận ảnh mới.

## Kiểm chứng sau thu gọn

31 kiểm thử đạt, gồm công thức độc lập, chuẩn hóa, xếp hạng, từ chối phương pháp đã bỏ, dữ liệu MySQL và HTTP. Tái tính 245 truy vấn từ vectơ đã lưu trên toàn kho cho đúng cùng năm mã, thứ tự và khoảng cách (sai khác lớn nhất 0). Kiểm giao diện mới với ảnh mơ trả năm ảnh, có phần tính chi tiết, không lỗi JavaScript. Bằng chứng ở `../Docs/analysis/0005/single_method/`.

Kết quả chất lượng trên 243 ảnh chính: 996/1.215 kết quả cùng lớp (81,98%); 218/243 kết quả đầu cùng lớp; 215/243 ca có ít nhất ba ảnh cùng lớp, 203/243 nếu xét đồng thời màu. Nguồn là hồ sơ thực nghiệm cũ và thứ hạng được xác nhận giữ nguyên; chưa chạy lại 245 lần suy luận/trình duyệt mới. Thời gian cũ không đại diện tốc độ sau thu gọn.

Kho đã đủ số tệp và kích thước 800 × 600. Chưa xác nhận ít nhất 1.000 ảnh đạt đủ góc ngang, đài/cuống và tỉ lệ chủ thể; chưa có tập chấm thị giác độc lập đầy đủ hoặc ca loài vắng kho được xác minh. Nhãn thư mục chưa phải xác nhận tên khoa học.

## Sao lưu và công cụ quản trị

```powershell
.venv/Scripts/python.exe -B -X utf8 mysql_admin.py backup
.venv/Scripts/python.exe -B -X utf8 mysql_admin.py verify-backup --backup backups/TEN_THUC_TE.sql.gz
.venv/Scripts/python.exe -B -X utf8 mysql_admin.py status
.venv/Scripts/python.exe -B -X utf8 mysql_admin.py stop
```

Giữ manifest mã băm đi kèm backup. `verify-backup` phục hồi vào schema tạm do công cụ tạo, kiểm bản ghi/mã băm/khóa ngoại và tìm năm ảnh rồi xóa riêng schema tạm đó. Tác vụ thu gọn này chưa chạy lại phục hồi toàn bộ backup hoặc cài trên máy sạch.

Có thể dùng HeidiSQL kết nối instance 3307 và mở `sql/demo_queries.sql` để xem bốn loại vectơ cùng các thành phần điểm. Lược đồ nền và migration giữ cả dữ liệu lịch sử; không xóa lịch sử để làm số lượng toàn CSDL bằng số lượng phiên hoạt động.
