# U²-Net — mô hình tách tiền cảnh dùng sẵn

- Kiến trúc: U²-Net, mạng U lồng nhau cho phát hiện đối tượng nổi bật theo pixel. Mặc định dùng bản nhỏ **U²-NetP** trên CPU; vẫn hỗ trợ bản đầy đủ U²-Net.
- Bài báo: https://arxiv.org/abs/2005.09007
- Mã kiến trúc tác giả: https://github.com/xuebinqin/U-2-Net/blob/master/model/u2net.py
- Tích hợp: `rembg==2.0.89`, lớp `rembg.sessions.u2netp.U2netpSession` hoặc `rembg.sessions.u2net.U2netSession`.
- Runtime: `onnxruntime==1.32.0`, CPU; đầu vào RGB 320 × 320.
- Nguồn ONNX nhỏ: https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx
- SHA-256 bản nhỏ: `309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8`.
- Nguồn ONNX đầy đủ: https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx
- SHA-256 bản đầy đủ: `8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491`.
- Trọng số local: `models/u2net/u2netp.onnx` hoặc `models/u2net/u2net.onnx`, không đưa tệp lớn vào Git.

Chạy `cli.py setup-background` để tải và kiểm mã băm trong bước thiết lập. Suy luận chỉ đọc tệp local đã kiểm, không tự tải trọng số hoặc gửi ảnh đi.

Để thử bản đầy đủ, chạy `cli.py setup-background --model u2net`, đổi đồng bộ `model`, `model_path`, `source`, `sha256` trong `visual.background_removal` của `config.json`, rồi xây lại các snapshot. Không chỉ đổi tên mô hình mà giữ vectơ kho cũ.

Luồng mã nằm ở `background_removal.py`: xác minh trọng số → session local → rembg chuẩn hóa RGB → suy luận mặt nạ → đổi về kích thước vùng ảnh thật → ghép tiền cảnh lên nền trắng. Mặt nạ alpha mềm được lưu để quan sát; ngưỡng 128 chỉ dùng tính tỉ lệ diện tích và mặt nạ nhị phân kiểm tra. Không cắt sát đối tượng để giữ hình học full/center của hệ cũ.

Khi giải thích cơ chế, theo ba bước trong mã thư viện:

1. `BaseSession.normalize`: đổi RGB về 320 × 320, chuyển thành tensor NCHW và chuẩn hóa từng kênh theo mean/std.
2. `U2netpSession.predict` hoặc `U2netSession.predict`: ONNX Runtime chạy mạng U lồng nhau, lấy bản đồ đầu ra đầu tiên, chuẩn hóa min–max rồi resize mặt nạ về kích thước ảnh. Giá trị sau min–max là độ giữ tiền cảnh tương đối, không phải xác suất đã được hiệu chỉnh.
3. `remove_background` của dự án: với `a = mask / 255`, ghép `I_out = a * I_original + (1-a) * 255`. Các pixel nền được thay trắng cả ở khoảng hở giữa cánh nếu mô hình dự đoán đúng. Đây là bước khác với crop một hộp chữ nhật.

Mã PyTorch định nghĩa các khối RSU và mạng U²-Net nằm ở liên kết mã kiến trúc của tác giả phía trên. Runtime của dự án thực thi đồ thị ONNX đã xuất, không huấn luyện hoặc gọi trực tiếp lớp PyTorch đó.

U²-Net được huấn luyện sẵn cho tiền cảnh nói chung; nhóm không huấn luyện mô hình này và chưa có mặt nạ tham chiếu để công bố IoU/Dice trên hoa. Mô hình có thể giữ cả lá, thân hoặc bỏ sót hoa. Đây là tách nền bằng mặt nạ dự đoán, chưa phải bảo đảm phân đoạn riêng bông hoa.
