---
name: ragnet-arch-guard
description: Kiểm tra tính toàn vẹn kiến trúc RAGNet hai giai đoạn (kích thước tensor Stage 1 sang Stage 2, mask gating, feature subtraction và độ ổn định số học dưới Mixed Precision fp16). Tự động kích hoạt khi chỉnh sửa file định nghĩa model, block/module mới hoặc forward pass trong dự án này.
---

# Quy trình rà soát kiến trúc RAGNet

Khi user thêm hoặc sửa module trong kiến trúc RAGNet, kiểm tra lần lượt 3 điểm sau trước khi chạy train:

1. **Khớp nối kích thước Tensor (Shape & Channel Alignment):**
   - Đối chiếu chiều không gian `(H, W)` và số kênh `C` tại điểm chuyển tiếp giữa Stage 1 và Stage 2, cũng như tại các nhánh skip-connection / feature subtraction.
   - Đảm bảo các phép nhân/trừ đặc trưng với bản đồ confidence/mask (`[0, 1]`) có cùng shape hoặc broadcast hợp lệ.

2. **Ổn định số học dưới Mixed Precision (`torch.cuda.amp`):**
   - Kiểm tra các phép chia, căn bậc hai, `log`, hoặc chuẩn hóa tự viết có cộng `eps` (ví dụ `1e-6`) để tránh `NaN` khi chạy `fp16` trên GPU Kaggle.

3. **Kiểm tra Forward Pass giả lập (Dry-run):**
   - Khởi tạo tensor đầu vào giả (ví dụ `(2, 3, 256, 256)`), chạy thử `forward` và `loss.backward()` để xác nhận gradient truyền thông suốt qua mọi nhánh mới thêm.
