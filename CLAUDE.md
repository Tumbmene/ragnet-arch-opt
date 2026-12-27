# Project: ragnet-opt

## Mục tiêu & Kiến trúc
- Tối ưu hóa kiến trúc mạng khử phản xạ ảnh hai giai đoạn **RAGNet** (Two-Stage Image Reflection Removal) trên PyTorch.
- Trọng tâm cải tiến: Thiết kế và tinh chỉnh các module attention/confidence (gating), cơ chế feature subtraction giữa nhánh Observation & Reflection, và tích hợp khối Transformer/convolutional phục vụ huấn luyện trên Kaggle (Mixed Precision / AMP).

## Quy tắc làm việc & Bảo vệ tài nguyên
- **Khóa phạm vi:** Chỉ thao tác trên mã nguồn kiến trúc, loss và script train/eval; tuyệt đối không quét tự động các thư mục dataset ảnh, `checkpoints/`, `outputs/` hay file trọng số `.pth`.
- **An toàn huấn luyện (Kaggle/GPU):** Luôn đảm bảo đồng nhất `device` (CPU/CUDA), tương thích `torch.cuda.amp` (tránh lỗi tràn số `fp16` ở các phép chia/softmax/masking), và tạo thư mục lưu `.pth` bằng `os.makedirs(..., exist_ok=True)`.
- **Local Skills:** Luôn kiểm tra và ưu tiên kích hoạt các skill cục bộ tại `.agents/skills/` khi chỉnh sửa kiến trúc mạng trong dự án này.
