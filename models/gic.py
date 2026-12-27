# ==============================================================================
# [CẢI TIẾN v5 - GIC: GLOBAL INTENSITY CALIBRATION]
# Động lực (đo bằng diag_decoder.py): T̂ của RAGNet đúng cấu trúc nhưng lệch độ sáng /
# độ tương phản toàn ảnh -> mất ~2 dB PSNR (cả pretrain lẫn v2). Trên Solid, toàn bộ
# phần giảm PSNR của v2 biến mất sau khi hiệu chỉnh affine.
#
# GIC học hiệu chỉnh theo từng ảnh, từng kênh:   T̂' = clamp(a · T̂ + b, 0, 1)
#   - Đầu vào: thống kê (mean, std) theo kênh của I, R̂, T̂  +  hiệu kỳ vọng
#              d = μ_I − μ_R̂ − μ_T̂  (vì I ≈ T + R  =>  μ_T ≈ μ_I − μ_R)
#   - MLP nhỏ: in_dim -> 32 -> 6, lớp cuối KHỞI TẠO 0 -> a = 1, b = 0 -> T̂' = T̂ (khớp v2 ở bước 0)
#   - a = 1 + a_range·tanh(o[:3]),  b = b_range·tanh(o[3:])  (giới hạn biên độ, train ổn định)
#   - Thống kê được NGẮT GRADIENT: GIC chỉ "quan sát"; decoder vẫn học qua đường a·T̂ + b.
#
# Ghi chú thiết kế: KHÔNG dùng LayerNorm trên vector thống kê, vì LayerNorm theo mẫu sẽ trừ
# đi mức trung bình của chính vector -> xoá mất thông tin độ sáng tuyệt đối (đúng thứ cần đo).
# Thay bằng chuẩn hoá cố định: mean -> (m - 0.5)·2, std -> s·4, d -> d·10.
# ==============================================================================
import torch
import torch.nn as nn


class GIC(nn.Module):
    def __init__(self, use_r=True, hidden=32, a_range=0.2, b_range=0.1):
        super(GIC, self).__init__()
        self.use_r = use_r
        in_dim = 21 if use_r else 15          # (I, R̂, T̂: 3 x 6) + d(3)   |   (I, T̂: 2 x 6) + d(3)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, 6)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        # lưu cấu hình trong checkpoint (test/eval tự dựng lại đúng)
        self.register_buffer('a_range', torch.tensor(float(a_range)))
        self.register_buffer('b_range', torch.tensor(float(b_range)))
        self.last = None

    @staticmethod
    def _ms(x):
        return x.mean(dim=(2, 3)), x.std(dim=(2, 3), unbiased=False)

    def features(self, img_i, img_r, t_hat):
        with torch.no_grad():
            m_i, s_i = self._ms(img_i)
            m_t, s_t = self._ms(t_hat)
            if self.use_r:
                m_r, s_r = self._ms(img_r)
                d = m_i - m_r - m_t
                v = torch.cat([(m_i - 0.5) * 2, s_i * 4, (m_r - 0.5) * 2, s_r * 4,
                               (m_t - 0.5) * 2, s_t * 4, d * 10], dim=1)
            else:
                d = m_i - m_t
                v = torch.cat([(m_i - 0.5) * 2, s_i * 4, (m_t - 0.5) * 2, s_t * 4, d * 10], dim=1)
        return v

    def forward(self, img_i, img_r, t_hat):
        v = self.features(img_i, img_r, t_hat)
        o = self.fc2(self.act(self.fc1(v)))
        a = 1.0 + self.a_range * torch.tanh(o[:, :3])
        b = self.b_range * torch.tanh(o[:, 3:])
        out = torch.clamp(a[:, :, None, None] * t_hat + b[:, :, None, None], 0.0, 1.0)
        self.last = (a.detach(), b.detach())
        return out


def detect_gic(state_T):
    """Nhận cấu hình GIC từ checkpoint: (use_gic, use_r)."""
    w = state_T.get('gic.fc1.weight')
    if w is None:
        return False, True
    return True, w.shape[1] == 21
