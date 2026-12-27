# -*- coding: utf-8 -*-
"""
[v9gT] Transmission-rate-aware prompt (ý tưởng TAPG của RDNet, CVPR 2025) cho decoder G_T.

- Bộ ước lượng (est): từ ảnh I (thu về 128x128) dự đoán 6 tham số (a_c, b_c), c ∈ {R,G,B},
  sao cho I ≈ a_c·T + b_c (tỉ lệ truyền qua kính + phần sáng cộng thêm). Chỉ học bằng nhãn tr_label (L1),
  KHÔNG nhận gradient từ loss của T (tách gradient trước khi vào prompt), giống RDNet (bộ ước lượng đóng băng).
- Prompt: MLP(6 -> 64) rồi mỗi khối decoder một head tuyến tính -> (γ, β) theo kênh:
      y_k <- y_k · (1 + γ_k) + β_k
  head khởi tạo 0 -> lúc đầu trùng mô hình không có prompt (v9gD), vẫn khởi đầu được từ pretrain.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

A_RANGE = 0.5      # a = 1 + 0.5·tanh(.)  ∈ (0.5, 1.5)
B_RANGE = 0.5      # b = 0.5·tanh(.)      ∈ (-0.5, 0.5)


def tr_label(I, T, size=64):
    """Nhãn (a_c, b_c): khớp bình phương nhỏ nhất I ≈ a·T + b từng kênh trên ảnh đã thu nhỏ (lọc thấp). (B, 6)"""
    with torch.no_grad():
        i = F.adaptive_avg_pool2d(I, size).flatten(2)          # (B, 3, N)
        t = F.adaptive_avg_pool2d(T, size).flatten(2)
        mi, mt = i.mean(-1), t.mean(-1)
        cov = ((i - mi[..., None]) * (t - mt[..., None])).mean(-1)
        var = ((t - mt[..., None]) ** 2).mean(-1).clamp_min(1e-4)
        a = (cov / var).clamp(1 - A_RANGE + 1e-3, 1 + A_RANGE - 1e-3)
        b = (mi - a * mt).clamp(-B_RANGE + 1e-3, B_RANGE - 1e-3)
        return torch.cat([a, b], dim=1)


class TRate(nn.Module):
    def __init__(self, out_chs=(256, 128, 64, 64), hid=64):
        super(TRate, self).__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.est = nn.Sequential(blk(3, 16), blk(16, 32), blk(32, 64), blk(64, 64), nn.AdaptiveAvgPool2d(1),
                                 nn.Flatten(), nn.Linear(64, 64), nn.ReLU(inplace=True), nn.Linear(64, 6))
        self.mlp = nn.Sequential(nn.Linear(6, hid), nn.ReLU(inplace=True), nn.Linear(hid, hid), nn.ReLU(inplace=True))
        self.heads = nn.ModuleList([nn.Linear(hid, 2 * c) for c in out_chs])
        for h in self.heads:
            nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
        self.last_params = None      # (B, 6) dự đoán (có gradient) -> loss nhãn
        self.stats = None            # (|γ| tb, |β| tb) để log

    def estimate(self, I):
        x = F.interpolate(I, size=(128, 128), mode='bilinear', align_corners=False)
        raw = self.est(x)
        a = 1 + A_RANGE * torch.tanh(raw[:, :3])
        b = B_RANGE * torch.tanh(raw[:, 3:])
        return torch.cat([a, b], dim=1)

    def prompts(self, I):
        """Trả về danh sách (γ, β) cho từng khối decoder (theo thứ tự upy1..upy4)."""
        p = self.estimate(I)
        self.last_params = p
        q = torch.cat([p[:, :3] - 1.0, p[:, 3:]], dim=1).detach()   # tách gradient: est chỉ học từ nhãn
        h = self.mlp(q)
        out, gs, bs = [], [], []
        for head in self.heads:
            gb = head(h)
            g, b = gb.chunk(2, dim=1)
            out.append((g[..., None, None], b[..., None, None]))
            gs.append(g.abs().mean().item()); bs.append(b.abs().mean().item())
        self.stats = (sum(gs) / len(gs), sum(bs) / len(bs))
        return out

    @staticmethod
    def apply(y, gb):
        g, b = gb
        return y * (1 + g) + b


def tr_loss(pred, label):
    return F.l1_loss(pred, label)


def detect_trate(state_T):
    return dict(use_trate=any(k.startswith('trate.') for k in state_T))
