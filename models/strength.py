# -*- coding: utf-8 -*-
"""
[v11] Bản đồ ĐỘ ĐẬM phản xạ S dùng chung cho 2 stage.

Chẩn đoán dẫn tới thiết kế (v9 / v8.4):
  - R̂ của G_R bị NÉN dải động: thiếu ở vùng mạnh (R̂/(I−T) 0.70, vùng đậm 0.46), thừa ở vùng sạch.
  - M̂ (RLH) chỉ trả lời "CÓ phản xạ không" (nhãn kẹp ở 0.10) -> không phân biệt 0.15 với 0.4.
  - G_T chỉ có một "núm vặn" chung: α vùng mạnh ≈ α vùng yếu; mở mask nhiều hơn <-> vùng mạnh kém hơn (ρ = 0.67).
  - G_R chỉ được dạy BIÊN ĐỘ trên ảnh tổng hợp (R_loss chỉ áp cho syn).

Thành phần:
  StrengthHead : z4 (1/8, 256 kênh) -> h_S (64 kênh) -> S = sigmoid(·) ∈ [0, 1] ở 1/8.
                 Nhãn S* = trung bình kênh của lowpass_σ(R) (syn: gt_r; real: relu(I − â·T)), pool về 1/8.
                 L_S = L1(S, S*) trên CẢ syn lẫn real -> lần đầu G_R được dạy biên độ trên ảnh thật.
  FiLM         : z' = z · (1 + γ) + β, (γ, β) = Conv3×3(up(concat(S.detach(), h_S))), KHỞI TẠO 0 -> z' = z.
                 Áp ở z3 (1/4, 128 kênh) và z2 (1/2, 64 kênh) của decoder G_R.
  Trong G_T    : S (detach) thành kênh prior thứ 5 (+ M̂ max = 6 kênh ở mỗi khối) và thêm số hạng
                 S̃·A_S vào logit α, g, dlogit của BandSACM (head_S khởi tạo 0) — xem band_sacm.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rlh import lowpass, estimate_a


class StrengthHead(nn.Module):
    def __init__(self, in_ch=256, mid=64, init_s=0.05):
        super(StrengthHead, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
            nn.GroupNorm(8, mid), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, mid), nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(mid, 1, 1)
        nn.init.normal_(self.out.weight, std=1e-3)
        nn.init.constant_(self.out.bias, float(torch.logit(torch.tensor(init_s))))

    def forward(self, z4):
        h = self.body(z4)
        return torch.sigmoid(self.out(h)), h            # S (B,1,h8,w8), h_S (B,mid,h8,w8)


class FiLM(nn.Module):
    """z' = z·(1+γ) + β; γ, β sinh từ điều kiện c (phóng bilinear về kích thước z). Khởi tạo 0 -> đồng nhất."""
    def __init__(self, cond_ch, feat_ch):
        super(FiLM, self).__init__()
        self.gen = nn.Conv2d(cond_ch, 2 * feat_ch, 3, padding=1)
        nn.init.zeros_(self.gen.weight)
        nn.init.zeros_(self.gen.bias)
        self.stats = None

    def forward(self, z, c):
        c = F.interpolate(c, size=z.shape[-2:], mode='bilinear', align_corners=False)
        gamma, beta = torch.chunk(self.gen(c), 2, dim=1)
        if self.training:
            with torch.no_grad():
                self.stats = (gamma.abs().mean().item(), beta.abs().mean().item())
        return z * (1.0 + gamma) + beta


@torch.no_grad()
def strength_label(I, T, gt_r=None, size=None, sigma=3.0):
    """S* (B,1,h,w): độ đậm phản xạ làm mượt, trung bình kênh. gt_r != None -> ảnh tổng hợp."""
    R = gt_r.clamp(min=0) if gt_r is not None else (I - estimate_a(I, T, sigma) * T).clamp(min=0)
    s = lowpass(R, sigma).mean(dim=1, keepdim=True).clamp(0, 1)
    return F.adaptive_avg_pool2d(s, size) if size is not None else s


def strength_loss(S, label, mode='l1', tau=0.05):
    """mode='l1'      : mean|S − S*| (v11).
    mode='balanced': [v11b] ½·(L1 trên vùng S* >= tau + L1 trên vùng S* < tau) -> vùng có phản xạ (ít pixel)
                     chiếm 50% loss -> chống nén dải động (S thiếu ở vùng đậm, thừa ở vùng yếu).
                     Ảnh không có pixel nào ở một vùng -> chỉ dùng vùng còn lại."""
    err = (S - label).abs()
    if mode != 'balanced':
        return err.mean()
    pos = (label >= tau).float()
    neg = 1.0 - pos
    B = err.shape[0]
    e, p_, n_ = err.reshape(B, -1), pos.reshape(B, -1), neg.reshape(B, -1)
    lp = (e * p_).sum(1) / p_.sum(1).clamp(min=1.0)
    ln = (e * n_).sum(1) / n_.sum(1).clamp(min=1.0)
    hp, hn = (p_.sum(1) > 0).float(), (n_.sum(1) > 0).float()
    return ((lp * hp + ln * hn) / (hp + hn).clamp(min=1.0)).mean()


def detect_strength_norm(state_T):
    """[v11b] Thang chuẩn hoá S̃ = S / s_norm lưu trong checkpoint (v11 cũ không có -> 0.3)."""
    v = state_T.get('s_norm') if state_T is not None else None
    return float(v) if v is not None else 0.3


def detect_strength(state_R=None, state_T=None):
    """Checkpoint có nhánh S không (G_R: khoá 'sh.'; G_T: khoá '.head_S')."""
    r = state_R is not None and any(k.startswith('sh.') for k in state_R)
    t = state_T is not None and any('.head_S' in k for k in state_T)
    return r, t
