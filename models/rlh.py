# -*- coding: utf-8 -*-
"""
[v8] RLH - Reflection Location Head (đầu định vị phản xạ) cho G_R.

Vấn đề đo được (diag_gr):
  - G_R nhận ra phản xạ tổng hợp (tỉ lệ R̂ ~ 1.0) nhưng bỏ sót phản xạ thật (0.33-0.74).
  - Phản xạ thật khu trú (4-35% ảnh), mask SACM ở 1/8 không phân biệt được vùng mạnh / yếu.
  - Trong code gốc, G_R CHỈ có giám sát trên ảnh tổng hợp (R_loss); ảnh thật không dạy G_R gì.

Giải pháp:
  (1) RLH: đầu nhẹ trên decoder G_R (z3 ở 1/4 + z1 ở 1/1) dự đoán bản đồ vị trí M̂ ∈ [0,1].
  (2) Nhãn vị trí kiểu MaxRF (RRW, CVPR 2024): M = clamp((max_c lowpass(R) - lo) / (hi - lo), 0, 1),
      với R = gt_r (ảnh tổng hợp) hoặc R = relu(I - â·T) (ảnh thật, â ước lượng từng ảnh).
      -> lần đầu G_R có giám sát trên ẢNH THẬT (gradient của L_loc chảy vào decoder G_R).
  (3) M̂ (detach) là kênh prior thứ 4 của SACM+ v2 ở cả 4 tầng G_T.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LapBranch(nn.Module):
    """[RLH v2]: đặc trưng Laplacian HỌC ĐƯỢC lấy THẲNG từ ảnh vào I, 3 tỷ lệ (1, 1/2, 1/4).
    Ý tưởng từ LANet (Dong et al., ICCV 2021): kernel khởi tạo = Laplacian, cho phép học -> làm nổi cạnh phản xạ.
    Không đi qua G_R -> RLH có nguồn tín hiệu cấu trúc độc lập với R̂ (vốn yếu trên ảnh thật)."""
    def __init__(self, mid=32, k=8, scales=(1, 2, 4)):
        super(LapBranch, self).__init__()
        self.scales = scales
        self.lap = nn.ModuleList()
        base = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])
        for _ in scales:
            conv = nn.Conv2d(3, k, 3, padding=1, bias=False)
            with torch.no_grad():
                w = torch.randn(k, 3, 3, 3) * 0.05
                for o in range(k):
                    w[o, o % 3] += base          # mỗi kênh ra bắt đầu là Laplacian của 1 kênh màu
                conv.weight.copy_(w)
            self.lap.append(conv)
        self.fuse = nn.Sequential(nn.Conv2d(k * len(scales), mid, 1, bias=False),
                                  nn.GroupNorm(8, mid), nn.ReLU(inplace=True))

    def forward(self, img, size):
        feats = []
        for s, conv in zip(self.scales, self.lap):
            x = img if s == 1 else F.avg_pool2d(img, s, s, ceil_mode=True)
            f = conv(x).abs()                    # độ lớn đáp ứng Laplacian (cạnh / vân)
            feats.append(F.interpolate(f, size=size, mode='bilinear', align_corners=False))
        return self.fuse(torch.cat(feats, dim=1))


class RLH(nn.Module):
    def __init__(self, ch_low=128, ch_high=64, mid=32, init_prob=0.12, lap=False, n_out=1):
        super(RLH, self).__init__()
        self.red_low = nn.Conv2d(ch_low, mid, 1)     # z3 (1/4): ngữ cảnh rộng
        self.red_high = nn.Conv2d(ch_high, mid, 1)   # z1 (1/1): biên chính xác
        self.use_lap = lap                           # [RLH v2]
        if lap:
            self.lap = LapBranch(mid)
        self.body = nn.Sequential(
            nn.Conv2d((3 if lap else 2) * mid, mid, 3, padding=1, bias=False),
            nn.GroupNorm(8, mid), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, mid), nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(mid, n_out, 1)          # [v9gB]: n_out = 2 -> [L̂ cấu trúc, Ŝ độ mạnh]
        nn.init.normal_(self.out.weight, std=1e-3)
        # bias -> xác suất ban đầu ~ tỉ lệ vùng phản xạ trung bình
        nn.init.constant_(self.out.bias, float(torch.logit(torch.tensor(init_prob))))

    def forward(self, z3, z1, img=None):
        a = F.interpolate(self.red_low(z3), size=z1.shape[-2:], mode='bilinear', align_corners=False)
        parts = [a, self.red_high(z1)]
        if self.use_lap:                             # [RLH v2]
            assert img is not None, 'RLH v2 (lap) cần ảnh vào I'
            parts.append(self.lap(img, z1.shape[-2:]))
        h = self.body(torch.cat(parts, dim=1))
        return self.out(h)                          # logit (B,1,H,W)


# ----------------------------------------------------------------------------- nhãn
def _gauss_k(sigma, device, dtype):
    r = max(1, int(3 * sigma + 0.5))
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return g / g.sum(), r


def lowpass(x, sigma=3.0):
    """Gaussian tách được, padding reflect. x: (B,C,H,W)."""
    g, r = _gauss_k(sigma, x.device, x.dtype)
    C = x.shape[1]
    x = F.pad(x, (r, r, r, r), mode='reflect')
    x = F.conv2d(x, g.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    x = F.conv2d(x, g.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)
    return x


@torch.no_grad()
def estimate_a(I, T, sigma=3.0, q=0.05, t_min=0.05, a_lo=0.8, a_hi=1.0, max_px=65536):
    """Độ truyền qua kính â (B,C,1,1): I = a·T + R, R >= 0 => a <= I/T; lấy phân vị q của tỉ số lowpass."""
    Il, Tl = lowpass(I, sigma), lowpass(T, sigma)
    B, C = I.shape[:2]
    a = torch.ones(B, C, 1, 1, device=I.device, dtype=I.dtype)
    for b in range(B):
        for c in range(C):
            t = Tl[b, c].flatten(); i = Il[b, c].flatten()
            m = t > t_min
            if m.sum() < 100:
                continue
            ratio = i[m] / t[m]
            if ratio.numel() > max_px:
                ratio = ratio[torch.randint(0, ratio.numel(), (max_px,), device=ratio.device)]
            a[b, c] = torch.quantile(ratio, q)
    return a.clamp(a_lo, a_hi)


def _gradmag(x):
    """Độ lớn Sobel trên ảnh xám (B,1,H,W), cùng thang với diag_rlh.py (chia 8)."""
    g = x.mean(dim=1, keepdim=True)
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device, dtype=x.dtype) / 8.0
    gx = F.conv2d(F.pad(g, (1, 1, 1, 1), mode='replicate'), kx.view(1, 1, 3, 3))
    gy = F.conv2d(F.pad(g, (1, 1, 1, 1), mode='replicate'), kx.t().contiguous().view(1, 1, 3, 3))
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


@torch.no_grad()
def maxrf_density(I, T, delta=0.02, sigma=3.0):
    """[RLH v2] MaxRF (Zhu et al., CVPR 2024): 1[|∇I| > |∇T| + δ] -> làm mượt Gaussian = mật độ cạnh phản xạ."""
    return lowpass((_gradmag(I) > _gradmag(T) + delta).to(I.dtype), sigma)


def _haar_h(g):
    """Haar 1 mức kiểu trung bình trên ảnh xám (B,1,H,W) -> năng lượng dải H (B,1,H/2,W/2). Giống diag_rlh.py."""
    H2, W2 = (g.shape[-2] // 2) * 2, (g.shape[-1] // 2) * 2
    g = g[..., :H2, :W2]
    a, b, c, d = g[..., 0::2, 0::2], g[..., 0::2, 1::2], g[..., 1::2, 0::2], g[..., 1::2, 1::2]
    lh, hl, hh = (a - b + c - d) / 4, (a + b - c - d) / 4, (a - b - c + d) / 4
    return torch.sqrt(lh * lh + hl * hl + hh * hh + 1e-12)


@torch.no_grad()
def band_maxrf_density(I, T, delta=0.02, sigma=3.0):
    """[v9gB] MaxRF TRÊN DẢI HAAR H: 1[|H(I)| > |H(T)| + δ] (ở 1/2) -> phóng về kích thước ảnh -> làm mượt.
    Chẩn đoán: khớp lỗi T̂ ở dải H1 tốt hơn MaxRF Sobel (AP 0.41 so với 0.28)."""
    gI, gT = I.mean(dim=1, keepdim=True), T.mean(dim=1, keepdim=True)
    m = (_haar_h(gI) > _haar_h(gT) + delta).to(I.dtype)
    m = F.interpolate(m, size=I.shape[-2:], mode='nearest')
    return lowpass(m, sigma)


@torch.no_grad()
def loc_label(I, T, gt_r=None, sigma=3.0, lo=0.02, hi=0.10, mode='cur', norm=0.3, delta=0.02):
    """Nhãn vị trí mềm (B,1,H,W). gt_r != None -> ảnh tổng hợp (R chính xác); None -> ảnh thật.
    mode: 'cur'   = nhãn v8 (bão hòa ở hi = 0.10)
          's03'   = clamp(m / norm)                       (độ mạnh, chọn lọc hơn)
          'maxrf' = clamp(mật độ MaxRF / norm)            (cấu trúc phản xạ)
          'union' = max(s03, maxrf)                       [RLH v2 - mặc định khi bật v2]"""
    if gt_r is not None:
        R = gt_r.clamp(min=0)
    else:
        R = (I - estimate_a(I, T, sigma) * T).clamp(min=0)
    m = lowpass(R, sigma).amax(dim=1, keepdim=True)
    if mode == 'band2':      # [v9gB]: 2 kênh [L* cấu trúc (MaxRF theo dải H), S* độ mạnh (cường độ / norm)]
        L = (band_maxrf_density(I, T, delta, sigma) / norm).clamp(0, 1)
        return torch.cat([L, (m / norm).clamp(0, 1)], dim=1)
    if mode == 'cur':
        return ((m - lo) / (hi - lo)).clamp(0, 1)
    s = (m / norm).clamp(0, 1)
    if mode == 's03':
        return s
    d = (maxrf_density(I, T, delta, sigma) / norm).clamp(0, 1)
    if mode == 'maxrf':
        return d
    return torch.maximum(s, d)


def loc_loss(logit, label, w_dice=0.5):
    """[v9gB]: nhiều kênh -> tính riêng từng kênh rồi lấy trung bình."""
    if logit.shape[1] > 1:
        return sum(_loc_loss1(logit[:, k:k + 1], label[:, k:k + 1], w_dice) for k in range(logit.shape[1])) / logit.shape[1]
    return _loc_loss1(logit, label, w_dice)


def _loc_loss1(logit, label, w_dice=0.5):
    """BCE (nhãn mềm) + soft Dice (chống lệch lớp: vùng phản xạ thật chỉ 4-35% ảnh)."""
    bce = F.binary_cross_entropy_with_logits(logit, label)
    p = torch.sigmoid(logit)
    inter = (p * label).sum(dim=(1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + label.sum(dim=(1, 2, 3)) + 1)
    return bce + w_dice * dice.mean()


@torch.no_grad()
def loc_iou(prob, label, thr=0.5):
    p, l = prob > thr, label > thr
    inter = (p & l).sum().float(); union = (p | l).sum().float()
    return (inter / union).item() if union > 0 else 1.0


def detect_rlh_out(state_R):
    """[v9gB]: số bản đồ RLH xuất ra (1 = M̂; 2 = [L̂, Ŝ])."""
    w = state_R.get('rlh.out.weight') if state_R is not None else None
    return int(w.shape[0]) if w is not None else 1


def detect_rlh_lap(state_R):
    """[RLH v2]: checkpoint có nhánh Laplacian."""
    return state_R is not None and any(k.startswith('rlh.lap.') for k in state_R)


def detect_rlh(state_R):
    return state_R is not None and any(k.startswith('rlh.') for k in state_R)


def detect_loc(state_T):
    """G_T dùng M̂ khi compress của SACM+ v2 tầng cuối có 3*64 + 4 kênh vào."""
    w = state_T.get('upy4.sacm.compress.0.weight') if state_T is not None else None
    # v8: 3*64 + 4 (r(R̂) + M̂) ; v9: + M̂ max -> 3*64*k + 5 ; không M̂: ... + 3   => xét phần dư theo 64
    # [v11]: + S -> ... + 6
    return w is not None and w.shape[1] % 64 in (4, 5, 6)
