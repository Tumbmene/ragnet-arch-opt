# ==============================================================================
# [v10 - RGAIN: HIỆU CHỈNH BIÊN ĐỘ R̂ THEO DẢI TẦN, TRƯỚC KHI VÀO G_T]
# Động lực (đo trên v9, xem diag_strong.py / oracle_band.py):
#   - Phần phản xạ còn sót ở vùng mạnh do R̂ đoán THIẾU (tương quan 0.95); G_T không tự bù (α ≈ 1).
#   - Oracle: R̂ cần nhân ×1.3 (vùng mạnh) / ×2 (vùng đậm) ở dải LL3, ×0.5 ở vùng sạch;
#     H2, H1 gần đúng (≈ 0.95). Nhân đúng hệ số -> +2.07 dB (G_T giữ nguyên), chỉ LL3 đã đủ.
#   - Hệ số HẰNG thì hỏng (−0.57 dB) -> phải học theo vùng.
# Cách làm:
#   R̂ --Haar 3 tầng--> LL3 (1/8) · s_LL | H3 (1/8) · s_H3 | H2 (1/4) · s_H2 | H1 (1/2) · s_H1 --IDWT--> R̂'
#   s_b(x) là bản đồ ở lưới 1/8 (dùng chung 3 kênh màu), phóng bilinear lên kích thước dải.
#   Biên độ bậc thang (mặc định): LL3 [0.25, 4], H3 [0.5, 2.5], H2 [0.7, 1.5], H1 [0.8, 1.25].
#   Head khởi tạo 0 -> s = 1 -> R̂' = R̂ (kể cả đường gradient) -> lúc bắt đầu y hệt v9.
#   Gợi ý (tính từ R̂.detach()): LL3 của I, R̂, I−R̂ | năng lượng cạnh 3 tầng | tương quan còn sót
#   giữa cạnh của I−R̂ và R̂ | M̂ mean/max | z3 của G_R (nén, detach) | thống kê toàn ảnh.
#   Học bằng loss của T (qua G_T) + λ·|log s| (đặt ở solver). G_R chỉ nhận gradient qua phép nhân s·R̂.
# ==============================================================================
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.band_sacm import haar_dwt, haar_idwt

BANDS = ('LL3', 'H3', 'H2', 'H1')
LEVEL = {'LL3': 3, 'H3': 3, 'H2': 2, 'H1': 1}


def _gn(c):
    return nn.GroupNorm(8 if c % 8 == 0 else 1, c)


def _decompose(x):
    l1 = haar_dwt(x); l2 = haar_dwt(l1[0]); l3 = haar_dwt(l2[0])
    return {'LL3': l3[0], 'H3': l3[1:], 'H2': l2[1:], 'H1': l1[1:]}


def _recompose(d):
    return haar_idwt(haar_idwt(haar_idwt(d['LL3'], *d['H3']), *d['H2']), *d['H1'])


class RGain(nn.Module):
    def __init__(self, z_ch=128, width=64, z_mid=16,
                 ll_range=(0.25, 4.0), h3_range=(0.5, 2.5), h2_range=(0.7, 1.5), h1_range=(0.8, 1.25)):
        super(RGain, self).__init__()
        self.z_proj = nn.Sequential(nn.Conv2d(z_ch, z_mid, 1), _gn(z_mid))
        in_ch = 9 + 6 + 2 + 2 + z_mid + 6
        self.stem = nn.Sequential(nn.Conv2d(in_ch, width, 3, padding=1), _gn(width), nn.GELU())
        self.res = nn.ModuleList([nn.Conv2d(width, width, 3, padding=d, dilation=d) for d in (1, 2, 4)])
        self.res_norm = nn.ModuleList([_gn(width) for _ in (1, 2, 4)])
        self.out_norm = _gn(width)
        self.head = nn.Conv2d(width, 4, 1)          # log s cho LL3, H3, H2, H1
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        rng = torch.tensor([ll_range, h3_range, h2_range, h1_range], dtype=torch.float32)
        self.register_buffer('log_lo', -torch.log(rng[:, 0]))   # > 0
        self.register_buffer('log_hi', torch.log(rng[:, 1]))    # > 0
        self.last_logs = None     # (B,4,h,w) log s ở 1/8, giữ gradient cho ràng buộc |log s|
        self.stats = None

    @staticmethod
    def _energy(d, b):
        k = LEVEL[b]
        e = torch.stack([t.abs() for t in d[b]], 0).mean(0).mean(1, keepdim=True) / (2 ** k)
        f = 2 ** (3 - k)
        return F.avg_pool2d(e, f) if f > 1 else e

    @staticmethod
    def _corr(dd, dr, b, eps=1e-6):
        """Tương quan cục bộ (ô 8x8) giữa cạnh của I−R̂ và cạnh của R̂: còn sót hình dạng R̂ -> > 0."""
        f = 2 ** (3 - LEVEL[b])
        num = sum((a * c).sum(1, keepdim=True) for a, c in zip(dd[b], dr[b]))
        na = sum((a * a).sum(1, keepdim=True) for a in dd[b])
        nc = sum((c * c).sum(1, keepdim=True) for c in dr[b])
        pool = (lambda t: F.avg_pool2d(t, f)) if f > 1 else (lambda t: t)
        return pool(num) / torch.sqrt(pool(na) * pool(nc) + eps)

    def forward(self, img, r, loc=None, z3=None):
        H, W = r.shape[-2:]
        ph, pw = (-H) % 8, (-W) % 8
        pad = (lambda t: F.pad(t, (0, pw, 0, ph), mode='replicate')) if (ph or pw) else (lambda t: t)
        rp = pad(r)
        with torch.no_grad():
            ip, rd = pad(img), rp.detach()
            di, dr = _decompose(ip), _decompose(rd)
            dd = _decompose(ip - rd)
            s8 = di['LL3'].shape[-2:]
            ll = torch.cat([di['LL3'], dr['LL3'], dd['LL3']], 1) / 8.0
            en = torch.cat([self._energy(d, b) for d in (di, dr) for b in ('H3', 'H2', 'H1')], 1)
            co = torch.cat([self._corr(dd, dr, b) for b in ('H3', 'H2')], 1)
            if loc is not None:
                lp = pad(loc.detach())
                mm = torch.cat([F.adaptive_avg_pool2d(lp, s8), F.adaptive_max_pool2d(lp, s8)], 1)
            else:
                mm = ll.new_zeros(ll.shape[0], 2, *s8)
            gs = torch.cat([di['LL3'].mean((2, 3), keepdim=True), dr['LL3'].mean((2, 3), keepdim=True)], 1) / 8.0
            gs = gs.expand(-1, -1, *s8)
        if z3 is not None:
            zf = F.interpolate(self.z_proj(z3.detach()), size=s8, mode='bilinear', align_corners=False)
        else:
            zf = ll.new_zeros(ll.shape[0], self.z_proj[0].out_channels, *s8)
        h = self.stem(torch.cat([ll, en, co, mm, zf, gs], 1))
        for conv, nrm in zip(self.res, self.res_norm):
            h = h + conv(F.gelu(nrm(h)))
        z = self.head(self.out_norm(h))
        t = torch.tanh(z)
        hi = self.log_hi.view(1, 4, 1, 1)
        lo = self.log_lo.view(1, 4, 1, 1)
        logs = torch.where(t >= 0, hi * t, lo * t)
        self.last_logs = logs
        s = torch.exp(logs)
        d = _decompose(rp)
        out = {}
        for i, b in enumerate(BANDS):
            si = s[:, i:i + 1]
            if b == 'LL3':
                out[b] = d[b] * si
            else:
                size = d[b][0].shape[-2:]
                su = si if size == s8 else F.interpolate(si, size=size, mode='bilinear', align_corners=False)
                out[b] = tuple(x * su for x in d[b])
        r2 = _recompose(out)[..., :H, :W].clamp(0.0, 1.0)
        if self.training:
            with torch.no_grad():
                inside = mm[:, 1:2] > 0.5 if loc is not None else torch.zeros_like(s[:, :1], dtype=torch.bool)
                st = []
                for i in range(4):
                    si = s[:, i:i + 1]
                    a = si[inside].median().item() if inside.any() else float('nan')
                    o = si[~inside].median().item() if (~inside).any() else float('nan')
                    st.append((a, o, si.min().item(), si.max().item()))
                self.stats = st
        return r2


def rgain_reg(mod):
    """Ràng buộc nhẹ: mean |log s| (giữ s ≈ 1 khi không có lý do chỉnh)."""
    if mod is None or mod.last_logs is None:
        return 0.0
    return mod.last_logs.abs().mean()


def detect_rgain(state_T):
    """[v10]: checkpoint G_T có RGain không."""
    return dict(use_rgain=state_T is not None and any(k.startswith('rgain.') for k in state_T))


# ------------------------------------------------------------------------------
# [v10b]: NHÃN g* (đúng công thức oracle_band.py) để giám sát trực tiếp RGain
# ------------------------------------------------------------------------------
def _amp(d, b):
    k = LEVEL[b]
    a = d[b].clamp(min=0) if b == 'LL3' else torch.stack([t.abs() for t in d[b]], 0).mean(0)
    a = a.mean(1, keepdim=True) / (2 ** k)
    f = 2 ** (3 - k)
    return F.avg_pool2d(a, f) if f > 1 else a


def _smooth(a):
    return F.avg_pool2d(F.pad(a, (1, 1, 1, 1), mode='replicate'), 3, stride=1)


@torch.no_grad()
def oracle_log_gain(img, r, t, mod=None, eps=0.01):
    """log g* (B,4,h,w) ở lưới 1/8 (cùng lưới với RGain.last_logs): g* = |dải của clamp(I-T)| / |dải của R̂|,
    lấy trung bình ô 8x8, làm mượt 3x3, kẹp theo biên độ của RGain (nếu truyền mod)."""
    H, W = r.shape[-2:]
    ph, pw = (-H) % 8, (-W) % 8
    pad = (lambda x: F.pad(x, (0, pw, 0, ph), mode='replicate')) if (ph or pw) else (lambda x: x)
    dr = _decompose(pad(r))
    dt = _decompose(pad((img - t).clamp(0, 1)))
    g = torch.cat([(_smooth(_amp(dt, b)) + eps) / (_smooth(_amp(dr, b)) + eps) for b in BANDS], 1)
    lg = torch.log(g)
    if mod is not None:
        lg = torch.max(torch.min(lg, mod.log_hi.view(1, 4, 1, 1)), -mod.log_lo.view(1, 4, 1, 1))
    return lg
