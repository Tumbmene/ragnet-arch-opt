# ==============================================================================
# [CẢI TIẾN v6 - RRM-G: REFLECTION REFINEMENT MODULE (hệ số theo vùng)]
# Động lực (đo bằng diag_edges.py và oracle_r.py):
#   - R̂ của G_R đúng hình dạng nhưng SAI BIÊN ĐỘ: trong vùng phản xạ mạnh chỉ ~1/4 - 1/2
#     phản xạ thật, ở vùng xa lại dư; tỉ lệ R̂/phản xạ thật tương quan ρ = 0.52-0.79 với PSNR vùng mạnh.
#   - Oracle: nhân R̂ với bản đồ hệ số MƯỢT (gain16) -> G_T giữ nguyên tăng +1.57 dB trên SIR²;
#     nhân đều cả ảnh thì giảm. => cần hệ số THAY ĐỔI THEO VỊ TRÍ.
#
# RRM học bản đồ hệ số đó từ [I, R̂, I - R̂] + đặc trưng VGG của G_R (detach):
#   tầng 1 (1/4): concat VGG relu3 (nén 16 kênh) -> 2 x conv3x3 (32)
#   tầng 2 (1/8): conv stride 2 (64) -> concat VGG relu4 (nén 16) -> conv1x1 -> 3 khối dư conv giãn d=1,2,4
#   head g: log g = g_range·tanh(z1)  (g ∈ [0.25, 4] với g_range = ln 4)
#   head b: b = b_range·tanh(z2)      (b ∈ [-0.05, 0.05])
#   R̂' = clamp(up8(g)·R̂ + up8(b), 0, 1)     (upsample bilinear -> bản đồ tự mượt)
# Hai head KHỞI TẠO 0 -> g = 1, b = 0 -> R̂' = R̂: lúc bắt đầu khớp tuyệt đối mô hình nền (v2 λ0.5).
# ==============================================================================
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RRM(nn.Module):
    def __init__(self, c1=32, c2=64, vgg_ch=16, g_range=math.log(4.0), b_range=0.05):
        super(RRM, self).__init__()
        # [v6.1 - CHUẨN HOÁ]: đặc trưng VGG của G_R có biên độ rất lớn (hàng chục - hàng trăm) ->
        # không chuẩn hoá thì head (dù trọng số ~1e-5) vẫn bão hoà tanh ngay -> g dính biên (đo được ở lần train đầu).
        # GroupNorm sau mỗi khối giữ đặc trưng ở thang O(1) (an toàn với batch_size = 1).
        gn = lambda c: nn.GroupNorm(8 if c % 8 == 0 else 1, c)
        self.vgg3 = nn.Sequential(nn.Conv2d(256, vgg_ch, kernel_size=1), gn(vgg_ch))   # VGG relu3_4 (1/4)
        self.vgg4 = nn.Sequential(nn.Conv2d(512, vgg_ch, kernel_size=1), gn(vgg_ch))   # VGG relu4_4 (1/8)
        self.level1 = nn.Sequential(
            nn.Conv2d(9 + vgg_ch, c1, 3, padding=1), gn(c1), nn.GELU(),
            nn.Conv2d(c1, c1, 3, padding=1), gn(c1), nn.GELU())
        self.down = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1), gn(c2), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv2d(c2 + vgg_ch, c2, kernel_size=1), gn(c2))
        self.res = nn.ModuleList([nn.Conv2d(c2, c2, 3, padding=d, dilation=d) for d in (1, 2, 4)])
        self.res_norm = nn.ModuleList([gn(c2) for _ in (1, 2, 4)])
        self.out_norm = gn(c2)
        self.head_g = nn.Conv2d(c2, 3, 3, padding=1)
        self.head_b = nn.Conv2d(c2, 3, 3, padding=1)
        for m in (self.head_g, self.head_b):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        # lưu cấu hình trong checkpoint
        self.register_buffer('g_range', torch.tensor(float(g_range)))
        self.register_buffer('b_range', torch.tensor(float(b_range)))
        # chế độ chạy (chỉ dùng khi đánh giá ablation): 'normal' | 'off' (g=1,b=0) | 'mean' (g, b hằng theo ảnh)
        self.mode = 'normal'
        self.last_logg = None      # log g ở 1/8 (giữ gradient, dùng cho L_g)
        self.last_raw = None       # R̂ trước khi tinh chỉnh
        self.stats = None
        self.h_abs = 0.0
        self.z_abs = 0.0

    def forward(self, img, r, f3, f4):
        self.last_raw = r
        if self.mode == 'off':
            self.last_logg = None
            return r
        H, W = r.shape[-2:]
        s4 = (math.ceil(H / 4), math.ceil(W / 4))
        x = F.adaptive_avg_pool2d(torch.cat([img, r, img - r], dim=1), s4)
        v3 = F.interpolate(self.vgg3(f3.detach()), size=s4, mode='bilinear', align_corners=False)
        h = self.level1(torch.cat([x, v3], dim=1))
        h = self.down(h)
        v4 = F.interpolate(self.vgg4(f4.detach()), size=h.shape[-2:], mode='bilinear', align_corners=False)
        h = self.fuse(torch.cat([h, v4], dim=1))
        for conv, nrm in zip(self.res, self.res_norm):
            h = h + conv(F.gelu(nrm(h)))           # khối dư pre-norm
        h = self.out_norm(h)
        self.h_abs = h.detach().abs().mean().item()
        logg = self.g_range * torch.tanh(self.head_g(h))
        b = self.b_range * torch.tanh(self.head_b(h))
        if self.mode == 'mean':
            logg = logg.mean(dim=(2, 3), keepdim=True).expand_as(logg)
            b = b.mean(dim=(2, 3), keepdim=True).expand_as(b)
        self.last_logg = logg
        g_up = F.interpolate(torch.exp(logg), size=(H, W), mode='bilinear', align_corners=False)
        b_up = F.interpolate(b, size=(H, W), mode='bilinear', align_corners=False)
        out = torch.clamp(g_up * r + b_up, 0.0, 1.0)
        with torch.no_grad():
            g = torch.exp(logg)
            self.stats = (g.mean().item(), g.min().item(), g.max().item(), b.mean().item())
            self.z_abs = self.head_g(h).detach().abs().max().item()
        return out


def detect_rrm(state_R):
    """Checkpoint G_R có RRM không (dùng ở test / eval)."""
    return state_R is not None and any(k.startswith('rrm.') for k in state_R)


def rrm_losses(rrm, img, gt_t, r_refined, eps=0.02):
    """
    L_g : w·|log g − log g*| ở lưới 1/8, g* = pool(I − T) / pool(R̂)  (đúng bản đồ hệ số của oracle)
    L_R : L1(pool(R̂'), pool(I − T))
    w   : ưu tiên ô có phản xạ mạnh, vùng không phản xạ vẫn giữ 0.1 để g không trôi.
    """
    rt = torch.clamp(img - gt_t, 0.0, 1.0)
    logg = rrm.last_logg
    if logg is None:
        z = r_refined.sum() * 0.0
        return z, z
    size = logg.shape[-2:]
    p_rt = F.adaptive_avg_pool2d(rt, size)
    p_raw = F.adaptive_avg_pool2d(rrm.last_raw.detach(), size)
    with torch.no_grad():
        lim = float(rrm.g_range)
        logg_t = torch.log((p_rt + eps) / (p_raw + eps)).clamp(-lim, lim)
        w = p_rt.mean(1, keepdim=True)
        w = w / (w.mean() + 1e-6) + 0.1
    l_g = (w * (logg - logg_t).abs()).sum() / (w.sum() * logg.shape[1] + 1e-12)
    l_r = (F.adaptive_avg_pool2d(r_refined, size) - p_rt).abs().mean()
    return l_g, l_r
