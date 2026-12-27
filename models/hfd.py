"""[HF] Nhanh chi tiet tan so cao cho G_R.

Do duoc: R_hat cua G_R thieu dai giua (H3 0.31x, H2 0.67x so voi du lieu syn) va oracle cau truc
tan so cao cua R_hat dang gia +0.342 dB PSNR, +0.0209 SSIM. G_R hien chi du doan mot vet mo.

Nhanh nay du doan RIENG phan cao tan d cua phan xa o do phan giai day du, roi R_hat = clamp(R_base + d).
  - Dau vao: z1 (dac trung decoder G_R, 1/1), x1 (dac trung VGG conv1, 1/1), hp(I) (phan cao tan cua anh vao).
  - d bi ep la thuan cao tan: d = d_raw - Gauss(d_raw, sigma) -> nhanh khong the chinh do sang / phan mo,
    viec do van cua G_R goc. Nho vay dong gop cua nhanh tach biet voi nhanh goc.
  - Lop cuoi khoi tao 0 -> buoc 0 G_R y het ban cu.
  - Khong BatchNorm (tranh phu thuoc thong ke lo, xem phep thu do sang).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def gauss_kernel(sigma):
    k = int(2 * round(3 * sigma) + 1)
    t = torch.arange(k, dtype=torch.float32) - k // 2
    w = torch.exp(-t ** 2 / (2 * sigma ** 2))
    return w / w.sum()


class GaussBlur(nn.Module):
    """Lam mo Gauss tach chieu, theo tung kenh, pad phan xa. Khong co tham so hoc."""
    def __init__(self, sigma=2.0):
        super().__init__()
        self.register_buffer('w', gauss_kernel(sigma), persistent=False)

    def forward(self, x):
        c, k = x.shape[1], self.w.numel()
        p = k // 2
        wx = self.w.view(1, 1, 1, k).expand(c, 1, 1, k).to(x.dtype)
        wy = self.w.view(1, 1, k, 1).expand(c, 1, k, 1).to(x.dtype)
        x = F.conv2d(F.pad(x, (p, p, 0, 0), mode='reflect'), wx, groups=c)
        return F.conv2d(F.pad(x, (0, 0, p, p), mode='reflect'), wy, groups=c)


def high_pass(x, blur):
    return x - blur(x)


class HFDetail(nn.Module):
    def __init__(self, ch_dec=64, ch_enc=64, mid=48, sigma=2.0):
        super().__init__()
        self.blur = GaussBlur(sigma)
        self.body = nn.Sequential(
            nn.Conv2d(ch_dec + ch_enc + 3, mid, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(mid, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z1, x1, inp):
        h = torch.cat([z1, x1, high_pass(inp, self.blur)], dim=1)
        d = self.out(self.body(h))
        return high_pass(d, self.blur)
