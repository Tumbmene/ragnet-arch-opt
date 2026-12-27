# ==============================================================================
# [CẢI TIẾN STAGE 1 - G_R LAI CNN + TRANSFORMER]
# Khối Transformer kiểu Restormer (Zamir et al., CVPR 2022), dùng cho tầng sâu của G_R.
#   - MDTA : attention theo KÊNH (C x C) thay vì theo pixel (HW x HW)
#            -> chi phí tuyến tính theo kích thước ảnh, vừa GPU 12-16 GB.
#            Q, K, V được lấy qua DWConv 3x3 -> có cả ngữ cảnh cục bộ.
#   - GDFN : feed-forward có cổng, dùng DWConv 3x3.
#   - GlobalContextBlock: x = x + gamma * TB(x), gamma (theo kênh) khởi tạo = 0
#            -> lúc bắt đầu, G_R khớp tuyệt đối với bản gốc (giữ pretrain).
# ==============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """LayerNorm theo kênh cho tensor (B, C, H, W)."""
    def __init__(self, ch, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.weight = nn.Parameter(torch.ones(ch))
        self.bias = nn.Parameter(torch.zeros(ch))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


class MDTA(nn.Module):
    """Multi-Dconv head Transposed Attention: attention giữa các kênh."""
    def __init__(self, ch, num_heads=4, bias=False):
        super(MDTA, self).__init__()
        assert ch % num_heads == 0, 'số kênh phải chia hết cho num_heads'
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(ch, ch * 3, kernel_size=1, bias=bias)
        self.qkv_dw = nn.Conv2d(ch * 3, ch * 3, kernel_size=3, padding=1, groups=ch * 3, bias=bias)
        self.proj = nn.Conv2d(ch, ch, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dw(self.qkv(x)).chunk(3, dim=1)
        q = q.reshape(b, self.num_heads, c // self.num_heads, h * w)
        k = k.reshape(b, self.num_heads, c // self.num_heads, h * w)
        v = v.reshape(b, self.num_heads, c // self.num_heads, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature      # (b, heads, c/h, c/h)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.proj(out)


class GDFN(nn.Module):
    """Gated-Dconv Feed-forward Network."""
    def __init__(self, ch, expansion=2.0, bias=False):
        super(GDFN, self).__init__()
        hid = int(ch * expansion)
        self.proj_in = nn.Conv2d(ch, hid * 2, kernel_size=1, bias=bias)
        self.dw = nn.Conv2d(hid * 2, hid * 2, kernel_size=3, padding=1, groups=hid * 2, bias=bias)
        self.proj_out = nn.Conv2d(hid, ch, kernel_size=1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dw(self.proj_in(x)).chunk(2, dim=1)
        return self.proj_out(F.gelu(x1) * x2)


class TransformerBlock(nn.Module):
    """Một khối Restormer: x + MDTA(LN(x)), rồi x + GDFN(LN(x))."""
    def __init__(self, ch, num_heads=4, expansion=2.0):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm2d(ch)
        self.attn = MDTA(ch, num_heads)
        self.norm2 = LayerNorm2d(ch)
        self.ffn = GDFN(ch, expansion)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class GlobalContextBlock(nn.Module):
    """
    Cắm vào đặc trưng của G_R:  y = x + gamma * (TB^n(x) - x)
    gamma theo kênh, khởi tạo = 0 -> y = x lúc đầu (khớp G_R gốc, giữ pretrain).
    """
    def __init__(self, ch, num_blocks=1, num_heads=4, expansion=2.0):
        super(GlobalContextBlock, self).__init__()
        self.blocks = nn.Sequential(*[TransformerBlock(ch, num_heads, expansion) for _ in range(num_blocks)])
        self.gamma = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def forward(self, x):
        out = x + self.gamma * (self.blocks(x) - x)
        if self.training:
            with torch.no_grad():
                self.stats = (self.gamma.abs().mean().item(), self.gamma.abs().max().item())
        return out
