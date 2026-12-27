# ==============================================================================
# [CẢI TIẾN v4 - TIÊN NGHIỆM NGỮ NGHĨA TỪ BACKBONE PRETRAIN IMAGENET]
# - Backbone lai CNN + Transformer đã pretrain (mặc định MaxViT-T, timm), ĐÓNG BĂNG hoàn toàn
#   (không gradient, luôn eval -> BatchNorm trong MBConv không bị cập nhật).
# - Lấy đặc trưng ở độ phân giải 1/8 và 1/16 (MaxViT-T: 128 và 256 kênh).
# - Adapter (phần DUY NHẤT được học): LN -> conv1x1 -> GELU -> conv1x1 (KHỞI TẠO 0)
#   -> lúc bắt đầu cộng thêm 0, mô hình khớp tuyệt đối với v2 (giữ pretrain RAGNet).
# ==============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONES = {
    'maxvit': 'maxvit_tiny_tf_384.in1k',     # lai: MBConv + block attention + grid attention
    'convnext': 'convnext_tiny.fb_in1k',     # dự phòng: CNN hiện đại
}
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


def detect_backbone(state_keys):
    """Nhận loại backbone từ tên khoá trong checkpoint (dùng ở test/eval)."""
    keys = [k for k in state_keys if '.prior.backbone.' in k or k.startswith('prior.backbone.')]
    if not keys:
        return None
    return 'maxvit' if any('attn_grid' in k for k in keys) else 'convnext'


class LayerNorm2d(nn.Module):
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


class Adapter(nn.Module):
    """Chiếu đặc trưng backbone về số kênh của RAGNet; lớp cuối khởi tạo 0."""
    def __init__(self, in_ch, out_ch):
        super(Adapter, self).__init__()
        self.norm = LayerNorm2d(in_ch)
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.act = nn.GELU()
        self.out = nn.Conv2d(out_ch, out_ch, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feat, size):
        feat = F.interpolate(feat, size=size, mode='bilinear', align_corners=False)
        y = self.out(self.act(self.proj(self.norm(feat))))
        if self.training:
            with torch.no_grad():
                self.stats = y.abs().mean().item()
        return y


class SemanticPrior(nn.Module):
    """
    Backbone pretrain (đóng băng) + 2 adapter.
      feats = prior.extract(img)                     # dict {8: f8, 16: f16}, chạy 1 lần / ảnh
      add8  = prior.adapt(feats, 8,  size=(H8, W8))  # cộng vào đặc trưng 1/8 của RAGNet
      add16 = prior.adapt(feats, 16, size=(H16, W16))
    """
    def __init__(self, backbone='maxvit', out_ch8=512, out_ch16=512, img_size=384,
                 pretrained=True, weights=''):
        super(SemanticPrior, self).__init__()
        import timm
        name = BACKBONES[backbone]
        probe = timm.create_model(name, pretrained=False, features_only=True)
        idx = [i for i, r in enumerate(probe.feature_info.reduction()) if r in (8, 16)]
        chs = [probe.feature_info.channels()[i] for i in idx]
        del probe
        kw = dict(features_only=True, out_indices=idx)
        if pretrained and weights:          # Kaggle không có Internet: trỏ tới file trọng số đã tải sẵn
            kw['pretrained_cfg_overlay'] = dict(file=weights)
        self.backbone = timm.create_model(name, pretrained=pretrained, **kw)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()
        self.backbone_name = backbone
        self.img_size = img_size
        self.adapt8 = Adapter(chs[0], out_ch8)
        self.adapt16 = Adapter(chs[1], out_ch16)
        self.register_buffer('mean', torch.tensor(IMNET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(IMNET_STD).view(1, 3, 1, 1), persistent=False)

    def train(self, mode=True):
        super(SemanticPrior, self).train(mode)
        self.backbone.eval()                # backbone LUÔN ở eval (BN, dropout cố định)
        return self

    @torch.no_grad()
    def extract(self, img_bgr):
        x = img_bgr[:, [2, 1, 0]]           # ảnh đọc bằng cv2 là BGR -> RGB như ImageNet
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        x = (x - self.mean) / self.std
        f8, f16 = self.backbone(x)
        return {8: f8, 16: f16}

    def adapt(self, feats, scale, size):
        return (self.adapt8 if scale == 8 else self.adapt16)(feats[scale], size)
