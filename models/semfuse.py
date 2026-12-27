# [v13 - B2]: nhánh ngữ nghĩa ConvNeXt-T (pretrain ImageNet, ĐÓNG BĂNG) chạy song song với VGG19 của RAGNet
# [v13 - B3]: đường tắt sâu -> mịn trong decoder (y4->y2, y4->y1, y3->y1)
# Mọi lớp đổ vào mạng gốc đều khởi tạo 0 -> bước 0 cho đầu ra y hệt RAGNet / v9g.
import torch
import torch.nn as nn
import torch.nn.functional as F

SEM_NAME = 'convnext_tiny.fb_in1k'
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)
SEM_CH = (96, 192, 384)          # ConvNeXt-T: stage0 1/4, stage1 1/8, stage2 1/16
SEM_CH4 = 768                    # [THÊM MỚI - v13b] [v13 B2-deep] stage3 1/32
VGG_CH = (64, 128, 256, 512, 512)  # x1 1/1, x2 1/2, x3 1/4, x4 1/8, x5 1/16
VGG_CUT = ((0, 4), (4, 9), (9, 18), (18, 27), (27, 36))


def _resize(x, size):
    return x if x.shape[-2:] == tuple(size) else F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def _gn(ch):
    return nn.GroupNorm(1, ch)    # LayerNorm theo kênh, an toàn với batch 1


class SemBackbone(nn.Module):
    """ConvNeXt-T chỉ tới stage2 (1/16), đóng băng, luôn ở eval. Chạy từng stage để chen trao đổi hai chiều."""
    # [CODE CŨ GIỮ LẠI BẰNG #]: def __init__(self, pretrained=True, weights=''):
    def __init__(self, pretrained=True, weights='', deep=False):   # [THÊM MỚI - v13b]
        super(SemBackbone, self).__init__()
        import timm
        kw = {}
        if pretrained and weights:   # Kaggle tắt Internet: trỏ tới file trọng số tải sẵn
            kw['pretrained_cfg_overlay'] = dict(file=weights)
        m = timm.create_model(SEM_NAME, pretrained=pretrained, **kw)
        self.stem = m.stem
        self.deep = deep             # [THÊM MỚI - v13b] [v13 B2-deep]: giữ thêm stage3 (1/32, 768 kênh)
        # [CODE CŨ GIỮ LẠI BẰNG #]: self.stages = nn.ModuleList([m.stages[i] for i in range(3)])
        self.stages = nn.ModuleList([m.stages[i] for i in range(4 if deep else 3)])   # [THÊM MỚI - v13b]
        del m
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer('mean', torch.tensor(IMNET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(IMNET_STD).view(1, 3, 1, 1), persistent=False)
        self.eval()

    def train(self, mode=True):
        return super(SemBackbone, self).train(False)   # LUÔN eval

    def prep(self, img_bgr):
        return (img_bgr[:, [2, 1, 0]] - self.mean) / self.std   # ảnh cv2 BGR [0,1] -> chuẩn ImageNet

    def forward(self, img_bgr):
        """Chạy thuần (không trao đổi), trả [c1 1/4, c2 1/8, c3 1/16]."""
        c = self.stages[0](self.stem(self.prep(img_bgr)))
        out = [c]
        # [CODE CŨ GIỮ LẠI BẰNG #]: for i in (1, 2):
        for i in range(1, len(self.stages)):   # [THÊM MỚI - v13b]
            c = self.stages[i](c)
            out.append(c)
        return out


class Fuse(nn.Module):
    """x <- x + g ⊙ W(norm(c)); W khởi tạo 0, g = sigmoid(conv1x1[x, c]) (0.5 lúc đầu)."""
    def __init__(self, c_ch, x_ch):
        super(Fuse, self).__init__()
        self.norm_c = _gn(c_ch)
        self.norm_x = _gn(x_ch)
        self.proj = nn.Conv2d(c_ch, x_ch, 1)
        self.gate = nn.Conv2d(c_ch + x_ch, x_ch, 1)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.gate.bias)
        self.stats = 0.0

    # [CODE CŨ GIỮ LẠI BẰNG #]: def forward(self, x, c, zm=False):
    def forward(self, x, c, zm=False, m=None):
        c = self.norm_c(_resize(c, x.shape[-2:]))
        g = torch.sigmoid(self.gate(torch.cat([self.norm_x(x), c], 1)))
        add = g * self.proj(c)
        if zm: 
            add = add - add.mean(dim=(2, 3), keepdim=True) 
        if m is not None:                                       # [v13 B3m]: khoá vùng sạch theo M̂
            add = add * _resize(m, x.shape[-2:])
        if self.training:
            self.stats = add.detach().abs().mean().item()
        return x + add


class Adapter(nn.Module):
    """Chiều VGG -> backbone: c <- c + W(norm(x)); W khởi tạo 0."""
    def __init__(self, x_ch, c_ch):
        super(Adapter, self).__init__()
        self.norm = _gn(x_ch)
        self.proj = nn.Conv2d(x_ch, c_ch, 1)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        self.stats = 0.0

    def forward(self, c, x):
        add = self.proj(self.norm(_resize(x, c.shape[-2:])))
        if self.training:
            self.stats = add.detach().abs().mean().item()
        return c + add


class Pyramid(nn.Module):
    """Dọc sâu -> nông: gom c1 (1/4), c2 (1/8), c3 (1/16) thành một bản đồ 64 kênh ở 1/4."""
    # [CODE CŨ GIỮ LẠI BẰNG #]: def __init__(self, out_ch=64):
    def __init__(self, out_ch=64, chs=SEM_CH):   # [THÊM MỚI - v13b]
        super(Pyramid, self).__init__()
        # [CODE CŨ GIỮ LẠI BẰNG #]: self.lat = nn.ModuleList([nn.Sequential(_gn(c), nn.Conv2d(c, out_ch, 1)) for c in SEM_CH])
        self.lat = nn.ModuleList([nn.Sequential(_gn(c), nn.Conv2d(c, out_ch, 1)) for c in chs])   # [THÊM MỚI - v13b]
        self.mix = nn.Sequential(nn.GELU(), nn.Conv2d(out_ch, out_ch, 3, padding=1))

    def forward(self, cs):
        size = cs[0].shape[-2:]
        p = sum(_resize(l(c), size) for l, c in zip(self.lat, cs))
        return self.mix(p)


class SemFusion(nn.Module):
    """
    Bộ hợp nhất cho MỘT encoder VGG (G_R) hoặc dùng chung cho E_I và E_R (G_T).
      ngang : c1 -> x3 (1/4), c2 -> x4 (1/8), c3 -> x5 (1/16)
      dọc   : pyramid(c1, c2, c3) -> x2 (1/2), x1 (1/1)
      two_way=True (G_R): thêm chiều VGG -> backbone ở 1/4 và 1/8 (ảnh hưởng các stage sau của backbone)
    """
    # [CODE CŨ GIỮ LẠI BẰNG #]: def __init__(self, two_way=False):
    def __init__(self, two_way=False, vertical=True, deep=False):   # [THÊM MỚI - v13b]
        super(SemFusion, self).__init__()
        self.two_way = two_way
        self.deep = deep              # [THÊM MỚI - v13b] [v13 B2-deep]: stage3 (c4) -> x5 (ngang, một chiều) + vào pyramid
        self.vertical = vertical      # [THÊM MỚI - v13b] [v13 B2-noV]: False -> bỏ nhánh dọc (pyramid -> x2, x1)
        self.h = nn.ModuleList([Fuse(SEM_CH[0], 256), Fuse(SEM_CH[1], 512), Fuse(SEM_CH[2], 512)])
        # [CODE CŨ GIỮ LẠI BẰNG #]: self.pyr = Pyramid(64)
        # [CODE CŨ GIỮ LẠI BẰNG #]: self.v = nn.ModuleList([Fuse(64, 64), Fuse(64, 128)])   # -> x1, x2
        if vertical:                  # [THÊM MỚI - v13b]
            self.pyr = Pyramid(64, SEM_CH + ((SEM_CH4,) if deep else ()))
            self.v = nn.ModuleList([Fuse(64, 64), Fuse(64, 128)])   # -> x1, x2
        if deep:                      # [THÊM MỚI - v13b]
            self.h4 = Fuse(SEM_CH4, 512)   # c4 (1/32) -> x5 (1/16), khởi tạo 0
        if two_way:
            self.a = nn.ModuleList([Adapter(256, SEM_CH[0]), Adapter(512, SEM_CH[1])])

    def stats(self):
        out = {f'h{i + 3}': m.stats for i, m in enumerate(self.h)}
        # [CODE CŨ GIỮ LẠI BẰNG #]: out.update({'v1': self.v[0].stats, 'v2': self.v[1].stats})
        if self.deep:                 # [THÊM MỚI - v13b]
            out['h5d'] = self.h4.stats
        if self.vertical:             # [THÊM MỚI - v13b]
            out.update({'v1': self.v[0].stats, 'v2': self.v[1].stats})
        if self.two_way:
            out.update({f'a{i + 3}': m.stats for i, m in enumerate(self.a)})
        return out


def vgg_sem_forward(features, img, fusion, bb=None, sem=None):
    """
    Encoder VGG19 có chen nhánh ngữ nghĩa. Trả (x1..x5) đã hợp nhất.
      - fusion.two_way: chạy backbone xen kẽ với VGG (cần bb), có trao đổi hai chiều
      - ngược lại     : dùng sem = [c1, c2, c3] tính sẵn (một chiều backbone -> VGG)
    """
    def vgg(x, lv):
        for i in range(*VGG_CUT[lv]):
            x = features[i](x)
        return x

    x1 = vgg(img, 0)
    x2 = vgg(x1, 1)
    x3 = vgg(x2, 2)
    if fusion.two_way:
        c1 = bb.stages[0](bb.stem(bb.prep(img)))
        c1 = fusion.a[0](c1, x3)                 # VGG -> backbone (1/4)
    else:
        c1 = sem[0]
    x3 = fusion.h[0](x3, c1)                     # backbone -> VGG (1/4)
    x4 = vgg(x3, 3)
    if fusion.two_way:
        c2 = fusion.a[1](bb.stages[1](c1), x4)   # VGG -> backbone (1/8)
    else:
        c2 = sem[1]
    x4 = fusion.h[1](x4, c2)
    x5 = vgg(x4, 4)
    c3 = bb.stages[2](c2) if fusion.two_way else sem[2]
    x5 = fusion.h[2](x5, c3)
    # [CODE CŨ GIỮ LẠI BẰNG #]: p = fusion.pyr([c1, c2, c3])                 # dọc sâu -> nông
    # [CODE CŨ GIỮ LẠI BẰNG #]: x2 = fusion.v[1](x2, p)
    # [CODE CŨ GIỮ LẠI BẰNG #]: x1 = fusion.v[0](x1, p)
    cs = [c1, c2, c3]                            # [THÊM MỚI - v13b]
    if getattr(fusion, 'deep', False):           # [THÊM MỚI - v13b] [v13 B2-deep]: stage3 -> x5 (một chiều) + pyramid
        c4 = bb.stages[3](c3) if fusion.two_way else sem[3]
        x5 = fusion.h4(x5, c4)
        cs.append(c4)
    if getattr(fusion, 'vertical', True):        # [THÊM MỚI - v13b] [v13 B2-noV]: tắt được nhánh dọc
        p = fusion.pyr(cs)                       # dọc sâu -> nông
        x2 = fusion.v[1](x2, p)
        x1 = fusion.v[0](x1, p)
    return x1, x2, x3, x4, x5


class DenseShortcut(nn.Module):
    """
    [B3] Đường tắt sâu -> mịn trong một decoder 4 tầng (d4 1/8, d3 1/4, d2 1/2, d1 1/1):
      d2 <- d2 + g ⊙ W(up(nén(d4)))
      d1 <- d1 + g ⊙ W(up(nén(d4)) , up(nén(d3)))
    Nén kênh ở độ phân giải thấp rồi mới phóng to (rẻ). W khởi tạo 0.
    """
    # [CODE CŨ GIỮ LẠI BẰNG #]: def __init__(self, chs=(256, 128, 64, 64), mid=32, zm=False):
    def __init__(self, chs=(256, 128, 64, 64), mid=32, zm=False, mgate=False):
        super(DenseShortcut, self).__init__()
        self.register_buffer('zm', torch.tensor(float(zm)))
        self.register_buffer('mgate', torch.tensor(float(mgate)))   # [v13 B3m]
        c4, c3, c2, c1 = chs
        self.c42 = nn.Conv2d(c4, mid, 1)
        self.c41 = nn.Conv2d(c4, mid, 1)
        self.c31 = nn.Conv2d(c3, mid, 1)
        self.f2 = Fuse(mid, c2)
        self.f1 = Fuse(2 * mid, c1)

    # [CODE CŨ GIỮ LẠI BẰNG #]: def to2(self, d2, d4):
    # [CODE CŨ GIỮ LẠI BẰNG #]:     return self.f2(d2, F.relu(_resize(self.c42(d4), d2.shape[-2:])), zm=bool(self.zm))
    # [CODE CŨ GIỮ LẠI BẰNG #]: def to1(self, d1, d4, d3):
    # [CODE CŨ GIỮ LẠI BẰNG #]:     u = torch.cat([_resize(self.c41(d4), d1.shape[-2:]), _resize(self.c31(d3), d1.shape[-2:])], 1)
    # [CODE CŨ GIỮ LẠI BẰNG #]:     return self.f1(d1, F.relu(u), zm=bool(self.zm))
    def to2(self, d2, d4, m=None):
        m = m if bool(self.mgate) else None
        return self.f2(d2, F.relu(_resize(self.c42(d4), d2.shape[-2:])), zm=bool(self.zm), m=m)
    def to1(self, d1, d4, d3, m=None):
        m = m if bool(self.mgate) else None
        u = torch.cat([_resize(self.c41(d4), d1.shape[-2:]), _resize(self.c31(d3), d1.shape[-2:])], 1)
        return self.f1(d1, F.relu(u), zm=bool(self.zm), m=m)

    def stats(self):
        return {'d42': self.f2.stats, 'd41+31': self.f1.stats}
    def _load_from_state_dict(self, sd, prefix, *args, **kw):    
        sd.setdefault(prefix + 'zm', self.zm.clone())
        sd.setdefault(prefix + 'mgate', self.mgate.clone())     # [v13 B3m]: tương thích checkpoint cũ
        super(DenseShortcut, self)._load_from_state_dict(sd, prefix, *args, **kw)


def detect_sem(state):
    return any(k.startswith('sem.') for k in state)


# [THÊM MỚI - v13b]
def detect_sem_vertical(state):
    """[v13 B2-noV]: checkpoint có nhánh dọc không (mặc định True nếu không có sem)."""
    has_sem = any(k.startswith('sem.') for k in state)
    return (not has_sem) or any(k.startswith('sem.pyr.') for k in state)


# [THÊM MỚI - v13b]
def detect_sem_deep(state):
    """[v13 B2-deep]: checkpoint có dùng stage3 không."""
    return any(k.startswith('sem.h4.') for k in state)


def detect_dsc(state):
    return any(k.startswith('dsc.') for k in state)
