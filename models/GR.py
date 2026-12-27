import torch
import torch.nn as nn
import torch.nn.functional as F
# [CẢI TIẾN STAGE 1]: khối Transformer (Restormer MDTA + GDFN) cho G_R lai CNN + Transformer
from models.transformer_block import GlobalContextBlock
# [v4]: tiên nghiệm ngữ nghĩa (tuỳ chọn) cho G_R
from models.semantic_prior import SemanticPrior
# [v6]: RRM-G tinh chỉnh biên độ R̂ theo vùng (đặt sau G_R)
from models.rrm import RRM
# [v8]: đầu định vị phản xạ
from models.rlh import RLH
# [v11]: bản đồ độ đậm S + FiLM decoder
from models.strength import StrengthHead, FiLM
# [HF]: nhanh chi tiet tan so cao
from models.hfd import HFDetail
# [v13]: B2 nhánh ngữ nghĩa ConvNeXt-T, B3 đường tắt decoder
from models.semfuse import SemBackbone, SemFusion, DenseShortcut, vgg_sem_forward

class up(nn.Module):
    def __init__(self, in_ch, out_ch, conv_num):
        super(up, self).__init__()
        
        self.up = nn.ConvTranspose2d(in_ch//2, in_ch//2, 2, stride=2)
        if conv_num == 2:
            self.conv = double_conv(in_ch, out_ch)
        if conv_num == 4:
            self.conv = forth_conv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, (diffX // 2, diffX - diffX//2,
                        diffY // 2, diffY - diffY//2))

        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x

class outconv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(outconv, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        x = self.conv(x)
        return x
   
class double_conv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(double_conv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.BatchNorm2d(in_ch,track_running_stats=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch,track_running_stats=False),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv(x)
        return x
    
class forth_conv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(forth_conv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.BatchNorm2d(in_ch,track_running_stats=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.BatchNorm2d(in_ch,track_running_stats=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.BatchNorm2d(in_ch,track_running_stats=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch,track_running_stats=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv(x)
        return x
    
class GR_Model(nn.Module):
    def __init__(self, encoder, use_tb=False, tb_blocks=1, tb_heads=8,
                 use_prior=False, prior_backbone='maxvit', prior_pretrained=True, prior_weights='', use_rrm=False,
                 rrm_g_max=4.0, rrm_b_range=0.05, use_rlh=False, use_strength=False,
                 strength_init=0.05, rlh_lap=False, rlh_out=1, use_hfd=False, hfd_sigma=2.0,
                 # [CODE CŨ GIỮ LẠI BẰNG #]: use_sem=False, sem_pretrained=True, sem_weights='', use_dsc=False, dsc_zm=False):
                 use_sem=False, sem_pretrained=True, sem_weights='', use_dsc=False, dsc_zm=False, sem_vertical=True, sem_deep=False):   # [THÊM MỚI - v13b]
        super(GR_Model, self).__init__()
        self.encoder = encoder
        # [v13 B2]: ConvNeXt-T đóng băng chạy xen kẽ với VGG, trao đổi HAI CHIỀU (1/4, 1/8, 1/16) + dọc xuống 1/2, 1/1
        self.use_sem = use_sem
        if use_sem:
            assert not (use_tb or use_prior), '[v13] use_sem không dùng chung với use_tb / use_prior'
            # [CODE CŨ GIỮ LẠI BẰNG #]: self.sem_bb = SemBackbone(pretrained=sem_pretrained, weights=sem_weights)
            # [CODE CŨ GIỮ LẠI BẰNG #]: self.sem = SemFusion(two_way=True)
            self.sem_bb = SemBackbone(pretrained=sem_pretrained, weights=sem_weights, deep=sem_deep)   # [THÊM MỚI - v13b]
            self.sem = SemFusion(two_way=True, vertical=sem_vertical, deep=sem_deep)                   # [THÊM MỚI - v13b]
        # [v13 B3]: đường tắt z4->z2, z4->z1, z3->z1
        self.use_dsc = use_dsc
        if use_dsc:
            self.dsc = DenseShortcut((256, 128, 64, 64), zm=dsc_zm)
        # [HF]: nhanh chi tiet tan so cao (lop cuoi khoi tao 0 -> buoc 0 y het G_R cu)
        self.use_hfd = use_hfd
        self.last_hf = None
        if use_hfd:
            self.hfd = HFDetail(ch_dec=64, ch_enc=64, mid=48, sigma=hfd_sigma)
        # [v8]: RLH dự đoán bản đồ vị trí phản xạ M̂ từ decoder (z3 1/4 + z1 1/1); không đổi đường R̂
        self.use_rlh = use_rlh
        self.last_loc, self.last_loc_logit = None, None
        if use_rlh:
            self.rlh = RLH(ch_low=128, ch_high=64, lap=rlh_lap, n_out=rlh_out)   # [RLH v2]: lap -> nhánh Laplacian từ I
        # [v11]: S (độ đậm, 1/8) từ z4 + FiLM ở z3 (1/4) và z2 (1/2); FiLM khởi tạo 0 -> G_R y hệt bản cũ
        self.use_strength = use_strength
        self.last_S = None
        if use_strength:
            self.sh = StrengthHead(in_ch=256, mid=64, init_s=strength_init)   # [v11b]: khởi tạo S chỉnh được
            self.film3 = FiLM(cond_ch=65, feat_ch=128)
            self.film2 = FiLM(cond_ch=65, feat_ch=64)
        # [v6]: RRM-G (khởi tạo trung tính -> R̂' = R̂ ở bước 0)
        self.use_rrm = use_rrm
        if use_rrm:
            import math
            # phạm vi g ∈ [1/g_max, g_max], b ∈ [-b_range, b_range] (lưu trong buffer của checkpoint)
            self.rrm = RRM(g_range=math.log(rrm_g_max), b_range=rrm_b_range)
        # [v4]: tiên nghiệm ngữ nghĩa cộng vào VGG 1/8 và 1/16 của G_R
        self.use_prior = use_prior
        if use_prior:
            self.prior = SemanticPrior(prior_backbone, out_ch8=512, out_ch16=512,
                                       pretrained=prior_pretrained, weights=prior_weights)
        # [CẢI TIẾN STAGE 1]: chèn Transformer ở tầng sâu của encoder (1/8 và 1/16, 512 kênh)
        # gamma zero-init -> lúc đầu G_R khớp tuyệt đối bản gốc; use_tb=False = G_R gốc
        self.use_tb = use_tb
        if use_tb:
            self.tb4 = GlobalContextBlock(512, num_blocks=tb_blocks, num_heads=tb_heads)
            self.tb5 = GlobalContextBlock(512, num_blocks=tb_blocks, num_heads=tb_heads)
       
        self.upz1 = up(1024, 256, 4)  
        self.upz2 = up(512, 128, 4)
        self.upz3 = up(256, 64, 2)
        self.upz4 = up(128, 64, 2)  
        self.outzc = outconv(64, 3)        
        
    def forward(self, x):
        inp = x                  # [v6]: giữ ảnh vào cho RRM
        feats = self.prior.extract(x) if self.use_prior else None
        if self.use_sem:         # [v13 B2]
            x1, x2, x3, x4, x5 = vgg_sem_forward(self.encoder.features, x, self.sem, bb=self.sem_bb)
        else:
            x1, x2, x3, x4, x5 = self._vgg(x, feats)
        return self._decode(inp, x1, x2, x3, x4, x5)

    def _vgg(self, x, feats):
        for index in range(0,4):
            x = self.encoder.features[index](x) 
        x1 = x  #torch.Size([1,64,224,224])
        for index in range(4,9):
            x = self.encoder.features[index](x)  
        x2 = x  #torch.Size([1,128,112,112])
        for index in range(9,18): 
            x = self.encoder.features[index](x)  
        x3 = x  #torch.Size([1,256,56,56])
        for index in range(18,27):
            x = self.encoder.features[index](x)
        if self.use_tb:
            x = self.tb4(x)      # [TB 1/8]: ngữ cảnh toàn cục, lan tiếp xuống tầng 1/16
        if self.use_prior:
            x = x + self.prior.adapt(feats, 8, x.shape[-2:])     # [v4 1/8]
        x4 = x  #torch.Size([1,512,28,28])
        for index in range(27,36):
            x = self.encoder.features[index](x) 
        if self.use_tb:
            x = self.tb5(x)      # [TB 1/16]
        if self.use_prior:
            x = x + self.prior.adapt(feats, 16, x.shape[-2:])    # [v4 1/16]
        x5 = x  #torch.Size([1,512,14,14])
        return x1, x2, x3, x4, x5

    def _decode(self, inp, x1, x2, x3, x4, x5):
        z4 = self.upz1(x5, x4)   
        if self.use_strength:    # [v11]
            S, h_S = self.sh(z4)
            self.last_S = S
            cond = torch.cat([S.detach(), h_S], dim=1)
        z3 = self.upz2(z4, x3)   
        if self.use_strength:
            z3 = self.film3(z3, cond)
        self.last_z3 = z3        # [v10]: RGain của G_T dùng làm ngữ cảnh
        z2 = self.upz3(z3, x2)
        if self.use_strength:
            z2 = self.film2(z2, cond)
        if self.use_dsc:         # [v13 B3]: z4 -> z2
            z2 = self.dsc.to2(z2, z4)
        z1 = self.upz4(z2, x1)
        if self.use_dsc:         # [v13 B3]: z4, z3 -> z1
            z1 = self.dsc.to1(z1, z4, z3)
        out_R = self.outzc(z1)
        
        # [CODE CŨ GIỮ LẠI BẰNG #]: return F.sigmoid(out_R)
        R = F.sigmoid(out_R)
        if self.use_hfd:         # [HF]: R_hat = clamp(R_goc + d), d thuan cao tan
            d = self.hfd(z1, x1, inp)
            self.last_hf = d
            R = torch.clamp(R + d, 0.0, 1.0)
        if self.use_rlh:
            self.last_loc_logit = self.rlh(z3, z1, inp)     # [v8]; [RLH v2]: thêm ảnh vào cho nhánh Laplacian
            self.last_loc = torch.sigmoid(self.last_loc_logit)
        if self.use_rrm:
            R = self.rrm(inp, R, x3, x4)     # [v6]: R̂' = clamp(g·R̂ + b)
        return R
    



















