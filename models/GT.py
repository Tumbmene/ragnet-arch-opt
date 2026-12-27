import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.padding import Conv2d
# [v4]: tiên nghiệm ngữ nghĩa từ backbone pretrain ImageNet (MaxViT-T), đóng băng
from models.semantic_prior import SemanticPrior
# [v5]: hiệu chỉnh cường độ toàn cục (GIC)
from models.gic import GIC
# [v9]: SACM theo dải tần + M̂ điều khiển trong/ngoài
# [CODE CŨ GIỮ LẠI BẰNG #]: from models.band_sacm import BandSACM, parse_band_cfg, mix
from models.band_sacm import BandSACM, BandRAGBranch, parse_band_cfg, mix   # [THÊM MỚI - band_rag]
from models.rgain import RGain   # [v10]
# [v13]: B2 nhánh ngữ nghĩa ConvNeXt-T, B3 đường tắt decoder
from models.semfuse import SemBackbone, SemFusion, DenseShortcut, vgg_sem_forward

# ==============================================================================
# [CẢI TIẾN PHƯƠNG ÁN 2 - SACM]: Spatial-Adaptive Calibration & Confidence Module
# - Mục tiêu: Căn chỉnh biên độ phản xạ trước phép trừ (alpha) và hậu kiểm độ
#   tin cậy mặt nạ theo ngữ cảnh không gian 7x7 (C^i) nhằm khắc phục sai số Stage 1
#   và hạn chế góc nhìn 1x1 cục bộ của MASK_GENE gốc.
# ==============================================================================
class SACM(nn.Module):
    def __init__(self, ch):
        super(SACM, self).__init__()
        mid_ch = max(1, ch // 2)
        num_groups = min(16, mid_ch)
        while mid_ch % num_groups != 0 and num_groups > 1:
            num_groups -= 1

        # 1. Ghép [F_I, F_R] (2C) -> nén xuống C/2, dùng GroupNorm (an toàn cho batch_size=1)
        self.compress = nn.Sequential(
            nn.Conv2d(ch * 2, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=num_groups, num_channels=mid_ch),
            nn.ReLU(inplace=True),
        )

        # 2. Quét không gian đa tỷ lệ song song: d=1 (viền cục bộ 3x3) & d=3 (vùng 7x7)
        self.dw_d1 = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, dilation=1, groups=mid_ch, bias=True)
        self.dw_d3 = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=3, dilation=3, groups=mid_ch, bias=True)
        self.relu = nn.ReLU(inplace=True)

        # 3. Hai đầu ra chuyên biệt (Dual-Head)
        # Head 1: alpha = 1 + 0.5*tanh(...) in (0.5, 1.5), zero-init -> alpha = 1.0 ở Epoch 0
        # [OPT]: chặn dưới 0.5 để không trượt về trạng thái 'w/o F_diff' (alpha -> 0)
        self.head_alpha = nn.Conv2d(mid_ch, ch, kernel_size=1, bias=True)
        # Head 2: C^i = sigmoid(...) in (0, 1), bias +3 -> C^i ≈ 0.95 ở Epoch 0 (tránh bão hòa gradient)
        self.head_conf = nn.Conv2d(mid_ch, ch, kernel_size=1, bias=True)

        self._init_heads()

    def _init_heads(self):
        # Initialization Trick: giữ nguyên phân phối pretrained ở bước đầu fine-tune
        nn.init.zeros_(self.head_alpha.weight)
        nn.init.zeros_(self.head_alpha.bias)

        # Head 2 dùng weight nhỏ std=1e-3 (tránh lệch mốc 0.95, vẫn dẫn gradient ngay từ step 0) + bias=+3
        nn.init.normal_(self.head_conf.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.head_conf.bias, 3.0)

    def forward(self, f_i, f_r):
        z = self.compress(torch.cat([f_i, f_r], dim=1))
        h = self.relu(self.dw_d1(z) + self.dw_d3(z))
        # [CODE CŨ GIỮ LẠI]: alpha = 2.0 * torch.sigmoid(self.head_alpha(h))
        alpha = 1.0 + 0.5 * torch.tanh(self.head_alpha(h))
        conf = torch.sigmoid(self.head_conf(h))
        # [OPT - LOG]: lưu thống kê alpha / conf để theo dõi bão hòa khi train
        if self.training:
            with torch.no_grad():
                self.stats = (alpha.min().item(), alpha.mean().item(),
                              conf.min().item(), conf.mean().item())
        return alpha, conf


# ==============================================================================
# [CẢI TIẾN PHƯƠNG ÁN 3 - SACM+ (v2)]
# Sửa 2 điểm yếu đo được ở SACM v1:
#   (1) C^i gần như không học (dạng nhân, chỉ đóng được mask)
#       -> 3B đổi sang CỘNG VÀO LOGIT của mask gốc: M_diff = sigmoid(logit_raw + dlogit),
#          dlogit zero-init => đóng hoặc MỞ mask đều được, khớp tuyệt đối RAGNet gốc ở bước 0.
#   (2) alpha làm hại vùng phản xạ mạnh vì chỉ nhìn [F_I, F_R]
#       -> đầu vào thêm F_dec và prior r của R_hat (cường độ, max cục bộ 7x7, |Laplacian|).
# ==============================================================================
def reflection_prior(r_hat):
    """Prior 3 kênh từ ảnh phản xạ dự đoán R_hat (B,3,H,W), không truyền gradient về G_R."""
    r_hat = r_hat.detach()
    y = 0.114 * r_hat[:, 0:1] + 0.587 * r_hat[:, 1:2] + 0.299 * r_hat[:, 2:3]   # ảnh BGR (cv2)
    lap_k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                         device=y.device, dtype=y.dtype).view(1, 1, 3, 3)
    lap = F.conv2d(y, lap_k, padding=1).abs()
    mx = F.max_pool2d(y, kernel_size=7, stride=1, padding=3)
    return torch.cat([y, mx, lap], dim=1)


class SACMv2(nn.Module):
    # [CODE CŨ GIỮ LẠI BẰNG #]: def __init__(self, ch, prior_ch=3, io=False, mgate=False):
    def __init__(self, ch, prior_ch=3, io=False, mgate=False, sub_mode='mul'):   # [THÊM MỚI - ablation SACM]
        super(SACMv2, self).__init__()
        self.sub_mode = sub_mode   # [THÊM MỚI - ablation SACM]
        if self.sub_mode == 'add':
            self.register_buffer('sub_add_on', torch.ones(1))
        self.io = io   # [v9]: M̂ chọn head trong/ngoài
        self.mgate = bool(mgate)   # [v9gM]
        if self.mgate:
            self.register_buffer('mg_on', torch.ones(1))
        mid_ch = max(1, ch // 2)
        num_groups = min(16, mid_ch)
        while mid_ch % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        # Ghép [F_I, F_R, F_dec, r] (3C + 3) -> C/2
        self.compress = nn.Sequential(
            nn.Conv2d(ch * 3 + prior_ch, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=num_groups, num_channels=mid_ch),
            nn.ReLU(inplace=True),
        )
        self.dw_d1 = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, dilation=1, groups=mid_ch, bias=True)
        self.dw_d3 = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=3, dilation=3, groups=mid_ch, bias=True)
        self.relu = nn.ReLU(inplace=True)
        # Head 1: alpha = 1 + 0.5*tanh(.)  (zero-init -> alpha = 1)
        self.head_alpha = nn.Conv2d(mid_ch, ch, kernel_size=1, bias=True)
        # Head 2: dlogit cộng vào logit của M_diff (zero-init -> mask gốc giữ nguyên)
        self.head_mask = nn.Conv2d(mid_ch, ch, kernel_size=1, bias=True)
        heads = [self.head_alpha, self.head_mask]
        if io:   # [v9]: head_alpha/head_mask cũ = 'trong'; thêm head 'ngoài' (zero-init)
            self.head_alpha_out = nn.Conv2d(mid_ch, ch, kernel_size=1, bias=True)
            self.head_mask_out = nn.Conv2d(mid_ch, ch, kernel_size=1, bias=True)
            heads += [self.head_alpha_out, self.head_mask_out]
        for m in heads:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.stats_names = ('alpha', 'dlogit')

    def forward(self, f_i, f_r, f_dec, r, m=None):
        z = self.compress(torch.cat([f_i, f_r, f_dec, r], dim=1))
        h = self.relu(self.dw_d1(z) + self.dw_d3(z))
        # [CODE CŨ GIỮ LẠI BẰNG #]: if self.io and m is not None:   # [v9]
        # [CODE CŨ GIỮ LẠI BẰNG #]:     alpha = 1.0 + 0.5 * torch.tanh(mix(self.head_alpha(h), self.head_alpha_out(h), m))
        # [CODE CŨ GIỮ LẠI BẰNG #]:     dlogit = mix(self.head_mask(h), self.head_mask_out(h), m)
        # [CODE CŨ GIỮ LẠI BẰNG #]: else:
        # [CODE CŨ GIỮ LẠI BẰNG #]:     alpha = 1.0 + 0.5 * torch.tanh(self.head_alpha(h))
        # [CODE CŨ GIỮ LẠI BẰNG #]:     dlogit = self.head_mask(h)
        # [CODE CŨ GIỮ LẠI BẰNG #]: if getattr(self, 'mgate', False) and m is not None:   # [v9gM]
        # [CODE CŨ GIỮ LẠI BẰNG #]:     alpha = 1.0 + m * (alpha - 1.0)
        # [CODE CŨ GIỮ LẠI BẰNG #]:     dlogit = m * dlogit
        if self.io and m is not None:   # [v9]
            la = mix(self.head_alpha(h), self.head_alpha_out(h), m)
            dlogit = mix(self.head_mask(h), self.head_mask_out(h), m)
        else:
            la = self.head_alpha(h)
            dlogit = self.head_mask(h)
        if getattr(self, 'sub_mode', 'mul') == 'add':   # [THÊM MỚI - ablation SACM]
            alpha = 0.5 * torch.tanh(la)
        else:
            alpha = 1.0 + 0.5 * torch.tanh(la)
        if getattr(self, 'mgate', False) and m is not None:   # [v9gM]
            alpha = (m * alpha) if getattr(self, 'sub_mode', 'mul') == 'add' else (1.0 + m * (alpha - 1.0))   # [THÊM MỚI - ablation SACM]
            dlogit = m * dlogit
        if self.training:
            with torch.no_grad():
                self.stats = (alpha.min().item(), alpha.mean().item(),
                              dlogit.min().item(), dlogit.mean().item())
        return alpha, dlogit


class up(nn.Module):
    # [CODE CŨ GIỮ LẠI BẰNG #]: def __init__(self, in_ch, out_ch, conv_num,fea_ch, use_sacm=True, sacm_version='v1', use_loc=False,
    # [CODE CŨ GIỮ LẠI BẰNG #]:              v9=False, band_levels=0, band_gate=True, use_strength=False, clean_gate=False, band_loc=False, band_dc=False, mgate=False):
    # [CODE CŨ GIỮ LẠI BẰNG #]: def __init__(self, in_ch, out_ch, conv_num,fea_ch, use_sacm=True, sacm_version='v1', use_loc=False,
    # [CODE CŨ GIỮ LẠI BẰNG #]:              v9=False, band_levels=0, band_gate=True, use_strength=False, clean_gate=False, band_loc=False, band_dc=False, mgate=False,
    # [CODE CŨ GIỮ LẠI BẰNG #]:              sub_mode='mul', mask_mode='add'):   # [THÊM MỚI - ablation SACM]
    def __init__(self, in_ch, out_ch, conv_num,fea_ch, use_sacm=True, sacm_version='v1', use_loc=False,
                 v9=False, band_levels=0, band_gate=True, use_strength=False, clean_gate=False, band_loc=False, band_dc=False, mgate=False,
                 sub_mode='mul', mask_mode='add', band_rag_mode='none'):   # [THÊM MỚI - band_rag]
        super(up, self).__init__()
        self.sacm_sub_mode = sub_mode     # [THÊM MỚI - ablation SACM]
        self.sacm_mask_mode = mask_mode   # [THÊM MỚI - ablation SACM]
        self.band_rag_mode = band_rag_mode   # [THÊM MỚI - band_rag]
        self.band_rag = None                 # [THÊM MỚI - band_rag]
        if use_sacm and sacm_version == 'v2' and mask_mode != 'add':
            self.register_buffer('mask_mul_on', torch.tensor(2.0 if mask_mode == 'mul2' else 1.0))
        # [v9]: v9 -> prior thêm M̂ max (5 kênh); band_levels 0 = SACM không gian (+ trong/ngoài), 1/2 = BandSACM
        self.v9 = v9 and use_sacm and sacm_version == 'v2'
        self.use_loc = use_loc
        self.band_levels = band_levels if self.v9 else 0
        if band_rag_mode == 'mask_residual' and self.band_levels > 0 and not self.use_loc:
            raise ValueError('mask_residual requires the reflection location map (RLH)')
        self.use_sacm = use_sacm
        self.sacm_version = sacm_version
        
        self.up = nn.ConvTranspose2d(in_ch//2, in_ch//2, 2, stride=2)
        # partial conv
        self.cv = nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(in_ch,track_running_stats=False)
        self.ac = nn.ReLU(inplace=True)
        self.pooling = torch.nn.AvgPool2d(3,stride=1,padding=1)
        self.mask_gene = MASK_GENE(fea_ch)
        # [CẢI TIẾN SACM]: Khối học căn chỉnh biên độ & lọc tin cậy cho tầng giải mã RAG-i
        # [OPT]: use_sacm=False -> không tạo SACM, chạy y hệt RAGNet gốc (bản 'chỉ thêm loss')
        if use_sacm:
            # [v2]: SACM+ (cộng logit mask + đầu vào có F_dec và prior R_hat)
            # [v8]: use_loc -> prior 4 kênh (thêm M̂ của RLH)
            if self.v9:
                pch = 5 if use_loc else 3
                # [v11]: S là kênh prior thứ 5 (cần M̂) -> 6 kênh mỗi khối; BandSACM thêm số hạng S̃·A_S
                self.use_strength = use_strength and use_loc
                if self.use_strength:
                    pch += 1
                # [v9gB - RLH theo dải]: G_R cho 2 bản đồ [L̂ cấu trúc, Ŝ độ mạnh]; Ŝ là kênh prior thứ 6
                self.band_loc = bool(band_loc) and use_loc and not self.use_strength
                if self.band_loc:
                    pch += 1
                if self.band_levels > 0:
                    # [CODE CŨ GIỮ LẠI BẰNG #]: self.sacm = BandSACM(fea_ch, prior_ch=pch, levels=self.band_levels, gate=band_gate,
                    # [CODE CŨ GIỮ LẠI BẰNG #]:                      use_s=self.use_strength, clean_gate=clean_gate, band_dc=band_dc,
                    # [CODE CŨ GIỮ LẠI BẰNG #]:                      mgate=mgate)   # [v12], [v9gD], [v9gM]
                    # [CODE CŨ GIỮ LẠI BẰNG #]: self.sacm = BandSACM(fea_ch, prior_ch=pch, levels=self.band_levels, gate=band_gate,
                    # [CODE CŨ GIỮ LẠI BẰNG #]:                      use_s=self.use_strength, clean_gate=clean_gate, band_dc=band_dc,
                    # [CODE CŨ GIỮ LẠI BẰNG #]:                      mgate=mgate, sub_mode=sub_mode)   # [THÊM MỚI - ablation SACM] [v12], [v9gD], [v9gM]
                    # [CODE CŨ GIỮ LẠI BẰNG #]: use_br = band_rag_mode in ('mask', 'mask_pconv')
                    use_br = band_rag_mode in ('mask', 'mask_pconv', 'mask_hpconv', 'mask_residual')
                    self.sacm = BandSACM(fea_ch, prior_ch=pch, levels=self.band_levels, gate=band_gate,
                                         use_s=self.use_strength, clean_gate=clean_gate, band_dc=band_dc,
                                         mgate=mgate, sub_mode=sub_mode, save_ctx=use_br)   # [THÊM MỚI - band_rag]
                    if use_br:
                        # [CODE CŨ GIỮ LẠI BẰNG #]: self.band_rag = BandRAGBranch(fea_ch, levels=self.band_levels, use_pconv=(band_rag_mode == 'mask_pconv'))   # [THÊM MỚI - band_rag]
                        self.band_rag = BandRAGBranch(
                            fea_ch,
                            levels=self.band_levels,
                            use_pconv=(band_rag_mode in ('mask_pconv', 'mask_hpconv')),
                            high_pconv_only=(band_rag_mode == 'mask_hpconv'),
                            safe_mask=(band_rag_mode == 'mask_hpconv'),
                            use_strong_refine=(band_rag_mode == 'mask_residual'),
                        )   # [THÊM MỚI - band_rag]
                else:
                    # [CODE CŨ GIỮ LẠI BẰNG #]: self.sacm = SACMv2(fea_ch, prior_ch=pch, io=use_loc, mgate=mgate)   # [v9gM]
                    self.sacm = SACMv2(fea_ch, prior_ch=pch, io=use_loc, mgate=mgate, sub_mode=sub_mode)   # [THÊM MỚI - ablation SACM] [v9gM]
                    if self.use_strength or self.band_loc:     # cột trọng số của S / Ŝ khởi tạo 0
                        with torch.no_grad():
                            self.sacm.compress[0].weight[:, 3 * fea_ch + 4].zero_()
            else:
                # [CODE CŨ GIỮ LẠI BẰNG #]: self.sacm = SACMv2(fea_ch, prior_ch=4 if use_loc else 3) if sacm_version == 'v2' else SACM(fea_ch)
                self.sacm = SACMv2(fea_ch, prior_ch=4 if use_loc else 3, sub_mode=sub_mode) if sacm_version == 'v2' else SACM(fea_ch)   # [THÊM MỚI - ablation SACM]
        if conv_num == 2:
            self.conv = double_conv(in_ch, out_ch) 
        if conv_num == 4:
            self.conv = forth_conv(in_ch, out_ch)

    def forward(self, x1, x2, x3, prior=None, dec_add=None):
        x1 = self.up(x1)
        
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, (diffX // 2, diffX - diffX//2,
                        diffY // 2, diffY - diffY//2))
        # [v4]: cộng tiên nghiệm ngữ nghĩa vào F_dec (nhánh decoder dùng để inpainting vùng phản xạ mạnh)
        if dec_add is not None:
            x1 = x1 + dec_add

        # ======================================================================
        # [CODE GỐC RAGNet ĐƯỢC GIỮ LẠI BẰNG DẤU # - KHÔNG XOÁ]:
        # x = torch.cat([x2-x3, x1], dim=1)
        # mask, mask_e, mask_d = self.mask_gene(x3, x2, x1)     
        # x = self.cv(x*mask) #mask = [mask_x2_e, mask_x1_d]
        # mask_avg = torch.mean(self.pooling(mask),dim=1,keepdim=True)
        # mask_avg[mask_avg ==0] = 1
        # x = x*(1/mask_avg)
        # ======================================================================

        # [CẢI TIẾN PHƯƠNG ÁN 2 - SACM + 3A + 3B + M_bar an toàn có eps]:
        # x2 = F_I (Quan sát), x3 = F_R (Phản xạ), x1 = F_dec (Giải mã)
        if self.use_sacm and self.sacm_version == 'v2':
            # ---------------- SACM+ (v2) ----------------
            r = F.interpolate(prior, size=x2.shape[-2:], mode='area')
            if self.v9:
                m = None
                if self.use_loc:   # [v9]: thêm M̂ max (giữ đốm phản xạ nhỏ ở tầng thô); m = M̂ trung bình
                    r = torch.cat([r, F.adaptive_max_pool2d(prior[:, 3:4], x2.shape[-2:])], dim=1)
                    m = r[:, 3:4]
                s_t = None
                if getattr(self, 'use_strength', False):   # [v11]: S̃ = clamp(S / 0.3, 0, 1)
                    # [v11b]: thang lưu trong checkpoint; [v12-eval]: ngưỡng mềm _s_thr (mặc định 0 = như cũ)
                    s_t = torch.clamp((r[:, 4:5] - getattr(self, '_s_thr', 0.0)) / getattr(self, '_s_norm', 0.3), 0.0, 1.0)
                m_low = None
                if getattr(self, 'band_loc', False):    # [v9gB]: L̂ -> dải H, Ŝ -> dải LL
                    m_low = r[:, 4:5]
                if self.band_levels > 0:
                    f_diff, dlogit = self.sacm(x2, x3, x1, r, m, s_t, m_low=m_low)   # [v9]: trừ theo dải + IDWT
                else:
                    m_sp = m if m_low is None else torch.maximum(m, m_low)          # [v9gB]: upy1 dùng max(L̂, Ŝ)
                    alpha, dlogit = self.sacm(x2, x3, x1, r, m_sp)
                    # [CODE CŨ GIỮ LẠI BẰNG #]: f_diff = x2 - alpha * x3
                    if getattr(self, 'sacm_sub_mode', 'mul') == 'add':   # [THÊM MỚI - ablation SACM]
                        _rms = (x2.float().pow(2).mean(dim=(2, 3), keepdim=True) + 1e-6).sqrt().to(x2.dtype)
                        f_diff = x2 - (x3 + alpha * _rms)
                    else:
                        f_diff = x2 - alpha * x3
            else:
                alpha, dlogit = self.sacm(x2, x3, x1, r)
                # [CODE CŨ GIỮ LẠI BẰNG #]: f_diff = x2 - alpha * x3                                   # 3A
                if getattr(self, 'sacm_sub_mode', 'mul') == 'add':   # [THÊM MỚI - ablation SACM]
                    _rms = (x2.float().pow(2).mean(dim=(2, 3), keepdim=True) + 1e-6).sqrt().to(x2.dtype)
                    f_diff = x2 - (x3 + alpha * _rms)
                else:
                    f_diff = x2 - alpha * x3                                   # 3A
            x = torch.cat([f_diff, x1], dim=1)
            logit_e, logit_d = self.mask_gene.logits(x3, x2, x1)       # mask gốc, trước sigmoid
            # [CODE CŨ GIỮ LẠI BẰNG #]: mask_e = torch.sigmoid(logit_e + dlogit)                   # 3B: cộng logit (đóng/mở)
            _mm = getattr(self, 'sacm_mask_mode', 'add')   # [THÊM MỚI - ablation SACM]
            if _mm == 'mul':
                mask_e = torch.sigmoid(logit_e) * torch.sigmoid(dlogit + 3.0)
            elif _mm == 'mul2':
                mask_e = (torch.sigmoid(logit_e) * (2.0 * torch.sigmoid(dlogit))).clamp(0.0, 1.0)
            else:
                mask_e = torch.sigmoid(logit_e + dlogit)                   # 3B: cộng logit (đóng/mở)
            mask_d = torch.sigmoid(logit_d)
            mask = torch.cat([mask_e, mask_d], dim=1)
            # [CODE CŨ GIỮ LẠI BẰNG #]: x = self.cv(x * mask)
            # [CODE CŨ GIỮ LẠI BẰNG #]: mask_avg = torch.mean(self.pooling(mask), dim=1, keepdim=True)
            # [CODE CŨ GIỮ LẠI BẰNG #]: x = x / (mask_avg + 1e-6)
            if getattr(self, 'band_rag', None) is not None and self.sacm._last_ctx is not None:   # [THÊM MỚI - band_rag]
                dx_m, dy_pc = self.band_rag(x, mask, self.sacm._last_ctx)
                self.sacm._last_ctx = None
                x = self.cv(x * mask + dx_m)
                mask_avg = torch.mean(self.pooling(mask), dim=1, keepdim=True)
                x = x / (mask_avg + 1e-6)
                if dy_pc is not None:
                    x = x + dy_pc
                if self.band_rag.strong_refine is not None:
                    # Sau partial conv và chuẩn hóa: M̂ từ G_R định vị vùng cần hiệu chỉnh.
                    # Head cuối zero-init để bắt đầu đúng từ đầu ra band_mask.
                    x = x + m.to(dtype=x.dtype) * self.band_rag.strong_refine(x)
            else:
                x = self.cv(x * mask)
                mask_avg = torch.mean(self.pooling(mask), dim=1, keepdim=True)
                x = x / (mask_avg + 1e-6)
            x = self.bn(x)
            x = self.ac(x)
            x = self.conv(x)
            return x, mask, mask_e, mask_d

        if self.use_sacm:
            alpha, conf = self.sacm(x2, x3)
        else:
            alpha, conf = 1.0, 1.0   # tương đương RAGNet gốc

        # Bước 3A: Trừ có căn chỉnh biên độ: F_diff = F_I - (alpha * F_R)
        f_diff = x2 - alpha * x3
        x = torch.cat([f_diff, x1], dim=1)

        # Mask gốc pretrained (MASK_GENE) giữ nguyên
        _, mask_e_raw, mask_d = self.mask_gene(x3, x2, x1)

        # Bước 3B: Hậu kiểm mặt nạ nhánh trừ bằng bản đồ độ tin cậy C^i
        mask_e = mask_e_raw * conf
        mask = torch.cat([mask_e, mask_d], dim=1)

        # Partial conv 3x3 (trọng số gốc) + chuẩn hóa M_bar có eps (tránh chia 0 / nổ grad)
        x = self.cv(x * mask)
        mask_avg = torch.mean(self.pooling(mask), dim=1, keepdim=True)
        x = x / (mask_avg + 1e-6)

        x = self.bn(x)
        x = self.ac(x)
        
        x = self.conv(x)
        return x, mask, mask_e, mask_d
    

class outconv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(outconv, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        x = self.conv(x)
        return x
    
class DOWN(nn.Module):
    def __init__(self):
        super(DOWN, self).__init__()
        self.downsample = nn.Sequential(
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        x2 = self.downsample(x)
        x3 = self.downsample(x2)
        x4 = self.downsample(x3)
        return x,x2,x3,x4
   
class double_conv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(double_conv, self).__init__()
        self.conv = nn.Sequential(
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
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch,track_running_stats=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv(x)
        return x
    
class Encoder(nn.Module):
    def __init__(self,encoder):
        super(Encoder, self).__init__()
        self.encoder = encoder
        
    def forward(self,x):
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
        x4 = x  #torch.Size([1,512,28,28])
        for index in range(27,36):
            x = self.encoder.features[index](x) 
        x5 = x  #torch.Size([1,512,14,14])
        return x1, x2, x3, x4, x5

class MASK_GENE(nn.Module):
    def __init__(self, io_ch):
        super(MASK_GENE, self).__init__()
        self.mask_conv0 = nn.Conv2d(io_ch*3, io_ch*3, 1)
        self.mask_ac = nn.ReLU(inplace=True)
        self.mask_conv1 = nn.Conv2d(io_ch*3, io_ch*2, 1)
        self.io_ch = io_ch
        
    def forward(self, x1, x2, x3):
        x = torch.cat([x3, x2, x1], dim=1)
        mask = F.sigmoid(self.mask_conv1(self.mask_ac(self.mask_conv0(x))))
        mask_e, mask_d = torch.split(mask,self.io_ch,dim=1)
        return mask,mask_e,mask_d

    def logits(self, x1, x2, x3):
        # [v2]: trả về logit (trước sigmoid) để SACM+ cộng dlogit; trọng số giữ nguyên
        x = torch.cat([x3, x2, x1], dim=1)
        logit = self.mask_conv1(self.mask_ac(self.mask_conv0(x)))
        return torch.split(logit, self.io_ch, dim=1)
        
class GT_Model(nn.Module):
    def __init__(self, encoder_I, encoder_R, use_sacm=True, sacm_version='v1',
                 use_prior=False, prior_backbone='maxvit', prior_pretrained=True, prior_weights='',
                 use_gic=False, gic_use_r=True, gic_a_range=0.2, gic_b_range=0.1, use_loc=False,
                 v9=False, band_cfg='3320', band_gate=True, use_rgain=False, rgain_ll_max=4.0, rgain_ll_min=0.25,
                 use_strength=False, strength_norm=0.3, clean_gate=False, band_loc=False, band_dc=False,
                 use_trate=False, mgate=False,
                 # [CODE CŨ GIỮ LẠI BẰNG #]: use_sem=False, sem_pretrained=True, sem_weights='', use_dsc=False, dsc_zm=False):
                 # [CODE CŨ GIỮ LẠI BẰNG #]: use_sem=False, sem_pretrained=True, sem_weights='', use_dsc=False, dsc_zm=False, dsc_mgate=False):
                 # [CODE CŨ GIỮ LẠI BẰNG #]: use_sem=False, sem_pretrained=True, sem_weights='', use_dsc=False, dsc_zm=False, dsc_mgate=False, sem_vertical=True, sem_deep=False):   # [THÊM MỚI - v13b]
                 use_sem=False, sem_pretrained=True, sem_weights='', use_dsc=False, dsc_zm=False, dsc_mgate=False, sem_vertical=True, sem_deep=False,
                 # [CODE CŨ GIỮ LẠI BẰNG #]: sacm_sub_mode='mul', sacm_mask_mode='add'):   # [THÊM MỚI - ablation SACM]
                 sacm_sub_mode='mul', sacm_mask_mode='add', band_rag_mode='none'):   # [THÊM MỚI - band_rag]
        super(GT_Model, self).__init__()
        self.sacm_sub_mode = sacm_sub_mode     # [THÊM MỚI - ablation SACM]
        self.sacm_mask_mode = sacm_mask_mode   # [THÊM MỚI - ablation SACM]
        self.band_rag_mode = band_rag_mode     # [THÊM MỚI - band_rag]
        # [v13 B2]: ConvNeXt-T đóng băng, MỘT CHIỀU backbone -> VGG; một bộ hợp nhất DÙNG CHUNG cho E_I và E_R
        # (cùng phép biến đổi -> F_I − α·F_R vẫn so trong cùng không gian đặc trưng)
        self.use_sem = use_sem
        if use_sem:
            # [CODE CŨ GIỮ LẠI BẰNG #]: self.sem_bb = SemBackbone(pretrained=sem_pretrained, weights=sem_weights)
            # [CODE CŨ GIỮ LẠI BẰNG #]: self.sem = SemFusion(two_way=False)
            self.sem_bb = SemBackbone(pretrained=sem_pretrained, weights=sem_weights, deep=sem_deep)   # [THÊM MỚI - v13b]
            self.sem = SemFusion(two_way=False, vertical=sem_vertical, deep=sem_deep)                  # [THÊM MỚI - v13b]
        # [v13 B3]: đường tắt y4->y2, y4->y1, y3->y1
        self.use_dsc = use_dsc
        if use_dsc:
            # [CODE CŨ GIỮ LẠI BẰNG #]: self.dsc = DenseShortcut((256, 128, 64, 64), zm=dsc_zm)
            dsc_m = bool(dsc_mgate) and bool(use_loc and use_sacm and sacm_version == 'v2')
            self.dsc = DenseShortcut((256, 128, 64, 64), zm=dsc_zm, mgate=dsc_m)
        # [v10]: hiệu chỉnh biên độ R̂ theo dải (LL3/H3/H2/H1) trước khi vào G_T; khởi tạo s = 1 -> y hệt bản nền
        self.use_rgain = use_rgain
        if use_rgain:
            self.rgain = RGain(ll_range=(rgain_ll_min, rgain_ll_max))
        # [v9]: SACM theo dải tần (band_cfg = số dải cho upy4, upy3, upy2, upy1) + M̂ trong/ngoài
        self.v9 = v9 and use_sacm and sacm_version == 'v2'
        lv = parse_band_cfg(band_cfg) if self.v9 else [0, 0, 0, 0]
        self.band_cfg, self.band_gate = (band_cfg if self.v9 else '0000'), band_gate
        # [v8]: dùng bản đồ vị trí M̂ của G_R (RLH) làm kênh prior thứ 4 của SACM+ v2
        self.use_loc = use_loc and use_sacm and sacm_version == 'v2'
        if band_rag_mode == 'mask_residual' and (not self.use_loc or not any(lv)):
            raise ValueError('mask_residual requires v9 band stages and the reflection location map (RLH)')
        self._gr = []                      # tham chiếu G_R (không đăng ký module) -> lấy gr.last_loc
        # [v11]: dùng bản đồ độ đậm S của G_R (gr.last_S) trong BandSACM
        self.use_strength = use_strength and self.use_loc and self.v9
        if self.use_strength:   # [v11b]: thang S̃ = S / s_norm, lưu trong checkpoint (eval tự dùng đúng)
            self.register_buffer('s_norm', torch.tensor(float(strength_norm)))
        # [v12-eval]: ghi đè thang / ngưỡng S̃ CHỈ lúc eval (không lưu checkpoint). None/0 = dùng giá trị đã train
        self.s_norm_eval, self.s_thr = None, 0.0
        # [v12]: cổng sạch trong BandSACM
        self.clean_gate = bool(clean_gate) and self.v9
        self.band_dc = bool(band_dc) and self.v9                 # [v9gD]
        self.mgate = bool(mgate) and self.v9 and self.use_loc    # [v9gM]
        self.use_trate = bool(use_trate)                         # [v9gT]: prompt tỉ lệ truyền cho decoder
        if self.use_trate:
            from models.trate import TRate
            self.trate = TRate(out_chs=(256, 128, 64, 64))
        self.band_loc = bool(band_loc) and self.use_loc and self.v9 and not self.use_strength   # [v9gB]
        # [v5]: GIC ở cuối G_T (T̂' = a·T̂ + b), khởi tạo trung tính -> khớp v2 ở bước 0
        self.use_gic = use_gic
        if use_gic:
            self.gic = GIC(use_r=gic_use_r, a_range=gic_a_range, b_range=gic_b_range)
        self.use_sacm = use_sacm
        self.sacm_version = sacm_version
        # [v4]: tiên nghiệm vào decoder G_T: 1/16 -> I_x5 (đầu decoder), 1/8 -> F_dec của upy1
        self.use_prior = use_prior
        if use_prior:
            self.prior = SemanticPrior(prior_backbone, out_ch8=512, out_ch16=512,
                                       pretrained=prior_pretrained, weights=prior_weights)
        
        self.Encoder_I = Encoder(encoder_I)
        self.Encoder_R = Encoder(encoder_R)
        
        # [CODE CŨ GIỮ LẠI BẰNG #]: self.upy1 = up(1024, 256, 4, 512, use_sacm, sacm_version, self.use_loc, self.v9, lv[0], band_gate, self.use_strength, clean_gate, band_loc=band_loc, band_dc=band_dc, mgate=self.mgate)
        # [CODE CŨ GIỮ LẠI BẰNG #]: self.upy2 = up(512, 128, 4, 256, use_sacm, sacm_version, self.use_loc, self.v9, lv[1], band_gate, self.use_strength, clean_gate, band_loc=band_loc, band_dc=band_dc, mgate=self.mgate)
        # [CODE CŨ GIỮ LẠI BẰNG #]: self.upy3 = up(256, 64, 2, 128, use_sacm, sacm_version, self.use_loc, self.v9, lv[2], band_gate, self.use_strength, clean_gate, band_loc=band_loc, band_dc=band_dc, mgate=self.mgate)
        # [CODE CŨ GIỮ LẠI BẰNG #]: self.upy4 = up(128, 64, 2, 64, use_sacm, sacm_version, self.use_loc, self.v9, lv[3], band_gate, self.use_strength, clean_gate, band_loc=band_loc, band_dc=band_dc, mgate=self.mgate)
        # [CODE CŨ GIỮ LẠI BẰNG #]: self.upy1 = up(1024, 256, 4, 512, use_sacm, sacm_version, self.use_loc, self.v9, lv[0], band_gate, self.use_strength, clean_gate, band_loc=band_loc, band_dc=band_dc, mgate=self.mgate, sub_mode=sacm_sub_mode, mask_mode=sacm_mask_mode)   # [THÊM MỚI - ablation SACM]
        # [CODE CŨ GIỮ LẠI BẰNG #]: self.upy2 = up(512, 128, 4, 256, use_sacm, sacm_version, self.use_loc, self.v9, lv[1], band_gate, self.use_strength, clean_gate, band_loc=band_loc, band_dc=band_dc, mgate=self.mgate, sub_mode=sacm_sub_mode, mask_mode=sacm_mask_mode)   # [THÊM MỚI - ablation SACM]
        # [CODE CŨ GIỮ LẠI BẰNG #]: self.upy3 = up(256, 64, 2, 128, use_sacm, sacm_version, self.use_loc, self.v9, lv[2], band_gate, self.use_strength, clean_gate, band_loc=band_loc, band_dc=band_dc, mgate=self.mgate, sub_mode=sacm_sub_mode, mask_mode=sacm_mask_mode)   # [THÊM MỚI - ablation SACM]
        # [CODE CŨ GIỮ LẠI BẰNG #]: self.upy4 = up(128, 64, 2, 64, use_sacm, sacm_version, self.use_loc, self.v9, lv[3], band_gate, self.use_strength, clean_gate, band_loc=band_loc, band_dc=band_dc, mgate=self.mgate, sub_mode=sacm_sub_mode, mask_mode=sacm_mask_mode)   # [THÊM MỚI - ablation SACM]
        self.upy1 = up(1024, 256, 4, 512, use_sacm, sacm_version, self.use_loc, self.v9, lv[0], band_gate, self.use_strength, clean_gate, band_loc=band_loc, band_dc=band_dc, mgate=self.mgate, sub_mode=sacm_sub_mode, mask_mode=sacm_mask_mode, band_rag_mode=band_rag_mode)   # [THÊM MỚI - band_rag]
        self.upy2 = up(512, 128, 4, 256, use_sacm, sacm_version, self.use_loc, self.v9, lv[1], band_gate, self.use_strength, clean_gate, band_loc=band_loc, band_dc=band_dc, mgate=self.mgate, sub_mode=sacm_sub_mode, mask_mode=sacm_mask_mode, band_rag_mode=band_rag_mode)   # [THÊM MỚI - band_rag]
        self.upy3 = up(256, 64, 2, 128, use_sacm, sacm_version, self.use_loc, self.v9, lv[2], band_gate, self.use_strength, clean_gate, band_loc=band_loc, band_dc=band_dc, mgate=self.mgate, sub_mode=sacm_sub_mode, mask_mode=sacm_mask_mode, band_rag_mode=band_rag_mode)   # [THÊM MỚI - band_rag]
        self.upy4 = up(128, 64, 2, 64, use_sacm, sacm_version, self.use_loc, self.v9, lv[3], band_gate, self.use_strength, clean_gate, band_loc=band_loc, band_dc=band_dc, mgate=self.mgate, sub_mode=sacm_sub_mode, mask_mode=sacm_mask_mode, band_rag_mode=band_rag_mode)   # [THÊM MỚI - band_rag]
        self.outTc = outconv(64, 3)
        self.down = DOWN()
           
    def bind_gr(self, gr):
        """[v8]: gắn G_R để G_T tự lấy M̂ (gr.last_loc) của lần chạy G_R ngay trước đó."""
        self._gr = [gr]
        return self

    def forward(self, input_I, input_R, map_thr=None, map_encoder=None, loc=None):
        if self.use_rgain:   # [v10]: R̂' = hiệu chỉnh biên độ theo dải (dùng M̂, z3 của lần chạy G_R ngay trước)
            gr = self._gr[0] if self._gr else None
            loc_g = loc if loc is not None else getattr(gr, 'last_loc', None)
            if loc_g is not None and (loc_g.shape[-2:] != input_I.shape[-2:] or loc_g.shape[0] != input_I.shape[0]):
                loc_g = None
            z3 = getattr(gr, 'last_z3', None)
            if z3 is not None and z3.shape[0] != input_I.shape[0]:
                z3 = None
            input_R = self.rgain(input_I, input_R, loc_g, z3)
        if self.use_sem:   # [v13 B2]: R̂ qua backbone có gradient (về G_R); I không cần gradient
            c_R = self.sem_bb(input_R)
            R_x1, R_x2, R_x3, R_x4, R_x5 = vgg_sem_forward(self.Encoder_R.encoder.features, input_R, self.sem, sem=c_R)
            with torch.no_grad():
                c_I = self.sem_bb(input_I)
            I_x1, I_x2, I_x3, I_x4, I_x5 = vgg_sem_forward(self.Encoder_I.encoder.features, input_I, self.sem, sem=c_I)
        else:
            I_x1, I_x2, I_x3, I_x4, I_x5 = self.Encoder_I(input_I)
            R_x1, R_x2, R_x3, R_x4, R_x5 = self.Encoder_R(input_R)
             
        prior = reflection_prior(input_R) if (self.use_sacm and self.sacm_version == 'v2') else None
        if self.use_loc:
            if loc is None and self._gr:
                loc = self._gr[0].last_loc
            if loc is None or loc.shape[-2:] != input_I.shape[-2:] or loc.shape[0] != input_I.shape[0]:
                raise RuntimeError('[v8] G_T cần M̂ từ G_R: gọi gt.bind_gr(gr) và chạy gr(I) ngay trước gt(I, R)')
            prior = torch.cat([prior, loc.detach()], dim=1)
        if self.use_strength:
            for m in (self.upy1, self.upy2, self.upy3, self.upy4):
                m._s_norm = float(self.s_norm_eval or self.s_norm)
                m._s_thr = float(self.s_thr or 0.0)
        if self.use_strength:   # [v11]: S (1/8) -> kích thước ảnh, detach, kênh prior thứ 5
            S = self._gr[0].last_S if self._gr else None
            if S is None or S.shape[0] != input_I.shape[0]:
                raise RuntimeError('[v11] G_T cần S từ G_R: gọi gt.bind_gr(gr) và chạy gr(I) ngay trước gt(I, R)')
            S = F.interpolate(S.detach(), size=input_I.shape[-2:], mode='bilinear', align_corners=False)
            prior = torch.cat([prior, S], dim=1)
        dec8 = None
        if self.use_prior:
            feats = self.prior.extract(input_I)
            I_x5 = I_x5 + self.prior.adapt(feats, 16, I_x5.shape[-2:])
            dec8 = self.prior.adapt(feats, 8, I_x4.shape[-2:])
        tp = self.trate.prompts(input_I) if self.use_trate else None      # [v9gT]
        y4, mask4,mask4_e,mask4_d= self.upy1(I_x5, I_x4, R_x4, prior, dec8)
        if tp is not None: y4 = self.trate.apply(y4, tp[0])
        y3, mask3,mask3_e,mask3_d = self.upy2(y4, I_x3, R_x3, prior)
        if tp is not None: y3 = self.trate.apply(y3, tp[1])
        y2, mask2,mask2_e,mask2_d = self.upy3(y3, I_x2, R_x2, prior)
        if tp is not None: y2 = self.trate.apply(y2, tp[2])
        m_dsc = loc.amax(dim=1, keepdim=True).detach() if self.use_loc else None   # [v13 B3m]: khoá vùng sạch theo M̂
        if self.use_dsc:   # [v13 B3]: y4 -> y2
            # [CODE CŨ GIỮ LẠI BẰNG #]: y2 = self.dsc.to2(y2, y4)
            y2 = self.dsc.to2(y2, y4, m=m_dsc)
        y1, mask1,mask1_e,mask1_d = self.upy4(y2, I_x1, R_x1, prior)
        if tp is not None: y1 = self.trate.apply(y1, tp[3])
        if self.use_dsc:   # [v13 B3]: y4, y3 -> y1
            # [CODE CŨ GIỮ LẠI BẰNG #]: y1 = self.dsc.to1(y1, y4, y3)
            y1 = self.dsc.to1(y1, y4, y3, m=m_dsc)
        y = self.outTc(y1)
        # [CODE CŨ GIỮ LẠI BẰNG #]: if not self.training: return F.sigmoid(y),
        T = F.sigmoid(y)
        if self.use_gic:
            T = self.gic(input_I, input_R, T)          # [v5]: T̂' = clamp(a·T̂ + b, 0, 1)
        if not self.training:
            return T,
        
        map_1, map_2, map_3, map_4 = self.down(map_thr)
        map_1e, map_2e, map_3e, map_4e = self.down(map_encoder)
        list_map = [map_1, map_2, map_3, map_4]
        list_R = [R_x1, R_x2, R_x3, R_x4]
        list_mask = [mask1, mask2, mask3, mask4]
        list_mask_encoder = [mask1_e, mask2_e, mask3_e, mask4_e]
        list_map_encoder = [map_1e, map_2e, map_3e, map_4e]
        
        # [CODE CŨ GIỮ LẠI BẰNG #]: return F.sigmoid(y), list_map, ...
        return T, list_map, list_R, list_mask, list_mask_encoder, list_map_encoder


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator,self).__init__()

        self.layers=nn.Sequential(
            # layer_1: [batch, 256, 256, 3 * 2] => [batch, 128, 128, 64]
            Conv2d(6, 64, kernel_size=4, stride=2),
            nn.BatchNorm2d(num_features=64),
            nn.LeakyReLU(0.2,inplace=True),

            # layer_2: [batch, 128, 128, 64] => [batch, 64, 64, 64]
            Conv2d(64, 64, kernel_size=4, stride=2),
            nn.BatchNorm2d(num_features=64),
            nn.LeakyReLU(0.2, inplace=True),

            # layer_3: [batch, 64, 64, 64] => [batch, 32, 32, 64 ]
            Conv2d(64, 64, kernel_size=4, stride=2),
            nn.BatchNorm2d(num_features=64),
            nn.LeakyReLU(0.2, inplace=True),

            # layer_4: [batch, 32, 32, 64] => [batch, 32, 32, 1]
            Conv2d(64, 1, kernel_size=4, stride=1),
            nn.Sigmoid()
        )

    def forward(self, blended, transmission):
        input = torch.cat([blended, transmission], dim=1)
        return self.layers(input)


















