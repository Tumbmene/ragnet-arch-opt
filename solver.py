from utils.utils import parse_syn_cfg   # [v12]
import os
import time
import csv
import cv2
import numpy as np
import torch
import torchvision.models as models
import torch.nn.functional as F
import math

from models.GT import Discriminator, GT_Model
from models.GR import GR_Model
from models.encoder_build import encoder
from data.dataset import MyDataset, FusionDataset
from utils.utils import is_image_file
from test import test_state
from models.rrm import rrm_losses     # [v6]
from models.rgain import rgain_reg    # [v10]
from models.trate import tr_label, tr_loss    # [v9gT]
from models.rlh import loc_label, loc_loss, loc_iou   # [v8]
from models.strength import strength_label, strength_loss   # [v11]

try:
    from plot_metrics import plot_training_metrics
except ImportError:
    plot_training_metrics = None

EPS = 1e-12

def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    try:
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

class Solver:
    def __init__(self, args):
        # [KAGGLE SAFE STOP]: Ghi nhận mốc thời gian từ lúc khởi tạo (tính cả thời gian load ảnh)
        self.session_start_time = time.time()
        self.args = args
        self.start_epoch = 0
        self.global_step = 0
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.encoder_I = encoder().to(self.device)
        self.encoder_R = encoder().to(self.device)
        
        # VGG-19 Feature Extractor for Perceptual Loss
        self.vgg_feature = models.vgg19()
        vgg_ckpt = self.args.vgg_feature_pretrained_ckpt
        if not os.path.exists(vgg_ckpt):
            candidates = [
                './checkpoint/vgg19-dcbb9e9d.pth',
                'G:/_Antigravity_/_RAGNET_/checkpoint/vgg19-dcbb9e9d.pth',
                'G:/_Reflection_data_/RAGNet/checkpoint/vgg19-dcbb9e9d.pth'
            ]
            for c in candidates:
                if os.path.exists(c):
                    vgg_ckpt = c
                    break
        
        print(f"Loading VGG-19 feature backbone from: {vgg_ckpt}")
        vgg_state = torch.load(vgg_ckpt, map_location=self.device)
        self.vgg_feature.load_state_dict(vgg_state)
        del vgg_state
        self.vgg_feature.to(self.device)
        self.vgg_feature.eval()
        for param in self.vgg_feature.parameters():
            param.requires_grad = False
            
        self.encoder = encoder().to(self.device)

    def prepare_data(self, train_path, is_ref_syn):
        blended = []
        transmission = []
        reflection = []
        
        if is_ref_syn:
            print(f'Loading synthetic data from: {train_path}...')
        else:
            print(f'Loading real data from: {train_path}...')
            
        for dirname in train_path:
            train_t_gt = os.path.join(dirname, "transmission_layer")
            train_r_gt = os.path.join(dirname, "reflection_layer")
            train_b = os.path.join(dirname, "blended")

            r_list = set(os.listdir(train_r_gt)) if (is_ref_syn and os.path.exists(train_r_gt)) else set()

            if not os.path.exists(train_t_gt):
                print(f"Warning: directory '{train_t_gt}' does not exist!")
                continue

            n_before = len(transmission)
            for _, _, fnames in sorted(os.walk(train_t_gt)):
                for fname in sorted(fnames):
                    if is_ref_syn:
                        if fname not in r_list:
                            continue
                    if is_image_file(fname):
                        path_transmission = os.path.join(train_t_gt, fname)
                        transmission_img = cv2.imread(path_transmission)

                        if is_ref_syn:
                            path_reflection = os.path.join(train_r_gt, fname)
                            reflection_img = cv2.imread(path_reflection)
                            blended_img = None
                        else:
                            reflection_img = None
                            path_blended = os.path.join(train_b, fname)
                            blended_img = cv2.imread(path_blended)
    
                        blended.append(blended_img)
                        transmission.append(transmission_img)
                        reflection.append(reflection_img)
            print(f'   {dirname}: {len(transmission) - n_before} cặp')   # [NATURE]

        count = len(transmission)
        if not is_ref_syn and count == 0:
            raise RuntimeError(f"Không nạp được ảnh thật nào từ {train_path} (cần blended/ + transmission_layer/)")
        print(f"-> Successfully loaded {count} samples.")
        return blended, transmission, reflection
    
    def feat_loss(self, output_t, gt_t):
        feat_loss = 0
        conv_list = [2, 7, 12, 21, 30]
        sigma_list = [1 / 2.6, 1 / 4.8, 1 / 3.7, 1 / 5.6, 10 / 1.5]
        i = 0
        
        feat_out = output_t
        feat_gt = gt_t
        for index_ in range(31):
            feat_out = self.vgg_feature.features[index_](feat_out)
            feat_gt = self.vgg_feature.features[index_](feat_gt)
            if index_ in conv_list:
                feat_loss += self.l1_loss(feat_out, feat_gt) * sigma_list[i]
                i += 1
        return feat_loss
    
    def exclusion_loss(self, img_T, img_R, level=3): 
        grad_x_loss = []
        grad_y_loss = []
        for _ in range(level):
            grad_x_T, grad_y_T = self.compute_grad(img_T)
            grad_x_R, grad_y_R = self.compute_grad(img_R)

            alphax = 2.0 * torch.mean(torch.abs(grad_x_T)) / (torch.mean(torch.abs(grad_x_R)) + EPS)
            alphay = 2.0 * torch.mean(torch.abs(grad_y_T)) / (torch.mean(torch.abs(grad_y_R)) + EPS)
        
            gradx1_s = (torch.sigmoid(grad_x_T) * 2) - 1
            grady1_s = (torch.sigmoid(grad_y_T) * 2) - 1
            gradx2_s = (torch.sigmoid(grad_x_R * alphax) * 2) - 1
            grady2_s = (torch.sigmoid(grad_y_R * alphay) * 2) - 1
            
            grad_x_loss.append(torch.mean(torch.mul(gradx1_s.pow(2), gradx2_s.pow(2))) ** 0.25)
            grad_y_loss.append(torch.mean(torch.mul(grady1_s.pow(2), grady2_s.pow(2))) ** 0.25)
            
            img_T = F.interpolate(img_T, scale_factor=0.5, mode='bilinear', align_corners=False)
            img_R = F.interpolate(img_R, scale_factor=0.5, mode='bilinear', align_corners=False)
            
        loss_gradxy = torch.sum(sum(grad_x_loss) / 3) + torch.sum(sum(grad_y_loss) / 3)
        return loss_gradxy / 2
    
    def l1_loss(self, input_val, output_val):
        return torch.mean(torch.abs(input_val - output_val))
    
    # [v9s]: loss T tăng cường trong VÙNG PHẢN XẠ MẠNH (cùng định nghĩa vùng với eval: lowpass|I − T|)
    #   S(x) = clamp((G_σ * mean_c|I − T| − lo) / (hi − lo), 0, 1)   (mềm quanh ngưỡng eval 0.10)
    #   L_strong = Σ S·|T̂ − T| / (C · max(ΣS, nmin·H·W))   -> trung bình L1 trong vùng mạnh
    #   Dùng cho cả ảnh tổng hợp lẫn ảnh thật; S tính từ I và T (nhãn), không gradient.
    def _gauss_blur(self, x, sigma):
        r = max(1, int(round(3 * sigma)))
        key = (r, float(sigma), x.device)
        if getattr(self, '_gk_key', None) != key:
            t = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
            g = torch.exp(-t ** 2 / (2 * sigma ** 2)); g = g / g.sum()
            self._gk = (g.view(1, 1, 1, -1), g.view(1, 1, -1, 1)); self._gk_key = key
        gx, gy = self._gk
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='replicate'), gx)
        return F.conv2d(F.pad(x, (0, 0, r, r), mode='replicate'), gy)

    def strong_map(self, input_b, gt_t):
        with torch.no_grad():
            d = (input_b - gt_t).abs().mean(1, keepdim=True)
            d = self._gauss_blur(d, getattr(self.args, 'strong_sigma', 3.0))
            lo, hi = getattr(self.args, 'strong_lo', 0.06), getattr(self.args, 'strong_hi', 0.14)
            return torch.clamp((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    def strong_t_loss(self, output_t, gt_t, S):
        n = S.shape[-2] * S.shape[-1]
        den = output_t.size(1) * torch.clamp(S.sum(dim=(1, 2, 3)), min=getattr(self.args, 'strong_nmin', 0.05) * n)
        return ((S * (output_t - gt_t).abs()).sum(dim=(1, 2, 3)) / den).mean()

    def convert_L(self, img):
        img_L = (0.114 * img[0, 0:1, :, :] + 0.587 * img[0, 1:2, :, :] + 0.299 * img[0, 2:3, :, :]).unsqueeze(0)
        return img_L
    
    def compute_grad(self, img):
        gradx = img[:, :, 1:, :] - img[:, :, :-1, :]
        grady = img[:, :, :, 1:] - img[:, :, :, :-1]
        return gradx, grady
    
    def edge_loss(self, pred_r, gt_r):
        pred_dx, pred_dy = self.compute_grad(pred_r)
        gt_dx, gt_dy = self.compute_grad(gt_r)
        return self.l1_loss(pred_dx, gt_dx) + self.l1_loss(pred_dy, gt_dy)
    
    def weighted_transmission_l1(self, pred_t, gt_t, gt_r, lam=1.0, tau=0.3):
        with torch.no_grad():
            gray = 0.114 * gt_r[:, 0:1] + 0.587 * gt_r[:, 1:2] + 0.299 * gt_r[:, 2:3]
            weight = 1.0 + lam * torch.clamp(gray / tau, 0.0, 1.0)
        return (weight * (pred_t - gt_t).abs()).sum() / (weight.sum() * pred_t.size(1) + EPS)
    
    @staticmethod
    def _haar_details(img):
        _, _, h, w = img.shape
        img = F.pad(img, (0, w % 2, 0, h % 2), mode='replicate')
        a = img[..., 0::2, 0::2]
        b = img[..., 0::2, 1::2]
        c = img[..., 1::2, 0::2]
        d = img[..., 1::2, 1::2]
        return ((a + b - c - d) / 2, (a - b + c - d) / 2, (a - b - c + d) / 2)
    
    def wavelet_transmission_loss(self, pred_t, gt_t):
        return sum(F.l1_loss(a, b) for a, b in zip(self._haar_details(pred_t), self._haar_details(gt_t))) / 3.0
    
    def multiscale_transmission_loss(self, pred_t, gt_t):
        values = [F.l1_loss(pred_t, gt_t)]
        for factor in (2, 4):
            if min(pred_t.shape[-2:]) >= factor:
                values.append(F.l1_loss(F.avg_pool2d(pred_t, factor), F.avg_pool2d(gt_t, factor)))
        return sum(values) / len(values)
    
    def t_losses(self, output_t, gt_t, gt_r=None):
        out = {
            't_l1': self.l1_loss(output_t, gt_t),
            't_grad': self.edge_loss(output_t, gt_t),
            't_wavelet': self.wavelet_transmission_loss(output_t, gt_t),
            't_multiscale': self.multiscale_transmission_loss(output_t, gt_t),
        }
        if gt_r is not None:
            out['t_aware'] = self.weighted_transmission_l1(output_t, gt_t, gt_r,
                                                           lam=getattr(self.args, 'taware_lam', 1.0))
        out['monitor'] = (0.20 * out['t_l1'] + 0.05 * out['t_grad'] + 0.05 * out['t_wavelet'] + 0.10 * out['t_multiscale'])
        out['extra'] = out['monitor'] + (0.30 * out['t_aware'] if gt_r is not None else 0.0)
        return out
    
    def thr_loss(self, list_map, list_R, list_mask, list_mask_encoder, list_map_encoder):
        mask_loss = 0
        mask_encoder_loss = 0
        for i in range(4):
            mask_loss = mask_loss + self.l1_loss(list_map[i] * list_mask[i], list_map[i] * 1)
            mask_encoder_loss = mask_encoder_loss + \
                self.l1_loss(list_map_encoder[i] * list_mask_encoder[i], list_map_encoder[i] * 0)
        return mask_loss + mask_encoder_loss 
    
    def train_model(self):
        # [STAGE 1]: G_R lai CNN + Transformer (use_tb)
        use_tb = getattr(self.args, 'use_tb', False)
        # [v4]: nhánh tiên nghiệm ngữ nghĩa
        use_prior = getattr(self.args, 'use_prior', False)
        where = getattr(self.args, 'prior_where', 'gt')
        pkw = dict(prior_backbone=getattr(self.args, 'prior_backbone', 'maxvit'), prior_pretrained=True,
                   prior_weights=getattr(self.args, 'prior_weights', ''))
        prior_gr = use_prior and where in ('gr', 'both')
        prior_gt = use_prior and where in ('gt', 'both')
        self.gr_model = GR_Model(self.encoder, use_tb=use_tb,
                                 tb_blocks=getattr(self.args, 'tb_blocks', 1),
                                 use_prior=prior_gr, **pkw,
                                 use_rrm=getattr(self.args, 'use_rrm', False),
                                 rrm_g_max=getattr(self.args, 'rrm_g_max', 4.0),
                                 rrm_b_range=getattr(self.args, 'rrm_b_range', 0.05),
                                 use_rlh=getattr(self.args, 'use_rlh', False),
                                 rlh_lap=getattr(self.args, 'rlh_lap', False),
                                 rlh_out=2 if getattr(self.args, 'rlh_label', 'cur') == 'band2' else 1,
                                 use_strength=getattr(self.args, 'use_strength', False),
                                 strength_init=getattr(self.args, 'strength_init', 0.05),
                                 use_hfd=getattr(self.args, 'use_hfd', False),                  # [HF]
                                 hfd_sigma=getattr(self.args, 'hfd_sigma', 2.0),
                                 use_sem=getattr(self.args, 'use_sem', False),                  # [v13 B2]
                                 sem_weights=getattr(self.args, 'sem_weights', ''),
                                 use_dsc=getattr(self.args, 'use_dsc', False),   # [v13 B3]
                                 # [CODE CŨ GIỮ LẠI BẰNG #]: dsc_zm=getattr(self.args, 'dsc_zm', False)).to(self.device)
                                 dsc_zm=getattr(self.args, 'dsc_zm', False),
                                 sem_vertical=getattr(self.args, 'sem_vertical', True),   # [THÊM MỚI - v13b]
                                 sem_deep=getattr(self.args, 'sem_deep', False)).to(self.device)   # [THÊM MỚI - v13b] [v13 B2-noV]
        
        print(f">> [HF] nhanh chi tiet tan so cao G_R: {'BAT (sigma ' + str(getattr(self.args, 'hfd_sigma', 2.0)) + ')' if getattr(self.args, 'use_hfd', False) else 'TAT'}"
              f" | loss cao tan lambda = {getattr(self.args, 'hf_lam', 0.0)}")
        # [HF]: bo loc cao tan cho loss (dung chung sigma voi nhanh; co ca khi chi bat loss, khong bat nhanh)
        from models.hfd import GaussBlur
        self.hf_blur = GaussBlur(getattr(self.args, 'hfd_sigma', 2.0)).to(self.device)
        use_rlh = getattr(self.args, 'use_rlh', False)
        if use_rlh:
            print(f">> RLH v2: nhánh Laplacian = {getattr(self.args, 'rlh_lap', False)} | nhãn = {getattr(self.args, 'rlh_label', 'cur')}"
                  f" (norm {getattr(self.args, 'rlh_norm', 0.3)}, δ MaxRF {getattr(self.args, 'maxrf_delta', 0.02)})")
        print(f">> RLH (v8): {'BẬT - λ_loc = ' + str(getattr(self.args, 'rlh_lam', 0.1)) + ', loss trên ' + getattr(self.args, 'rlh_loss_on', 'all') if use_rlh else 'TẮT'}")
        use_rrm = getattr(self.args, 'use_rrm', False)
        rrm_stage = getattr(self.args, 'rrm_stage', 'A')
        print(f">> RRM-G: {('BẬT - giai đoạn ' + rrm_stage) if use_rrm else 'TẮT'}")
        print(f">> G_R Transformer: {'BẬT' if use_tb else 'TẮT (G_R gốc)'}")
        print(f">> Semantic prior: {('BẬT - ' + pkw['prior_backbone'] + ' -> ' + where) if use_prior else 'TẮT'}")
        use_sacm = getattr(self.args, 'use_sacm', True)
        sacm_version = getattr(self.args, 'sacm_version', 'v1')
        self.gt_model = GT_Model(self.encoder_I, self.encoder_R, use_sacm=use_sacm,
                                 sacm_version=sacm_version, use_prior=prior_gt, **pkw,
                                 use_gic=getattr(self.args, 'use_gic', False),
                                 gic_use_r=getattr(self.args, 'gic_use_r', True),
                                 gic_a_range=getattr(self.args, 'gic_a_range', 0.2),
                                 gic_b_range=getattr(self.args, 'gic_b_range', 0.1),
                                 use_loc=use_rlh,
                                 v9=getattr(self.args, 'v9', False),
                                 band_cfg=getattr(self.args, 'band_cfg', '3320'),
                                 band_gate=getattr(self.args, 'band_gate', True),
                                 use_trate=getattr(self.args, 'use_trate', False),   # [v9gT]
                                 use_rgain=getattr(self.args, 'use_rgain', False),
                                 rgain_ll_max=getattr(self.args, 'rgain_ll_max', 4.0),
                                 rgain_ll_min=getattr(self.args, 'rgain_ll_min', 0.25),
                                 use_strength=getattr(self.args, 'use_strength', False),
                                 strength_norm=getattr(self.args, 'strength_norm', 0.3),
                                 clean_gate=getattr(self.args, 'clean_gate', False),
                                 band_dc=getattr(self.args, 'band_dc', False),
                                 mgate=getattr(self.args, 'mgate', False),   # [v9gM]
                                 band_loc=(getattr(self.args, 'rlh_label', 'cur') == 'band2'),
                                 use_sem=getattr(self.args, 'use_sem', False),                  # [v13 B2]
                                 sem_weights=getattr(self.args, 'sem_weights', ''),
                                 use_dsc=getattr(self.args, 'use_dsc', False),   # [v13 B3]
                                 # [CODE CŨ GIỮ LẠI BẰNG #]: dsc_zm=getattr(self.args, 'dsc_zm', False)).to(self.device)
                                 # [CODE CŨ GIỮ LẠI BẰNG #]: dsc_mgate=getattr(self.args, 'dsc_mgate', False)).to(self.device)
                                 dsc_zm=getattr(self.args, 'dsc_zm', False),
                                 dsc_mgate=getattr(self.args, 'dsc_mgate', False),
                                 sem_vertical=getattr(self.args, 'sem_vertical', True),   # [THÊM MỚI - v13b]
                                 # [CODE CŨ GIỮ LẠI BẰNG #]: sem_deep=getattr(self.args, 'sem_deep', False)).to(self.device)   # [THÊM MỚI - v13b] [v13 B2-noV]
                                 sem_deep=getattr(self.args, 'sem_deep', False),   # [THÊM MỚI - v13b] [v13 B2-noV]
                                 sacm_sub_mode=getattr(self.args, 'sacm_sub_mode', 'mul'),     # [THÊM MỚI - ablation SACM]
                                 # [CODE CŨ GIỮ LẠI BẰNG #]: sacm_mask_mode=getattr(self.args, 'sacm_mask_mode', 'add')).to(self.device)   # [THÊM MỚI - ablation SACM]
                                 sacm_mask_mode=getattr(self.args, 'sacm_mask_mode', 'add'),     # [THÊM MỚI - ablation SACM]
                                 band_rag_mode=getattr(self.args, 'band_rag_mode', 'none')).to(self.device)   # [THÊM MỚI - band_rag]
        print(f">> [ablation SACM] nhánh F_R (sub_mode): {getattr(self.args, 'sacm_sub_mode', 'mul')} | nhánh mask_e (mask_mode): {getattr(self.args, 'sacm_mask_mode', 'add')}")   # [THÊM MỚI - ablation SACM]
        print(f">> [band_rag] chế độ phân dải khối RAG (upy2-upy4): {getattr(self.args, 'band_rag_mode', 'none')} (lr {getattr(self.args, 'band_rag_lr', 1e-4)})")   # [THÊM MỚI - band_rag]
        # [THÊM MỚI - v13b]: in cấu hình B2-deep và B2-noV
        print(f">> [v13 B2-deep] stage3 ConvNeXt (1/32 -> x5 + pyramid): {'BẬT' if getattr(self.args, 'sem_deep', False) else 'TẮT'}")
        print(f">> [v13 B2-noV] nhánh dọc (kéo ngữ nghĩa xuống 1/2, 1/1): {'BẬT' if getattr(self.args, 'sem_vertical', True) else 'TẮT'}")
        print(f">> [v13 B2] nhánh ngữ nghĩa ConvNeXt-T: {'BẬT (G_R hai chiều, G_T một chiều, lr ' + str(getattr(self.args, 'sem_lr', 1e-4)) + ')' if getattr(self.args, 'use_sem', False) else 'TẮT'}")
        # [CODE CŨ GIỮ LẠI BẰNG #]: print(f">> [v13 B3] đường tắt decoder sâu -> mịn: {'BẬT (G_R + G_T, lr ' + str(getattr(self.args, 'dsc_lr', 1e-4)) + ')' if getattr(self.args, 'use_dsc', False) else 'TẮT'}")
        print(f">> [v13 B3] đường tắt decoder sâu -> mịn: {'BẬT (G_R + G_T, zm=' + str(getattr(self.args, 'dsc_zm', False)) + ', mgate=' + str(getattr(self.args, 'dsc_mgate', False)) + ', lr ' + str(getattr(self.args, 'dsc_lr', 1e-4)) + ')' if getattr(self.args, 'use_dsc', False) else 'TẮT'}")
        print(f">> v10 RGain (biên độ R̂ theo dải): {('BẬT - LL3 x[' + str(getattr(self.args, 'rgain_ll_min', 0.25)) + ', ' + str(getattr(self.args, 'rgain_ll_max', 4.0)) + '], λ = ' + str(getattr(self.args, 'rgain_lam', 0.01))) if getattr(self.args, 'use_rgain', False) else 'TẮT'}")
        print(f">> v12 cổng sạch: {'BẬT (z·α, lr ' + str(getattr(self.args, 'gate_lr', 2e-3)) + ')' if getattr(self.gt_model, 'clean_gate', False) else 'TẮT'}")
        print(f">> v9gM (module chỉ chỉnh ở vùng M̂): {'BẬT' if getattr(self.gt_model, 'mgate', False) else 'TẮT'}")
        print(f">> v9gD (giữ DC dải LL): {'BẬT' if getattr(self.gt_model, 'band_dc', False) else 'TẮT'}")
        print(f">> v9gT (prompt tỉ lệ truyền): {'BẬT - λ_tr = ' + str(getattr(self.args, 'trate_lam', 1.0)) if getattr(self.gt_model, 'use_trate', False) else 'TẮT'}")
        print(f">> v9 (SACM theo dải): {'BẬT - band_cfg ' + self.gt_model.band_cfg + ' (upy4,upy3,upy2,upy1) | g_b: ' + str(self.gt_model.band_gate) if self.gt_model.v9 else 'TẮT'}")
        self.gt_model.bind_gr(self.gr_model)   # [v8]: G_T lấy M̂ từ G_R
        print(f">> v11 độ đậm S: G_R {'BẬT (S + FiLM z3, z2)' if getattr(self.gr_model, 'use_strength', False) else 'TẮT'} | "
              f"G_T {'BẬT (S̃·A_S trong BandSACM)' if getattr(self.gt_model, 'use_strength', False) else 'TẮT'}")
        if getattr(self.args, 'use_strength', False) and not (use_rlh and self.gt_model.v9):
            raise SystemExit('[v11] --use_strength cần --use_rlh True và --v9 True')
        if use_rlh and not self.gt_model.use_loc:
            print('>> [WARN v8] use_rlh=True nhưng G_T không dùng M̂ (cần --use_sacm True --sacm_version v2)')
        print(f">> GIC: {'BẬT' if getattr(self.args, 'use_gic', False) else 'TẮT'}")
        use_gic = getattr(self.args, 'use_gic', False)
        if use_rrm and rrm_stage != 'full' and getattr(self.args, 'freeze_epochs', 0) > 0:
            # [v6]: RRM tự quản lý việc đóng băng (giai đoạn A / B) -> tắt cơ chế freeze_epochs cũ
            print(">> [v6] use_rrm=True -> đặt freeze_epochs = 0 (đóng băng do --rrm_stage quyết định)")
            self.args.freeze_epochs = 0
        if not use_sacm and not use_tb and not use_prior and not use_gic and getattr(self.args, 'freeze_epochs', 0) > 0:
            print(">> [WARN] use_sacm=False -> không có module mới để train riêng, tự đặt freeze_epochs = 0")
            self.args.freeze_epochs = 0
        print(f">> SACM: {('BẬT - phiên bản ' + sacm_version) if use_sacm else 'TẮT (bản chỉ thêm loss)'}")
        self.discriminator = Discriminator().to(self.device)

        best_psnr = 24.8988
        best_real20 = -1.0   # [CHỌN CKPT THEO REAL20 - giống code gốc của tác giả]
        best_ssim = 0.8856

        self.early_stop_patience = getattr(self.args, 'patience', 4)
        self.early_stop_counter = 0

        # Ground truth benchmarks from author's pretrain.pth
        BASELINE = {
            'real20': (22.9472, 0.7930),
            'sir_wild': (25.5264, 0.8804),
            'sir_solid': (26.1478, 0.9025),
            'sir_postcard': (23.6661, 0.8792),
            'avg': (24.8988, 0.8856),
        }

        # 1. Warm-start / Fine-tune from Pretrained Weights
        if hasattr(self.args, 'pretrained_model') and self.args.pretrained_model and os.path.exists(self.args.pretrained_model):
            print(f"\n[FINE-TUNE WARM-START] Loading pretrained model: {self.args.pretrained_model}")
            pretrain_ckpt = torch.load(self.args.pretrained_model, map_location=self.device, weights_only=False)
            # ==================================================================
            # [CODE CŨ ĐƯỢC GIỮ LẠI BẰNG DẤU # - KHÔNG XOÁ]:
            # if 'GT_state' in pretrain_ckpt and 'GR_state' in pretrain_ckpt:
            #     self.gt_model.load_state_dict(pretrain_ckpt['GT_state'])
            #     self.gr_model.load_state_dict(pretrain_ckpt['GR_state'])
            #     print(">> Successfully loaded GT_state and GR_state from pretrain!")
            # elif 'state_dict_T' in pretrain_ckpt and 'state_dict_R' in pretrain_ckpt:
            #     self.gt_model.load_state_dict(pretrain_ckpt['state_dict_T'])
            #     self.gr_model.load_state_dict(pretrain_ckpt['state_dict_R'])
            #     print(">> Successfully loaded state_dict_T and state_dict_R from pretrain!")
            # ==================================================================

            # [CẢI TIẾN SACM]: Nạp strict=False cho GT_Model để giữ nguyên trọng số gốc
            # và giữ nguyên khởi tạo thông minh (Zero-init & Bias +3) của các nhánh SACM mới
            if 'GT_state' in pretrain_ckpt and 'GR_state' in pretrain_ckpt:
                missing_k, unexpected_k = self.gt_model.load_state_dict(pretrain_ckpt['GT_state'], strict=False)
                mk_r, _ = self.gr_model.load_state_dict(pretrain_ckpt['GR_state'], strict=False)  # [STAGE 1]
                print(f">> G_R: khoá mới khởi tạo (Transformer): {len(mk_r)}")
                print(f">> Loaded GT_state & GR_state (New SACM keys initialized: {len(missing_k)}, Unexpected: {len(unexpected_k)})")
            elif 'state_dict_T' in pretrain_ckpt and 'state_dict_R' in pretrain_ckpt:
                missing_k, unexpected_k = self.gt_model.load_state_dict(pretrain_ckpt['state_dict_T'], strict=False)
                mk_r, _ = self.gr_model.load_state_dict(pretrain_ckpt['state_dict_R'], strict=False)  # [STAGE 1]
                print(f">> G_R: khoá mới khởi tạo (Transformer): {len(mk_r)}")
                print(f">> Loaded state_dict_T & state_dict_R (New SACM keys initialized: {len(missing_k)}, Unexpected: {len(unexpected_k)})")
            del pretrain_ckpt

        # ======================================================================
        # [CODE CŨ ĐƯỢC GIỮ LẠI BẰNG DẤU # - KHÔNG XOÁ]:
        # param = list(self.gt_model.parameters()) + list(self.gr_model.parameters())
        # self.G_opt = torch.optim.Adam(param, lr=self.args.lr)
        # ======================================================================

        # [CẢI TIẾN SACM - DIFFERENTIAL LEARNING RATE]:
        # Tách 2 nhóm tốc độ học: khối pretrained giữ lr nhỏ (2e-5) tránh quên kiến thức gốc,
        # khối SACM mới dùng sacm_lr cao hơn (1e-4) để hội tụ nhanh trong 7-8 epoch trên Kaggle.
        sacm_lr = getattr(self.args, 'sacm_lr', 1e-4)
        # [v2]: nhóm riêng cho head_mask (3B dạng cộng logit) với lr cao hơn
        # [v4]: backbone tiên nghiệm ĐÓNG BĂNG -> không đưa vào optimizer; adapter thành nhóm 'prior'
        named = [(n, p) for n, p in self.gt_model.named_parameters() if 'prior.backbone' not in n
                 and not n.startswith('sem_bb.')]     # [v13]: backbone ConvNeXt đóng băng, không vào optimizer
        # [v13]: nhóm 'sem' (hợp nhất + adapter) và 'dsc' (đường tắt decoder), học từ đầu, KHÔNG bị freeze_epochs
        sem_params = [p for n, p in named if n.startswith('sem.')]
        dsc_params = [p for n, p in named if n.startswith('dsc.')]
        named = [(n, p) for n, p in named if not n.startswith(('sem.', 'dsc.'))]
        prior_params = [p for n, p in named if n.startswith('prior.')]
        named = [(n, p) for n, p in named if not n.startswith('prior.')]
        # [v5]: nhóm riêng cho GIC
        gic_params = [p for n, p in named if n.startswith('gic.')]
        named = [(n, p) for n, p in named if not n.startswith('gic.')]
        # [v10]: nhóm riêng cho RGain (học từ đầu, không bị freeze_epochs)
        rgain_params = [p for n, p in named if n.startswith('rgain.')]
        named = [(n, p) for n, p in named if not n.startswith('rgain.')]
        # [v9gT]: bộ ước lượng tỉ lệ truyền + prompt (học từ đầu, KHÔNG bị freeze_epochs)
        trate_params = [p for n, p in named if n.startswith('trate.')]
        named = [(n, p) for n, p in named if not n.startswith('trate.')]
        # [v12]: tham số cổng sạch thành nhóm riêng (vô hướng theo kênh -> cần lr cao để kịp học trong 6 epoch)
        gate_params = [p for n, p in named if n.endswith('sacm.gate_p')]
        named = [(n, p) for n, p in named if not n.endswith('sacm.gate_p')]
        # [THÊM MỚI - band_rag]: tách nhánh BandRAGBranch (Hướng A/B) thành nhóm LR riêng (học từ đầu, không bị freeze_epochs)
        band_rag_params = [p for n, p in named if 'band_rag.' in n]
        named = [(n, p) for n, p in named if 'band_rag.' not in n]
        sacm_mask_params = [p for n, p in named if 'sacm' in n and 'head_mask' in n]
        sacm_params = [p for n, p in named if 'sacm' in n and 'head_mask' not in n]
        base_gt_params = [p for n, p in named if 'sacm' not in n]
        # [STAGE 1]: tách tham số Transformer của G_R thành nhóm riêng (lr cao hơn, học từ đầu)
        named_r = [(n, p) for n, p in self.gr_model.named_parameters() if 'prior.backbone' not in n
                   and not n.startswith('sem_bb.')]   # [v13]
        sem_params += [p for n, p in named_r if n.startswith('sem.')]
        dsc_params += [p for n, p in named_r if n.startswith('dsc.')]
        named_r = [(n, p) for n, p in named_r if not n.startswith(('sem.', 'dsc.'))]
        prior_params += [p for n, p in named_r if n.startswith('prior.')]
        named_r = [(n, p) for n, p in named_r if not n.startswith('prior.')]
        # [v6]: tách RRM thành nhóm riêng
        rrm_params = [p for n, p in named_r if n.startswith('rrm.')]
        named_r = [(n, p) for n, p in named_r if not n.startswith('rrm.')]
        # [v8]: tách RLH thành nhóm riêng (học từ đầu, lr cao hơn, KHÔNG bị freeze_epochs)
        rlh_params = [p for n, p in named_r if n.startswith('rlh.')]
        named_r = [(n, p) for n, p in named_r if not n.startswith('rlh.')]
        # [v11]: Strength head + FiLM thành nhóm riêng (học từ đầu, KHÔNG bị freeze_epochs)
        strength_params = [p for n, p in named_r if n.startswith(('sh.', 'film'))]
        named_r = [(n, p) for n, p in named_r if not n.startswith(('sh.', 'film'))]
        # [HF]: nhanh cao tan thanh nhom rieng (hoc tu dau, KHONG bi freeze_epochs)
        hfd_params = [p for n, p in named_r if n.startswith('hfd.')]
        named_r = [(n, p) for n, p in named_r if not n.startswith('hfd.')]
        tb_params = [p for n, p in named_r if n.startswith('tb')]
        base_gr_params = [p for n, p in named_r if not n.startswith('tb')]
        # [CODE CŨ GIỮ LẠI BẰNG #]: groups = [{'params': base_gt_params + base_gr_params, 'lr': self.args.lr, 'name': 'base'}]
        frozen = []
        gr_trainable = use_rrm and (rrm_stage == 'full' or (rrm_stage == 'B' and not getattr(self.args, 'rrm_freeze_gr', True)))
        # [v6 - full]: quy trình giống v2 -> không đóng băng gì thêm; freeze_epochs gốc lo epoch đầu
        if use_rrm and not gr_trainable:
            # G_R đóng băng (giai đoạn A, và giai đoạn B mặc định): chỉ RRM học trên đường R̂ -> R̂'
            frozen += base_gr_params + tb_params
            base_gr_params, tb_params = [], []
            if rrm_stage == 'A':
                # Giai đoạn A: G_T (kể cả SACM, prior, GIC) cũng đóng băng -> mọi thay đổi do RRM
                frozen += base_gt_params + prior_params + gic_params + sacm_params + sacm_mask_params
                base_gt_params, prior_params, gic_params, sacm_params, sacm_mask_params = [], [], [], [], []
        for p in frozen:
            p.requires_grad_(False)
        groups = []
        if len(base_gt_params) + len(base_gr_params) > 0:
            groups.append({'params': base_gt_params + base_gr_params, 'lr': self.args.lr, 'name': 'base'})
        if len(rlh_params) > 0:
            groups.append({'params': rlh_params, 'lr': getattr(self.args, 'rlh_lr', 1e-4), 'name': 'rlh'})
        if len(gate_params) > 0:
            groups.append({'params': gate_params, 'lr': getattr(self.args, 'gate_lr', 2e-3), 'name': 'gate'})
        if len(strength_params) > 0:
            groups.append({'params': strength_params, 'lr': getattr(self.args, 'strength_lr', 1e-4), 'name': 'strength'})
        if len(sem_params) > 0:      # [v13 B2]
            groups.append({'params': sem_params, 'lr': getattr(self.args, 'sem_lr', 1e-4), 'name': 'sem'})
        if len(dsc_params) > 0:      # [v13 B3]
            groups.append({'params': dsc_params, 'lr': getattr(self.args, 'dsc_lr', 1e-4), 'name': 'dsc'})
        if len(hfd_params) > 0:
            groups.append({'params': hfd_params, 'lr': getattr(self.args, 'hfd_lr', 1e-4), 'name': 'hfd'})
        if len(rgain_params) > 0:
            groups.append({'params': rgain_params, 'lr': getattr(self.args, 'rgain_lr', 1e-4), 'name': 'rgain'})
        if len(trate_params) > 0:
            groups.append({'params': trate_params, 'lr': getattr(self.args, 'trate_lr', 1e-4), 'name': 'trate'})
        if len(rrm_params) > 0:
            groups.append({'params': rrm_params, 'lr': getattr(self.args, 'rrm_lr', 2e-4), 'name': 'rrm'})
        if len(tb_params) > 0:
            groups.append({'params': tb_params, 'lr': getattr(self.args, 'tb_lr', 1e-4), 'name': 'tb'})
        if len(prior_params) > 0:
            groups.append({'params': prior_params, 'lr': getattr(self.args, 'prior_lr', 1e-4), 'name': 'prior'})
        if len(gic_params) > 0:
            groups.append({'params': gic_params, 'lr': getattr(self.args, 'gic_lr', 1e-4), 'name': 'gic'})
        if len(sacm_params) > 0:
            groups.append({'params': sacm_params, 'lr': sacm_lr, 'name': 'sacm'})
        if len(sacm_mask_params) > 0:
            groups.append({'params': sacm_mask_params, 'lr': getattr(self.args, 'sacm_mask_lr', 1e-4),
                           'name': 'sacm_mask'})
        if len(band_rag_params) > 0:   # [THÊM MỚI - band_rag]
            groups.append({'params': band_rag_params, 'lr': getattr(self.args, 'band_rag_lr', 1e-4),
                           'name': 'band_rag'})
        # [THÊM MỚI - v13b] [v13 A - HAI GIAI ĐOẠN]: --train_only dsc -> chỉ các nhóm được liệt kê học, mọi nhóm khác đóng băng hẳn
        only = [x for x in getattr(self.args, 'train_only', '').replace(' ', '').split(',') if x]
        if only:
            keep = [g for g in groups if g['name'] in only]
            assert keep, f'[train_only] không có nhóm nào tên {only} (có: {[g["name"] for g in groups]})'
            for g in groups:
                if g['name'] not in only:
                    for p in g['params']:
                        p.requires_grad_(False)
            n_froz = sum(p.numel() for g in groups if g['name'] not in only for p in g['params'])
            groups = keep
            print(f">> [v13 A] train_only = {only}: đóng băng {n_froz/1e6:.2f}M tham số, chỉ học "
                  f"{sum(p.numel() for g in groups for p in g['params'])/1e6:.3f}M")
        if frozen:
            print(f">> [v6] Đóng băng: {sum(p.numel() for p in frozen)/1e6:.2f}M tham số")
        print(">> Param groups: " + " | ".join(
            f"{g['name']}: {sum(p.numel() for p in g['params'])/1e6:.3f}M" for g in groups))
        self.G_opt = torch.optim.Adam(groups, lr=self.args.lr)
        self.D_opt = torch.optim.Adam(self.discriminator.parameters(), lr=self.args.lr)
        # [THÊM MỚI - v13b] [v13 A]: giai đoạn 2 nạp luôn discriminator của checkpoint khởi tạo (B2), để loss đối kháng không bắt đầu từ D ngẫu nhiên
        if only and getattr(self.args, 'pretrained_model', '') and not self.args.resume_file:
            _ck = torch.load(self.args.pretrained_model, map_location=self.device, weights_only=False)
            if 'D_state' in _ck:
                self.discriminator.load_state_dict(_ck['D_state'])
                print('>> [v13 A] đã nạp D_state từ', self.args.pretrained_model)
            del _ck

        # 2. Resume from ongoing checkpoint if specified
        if self.args.resume_file:
            if os.path.isfile(self.args.resume_file):
                print(f"Loading resume checkpoint '{self.args.resume_file}'...")
                checkpoint = torch.load(self.args.resume_file, map_location=self.device, weights_only=False)  # [FIX] PyTorch >= 2.6
                
                self.start_epoch = checkpoint.get('epoch', 0)
                self.global_step = checkpoint.get('global_step', 0)
                
                # [CODE CŨ GIỮ LẠI BẰNG #]: self.gt_model.load_state_dict(checkpoint['GT_state'])
                self.gt_model.load_state_dict(checkpoint['GT_state'], strict=False)
                self.gr_model.load_state_dict(checkpoint['GR_state'], strict=False)
                
                if 'D_state' in checkpoint:
                    self.discriminator.load_state_dict(checkpoint['D_state'])
                if 'G_opt_state' in checkpoint and checkpoint['G_opt_state'] is not None:
                    self.G_opt.load_state_dict(checkpoint['G_opt_state'])
                if 'D_opt_state' in checkpoint and checkpoint['D_opt_state'] is not None:
                    self.D_opt.load_state_dict(checkpoint['D_opt_state'])
                    
                best_psnr = checkpoint.get('best_psnr', best_psnr)
                best_ssim = checkpoint.get('best_ssim', best_ssim)
                self.early_stop_counter = checkpoint.get('early_stop_counter', 0)
                best_real20 = checkpoint.get('best_real20', best_real20)
                
                del checkpoint
                print(f"Resumed successfully at Epoch {self.start_epoch}, Step {self.global_step}")
                print(f"Best observed PSNR: {best_psnr:.4f} dB | SSIM: {best_ssim:.4f}")
                print(f"Early stop counter: {self.early_stop_counter}/{self.early_stop_patience}")
            else:
                print(f"Error: No checkpoint found at '{self.args.resume_file}'")
                return 1

        torch.backends.cudnn.benchmark = True

        # Prepare datasets
        # [CODE CŨ GIỮ LẠI BẰNG #]: input_real_b, output_real_t, output_real_r = self.prepare_data([self.args.ref_real_dir], is_ref_syn=False)
        # [NATURE]: --ref_real_dir nhận nhiều thư mục, cách nhau bằng dấu phẩy (vd 'real,nature_train')
        real_dirs = [d.strip() for d in str(self.args.ref_real_dir).split(',') if d.strip()]
        input_real_b, output_real_t, output_real_r = self.prepare_data(real_dirs, is_ref_syn=False)
        input_syn_b, output_syn_t, output_syn_r = self.prepare_data([self.args.ref_syn_dir], is_ref_syn=True)
     
        syn_mode = getattr(self.args, 'syn_mode', 'original')
        train_refreal_dataset = MyDataset(input_real_b, output_real_t, output_real_r, is_ref_syn=False)
        # [CODE CŨ GIỮ LẠI BẰNG #]: train_refsyn_dataset = MyDataset(input_syn_b, output_syn_t, output_syn_r, is_ref_syn=True, syn_mode=syn_mode)
        train_refsyn_dataset = MyDataset(input_syn_b, output_syn_t, output_syn_r, is_ref_syn=True, syn_mode=syn_mode,
                                         local_bg=getattr(self.args, 'local_bg', 0.0),
                                         local_prob=getattr(self.args, 'local_prob', 0.5),
                                         glass_atten=getattr(self.args, 'glass_atten', False),   # [v7]
                                         syn_cfg=parse_syn_cfg(getattr(self.args, 'syn_cfg', '')))  # [v12]

        # [CODE CŨ GIỮ LẠI]: FusionDataset([...], [0.7, 0.3])
        real_ratio = getattr(self.args, 'real_ratio', 0.3)
        print(f">> Tỉ lệ lấy mẫu: synthetic {1 - real_ratio:.2f} | real {real_ratio:.2f}")
        train_fusion_dataset = FusionDataset(
            [train_refsyn_dataset, train_refreal_dataset],
            [1 - real_ratio, real_ratio],
            samples_per_epoch=getattr(self.args, 'samples_per_epoch', None),
        )
        train_dataloader_fusion = torch.utils.data.DataLoader(
            train_fusion_dataset, 
            batch_size=self.args.batch_size, 
            shuffle=False, 
            num_workers=self.args.load_workers,
            pin_memory=True
        )

        metrics_csv_path = './checkpoint/training_metrics.csv'
        os.makedirs('./checkpoint', exist_ok=True)  # [FIX v7]: thư mục làm việc mới chưa có checkpoint/
        if not os.path.exists(metrics_csv_path):
            with open(metrics_csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'epoch', 'g_loss', 'd_loss', 'extra_loss',
                    'real20_psnr', 'real20_ssim',
                    'wild_psnr', 'wild_ssim',
                    'solid_psnr', 'solid_ssim',
                    'postcard_psnr', 'postcard_ssim',
                    'avg_psnr', 'avg_ssim',
                    'best_psnr', 'best_ssim',
                    'early_stop_counter', 'time_sec'
                ])

        # [KAGGLE SAFE STOP]: Tự động phát hiện Kaggle để bật giới hạn an toàn (mặc định 11.0h < trần 12h)
        max_hours = getattr(self.args, 'max_hours', -1.0)
        if max_hours < 0:
            max_hours = 11.0 if os.path.exists('/kaggle/working') else 0.0
        max_seconds = max_hours * 3600.0 if max_hours > 0 else None
        epoch_total_times = []

        print("\n" + "=" * 65)
        print("STARTING TRAINING / FINE-TUNING LOOP")
        print(f"Epochs           : {self.start_epoch} -> {self.args.num_epochs}")
        print(f"Batch size       : {self.args.batch_size} | LR: {self.args.lr} | SACM LR: {sacm_lr}")
        print(f"Custom losses    : {getattr(self.args, 'use_custom_losses', True)}")
        print(f"Early Stopping   : Patience = {self.early_stop_patience} epochs")
        print(f"Time Budget Guard: {f'{max_hours:.1f}h (Kaggle Safe Stop)' if max_seconds else 'Unlimited'}")
        print(f"Baseline to beat : PSNR >= {best_psnr:.4f} dB | SSIM >= {best_ssim:.4f}")
        print("=" * 65 + "\n")

        # Training loop
        for epoch in range(self.start_epoch, self.args.num_epochs):
            t_start = time.time()
            G_loss_avg, D_loss_avg, Extra_loss_avg = self.train_epoch(train_dataloader_fusion, epoch)
            duration = time.time() - t_start

            val_psnr = None
            val_ssim = None
            test_details = {}

            # Periodic validation and checkpoint saving
            is_eval_epoch = ((epoch + 1) % self.args.save_model_freq == 0) or (epoch + 1 == self.args.num_epochs)
            if is_eval_epoch:
                print(f"\n--- Running Evaluation on All Testsets (Epoch {epoch + 1}/{self.args.num_epochs}) ---", flush=True)
                try:
                    val_res = test_state(self.gt_model.state_dict(), self.gr_model.state_dict(), quiet=False)
                    if len(val_res) == 3:
                        val_psnr, val_ssim, test_details = val_res
                    else:
                        val_psnr, val_ssim = val_res
                except Exception as e:
                    print(f"Validation error: {e}", flush=True)
                    val_psnr, val_ssim = 0.0, 0.0

                # Print clean, formatted breakdown of all testsets vs baseline
                print("\n" + "=" * 74)
                print(f"EPOCH [{epoch + 1}/{self.args.num_epochs}] TESTSET RESULTS (vs Author's Baseline Benchmark)")
                print("=" * 74)
                testset_mapping = [
                    ('Real20 (20 images)', 'real20'),
                    ('SIR-Wild (55 images)', 'sir_wild'),
                    ('SIR-Solid (200 images)', 'sir_solid'),
                    ('SIR-Postcard (199 images)', 'sir_postcard')
                ]
                for disp_name, key in testset_mapping:
                    if key in test_details:
                        cur_p = test_details[key]['psnr']
                        cur_s = test_details[key]['ssim']
                        base_p, base_s = BASELINE.get(key, (0, 0))
                        diff_p = cur_p - base_p
                        diff_s = cur_s - base_s
                        print(f"  * {disp_name:<25}: PSNR = {cur_p:7.4f} dB ({diff_p:+6.4f}) | SSIM = {cur_s:.4f} ({diff_s:+6.4f})")

                diff_avg_p = val_psnr - BASELINE['avg'][0]
                diff_avg_s = val_ssim - BASELINE['avg'][1]
                print("-" * 74)
                print(f">> AVERAGE (474 images with GT): PSNR = {val_psnr:7.4f} dB ({diff_avg_p:+6.4f}) | SSIM = {val_ssim:.4f} ({diff_avg_s:+6.4f})")
                print("=" * 74)

                # Early Stopping & Best Checkpoint Checking
                improved = False
                if val_psnr > best_psnr:
                    best_psnr = val_psnr
                    improved = True
                    best_state = {
                        'epoch': epoch + 1,
                        'global_step': self.global_step,
                        'GT_state': self.gt_model.state_dict(),
                        'GR_state': self.gr_model.state_dict(),
                        'best_psnr': float(best_psnr),
                        'best_ssim': float(best_ssim),
                    }
                    save_checkpoint(best_state, './checkpoint/best_psnr.pth')
                    print(f">> [NEW RECORD] PSNR peak: {best_psnr:.4f} dB -> Saved 'best_psnr.pth'!")

                if val_ssim > best_ssim:
                    best_ssim = val_ssim
                    improved = True
                    best_state = {
                        'epoch': epoch + 1,
                        'global_step': self.global_step,
                        'GT_state': self.gt_model.state_dict(),
                        'GR_state': self.gr_model.state_dict(),
                        'best_psnr': float(best_psnr),
                        'best_ssim': float(best_ssim),
                    }
                    save_checkpoint(best_state, './checkpoint/best_ssim.pth')
                    print(f">> [NEW RECORD] SSIM peak: {best_ssim:.4f} -> Saved 'best_ssim.pth'!")

                if improved:
                    self.early_stop_counter = 0
                    print(f">> [EarlyStopping] Reset counter to 0/{self.early_stop_patience} (Current best: PSNR={best_psnr:.4f} dB, SSIM={best_ssim:.4f})")
                else:
                    self.early_stop_counter += 1
                    print(f">> [EarlyStopping Monitor] No improvement: {self.early_stop_counter}/{self.early_stop_patience} (Current best: PSNR={best_psnr:.4f} dB, SSIM={best_ssim:.4f})")

                # Periodic snapshot
                # [CHỌN CKPT THEO REAL20]: lưu best_real20.pth (giao thức của code gốc RAGNet;
                # Real45 không có GT nên không dùng để chọn được, chỉ xuất ảnh để so sánh bằng mắt)
                r20_now = test_details.get('real20', {}).get('psnr')
                if r20_now is not None and r20_now > best_real20:
                    best_real20 = float(r20_now)
                    save_checkpoint({
                        'epoch': epoch + 1,
                        'global_step': self.global_step,
                        'GT_state': self.gt_model.state_dict(),
                        'GR_state': self.gr_model.state_dict(),
                        'best_real20': best_real20,
                    }, './checkpoint/best_real20.pth')
                    print(f">> [REAL20 BEST] Real20 PSNR = {best_real20:.4f} dB (epoch {epoch + 1}) -> Saved 'best_real20.pth'")

                periodic_snapshot = {
                    'epoch': epoch + 1,
                    'global_step': self.global_step,
                    'GT_state': self.gt_model.state_dict(),
                    'GR_state': self.gr_model.state_dict(),
                }
                save_checkpoint(periodic_snapshot, f'./checkpoint/epoch_{epoch + 1:03d}.pth')

            # Always save latest checkpoint for resume safety
            latest_state = {
                'epoch': epoch + 1,
                'global_step': self.global_step,
                'GT_state': self.gt_model.state_dict(),
                'GR_state': self.gr_model.state_dict(),
                'D_state': self.discriminator.state_dict(),
                'G_opt_state': self.G_opt.state_dict(),
                'D_opt_state': self.D_opt.state_dict(),
                'best_psnr': float(best_psnr),
                'best_ssim': float(best_ssim),
                'early_stop_counter': self.early_stop_counter,
                'best_real20': float(best_real20),
            }
            save_checkpoint(latest_state, './checkpoint/latest.pth')

            # Log metrics to CSV
            r20 = test_details.get('real20', {})
            wild = test_details.get('sir_wild', {})
            solid = test_details.get('sir_solid', {})
            post = test_details.get('sir_postcard', {})

            with open(metrics_csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch + 1,
                    f"{G_loss_avg:.6f}",
                    f"{D_loss_avg:.6f}",
                    f"{Extra_loss_avg:.6f}",
                    f"{r20.get('psnr', ''):.4f}" if r20 else "",
                    f"{r20.get('ssim', ''):.4f}" if r20 else "",
                    f"{wild.get('psnr', ''):.4f}" if wild else "",
                    f"{wild.get('ssim', ''):.4f}" if wild else "",
                    f"{solid.get('psnr', ''):.4f}" if solid else "",
                    f"{solid.get('ssim', ''):.4f}" if solid else "",
                    f"{post.get('psnr', ''):.4f}" if post else "",
                    f"{post.get('ssim', ''):.4f}" if post else "",
                    f"{val_psnr:.4f}" if val_psnr is not None else "",
                    f"{val_ssim:.4f}" if val_ssim is not None else "",
                    f"{best_psnr:.4f}",
                    f"{best_ssim:.4f}",
                    self.early_stop_counter,
                    f"{duration:.1f}"
                ])

            # Auto-generate Dashboard Plot
            if plot_training_metrics is not None:
                try:
                    dashboard_file = plot_training_metrics(metrics_csv_path, './checkpoint')
                    if dashboard_file:
                        print(f">> [PLOTS] Dashboard updated: {dashboard_file}")
                except Exception as p_err:
                    print(f">> [PLOTS WARNING] Could not render plots: {p_err}")

            epoch_total_time = time.time() - t_start
            epoch_total_times.append(epoch_total_time)
            print(f"Epoch [{epoch + 1}/{self.args.num_epochs}] completed in {duration:.1f}s (Total incl. eval: {epoch_total_time:.1f}s) | G_loss: {G_loss_avg:.4f} | D_loss: {D_loss_avg:.4f}")

            # Check Early Stopping Trigger
            if is_eval_epoch and self.early_stop_counter >= self.early_stop_patience:
                print("\n" + "=" * 74)
                print(f"[EARLY STOPPING TRIGGERED]")
                print(f"Model did not improve for {self.early_stop_patience} consecutive evaluation cycles.")
                print(f"Stopped early at Epoch {epoch + 1} to prevent overfitting and save GPU compute!")
                print(f"Best model achieved: PSNR = {best_psnr:.4f} dB | SSIM = {best_ssim:.4f}")
                print(f"Best checkpoint saved at: ./checkpoint/best_psnr.pth")
                print("=" * 74 + "\n")
                break

            # [KAGGLE SAFE STOP]: Dự đoán thời gian epoch tiếp theo để dừng an toàn trước trần 12h
            if max_seconds is not None and (epoch + 1 < self.args.num_epochs):
                elapsed_sec = time.time() - self.session_start_time
                est_next_sec = sum(epoch_total_times) / len(epoch_total_times)
                safety_buffer_sec = 300.0  # Dư ra 5 phút cho Kaggle lưu Output sạch sẽ
                if elapsed_sec + est_next_sec + safety_buffer_sec >= max_seconds:
                    print("\n" + "=" * 74)
                    print("[KAGGLE SAFE TIME-BUDGET STOP]")
                    print(f"Elapsed session time : {elapsed_sec / 3600:.2f}h / {max_hours:.2f}h limit")
                    print(f"Estimated next epoch : {est_next_sec / 3600:.2f}h (would risk Kaggle 12h timeout!)")
                    print(f"Stopped gracefully after Epoch {epoch + 1}. All checkpoints & dashboard saved cleanly!")
                    print("To continue in next session: python train.py --resume_file ./checkpoint/latest.pth")
                    print("=" * 74 + "\n")
                    break

    def train_epoch(self, train_dataloader_fusion, epoch):
        self.gt_model.train()
        self.discriminator.train()
        self.gr_model.train()                             
        
        G_loss_sum = 0
        D_loss_sum = 0
        Extra_loss_sum = 0
        d_updates = 0

        self.steps_per_epoch = len(train_dataloader_fusion)
        use_custom = getattr(self.args, 'use_custom_losses', True)

        # [OPT - FREEZE]: đóng băng thật sự mạng gốc (GT gốc + GR) trong freeze_epochs đầu.
        # Không tính gradient -> tiết kiệm bộ nhớ, Adam không tích luỹ moment, clip chỉ còn SACM.
        # Gradient vẫn lan qua các lớp đóng băng để tới SACM (autograd đi theo activation).
        freeze_ep = getattr(self.args, 'freeze_epochs', 1)
        freeze_now = epoch < freeze_ep
        # [CODE CŨ GIỮ LẠI BẰNG #]: for p in self.G_opt.param_groups[0]['params']:
        for grp in self.G_opt.param_groups:
            if grp.get('name') != 'base':
                continue
            for p in grp['params']:
                p.requires_grad_(not freeze_now)
        n_train = sum(p.numel() for g in self.G_opt.param_groups for p in g['params'] if p.requires_grad)
        print(f"[Epoch {epoch+1}] Freeze pretrained: {freeze_now} | Trainable params: {n_train/1e6:.2f}M")
        
        for index_, (input_b, gt_t, gt_r, is_ref_syn) in enumerate(train_dataloader_fusion):
            input_b = input_b.to(self.device, non_blocking=True)
            gt_t = gt_t.to(self.device, non_blocking=True)
            gt_r = gt_r.to(self.device, non_blocking=True)
            
            gray_r = self.convert_L(gt_r)
            map_thr = torch.zeros_like(gray_r)
            map_thr[gray_r < 0.01] = 1.0
            
            map_encoder = torch.zeros_like(gray_r)
            map_encoder[gray_r > 0.3] = 1.0
           
            # 1. Update Discriminator every 2 iterations
            if index_ % 2 == 0:
                self.D_opt.zero_grad()
                with torch.no_grad():
                    pretrained_R = self.gr_model(input_b)
                    output_t, *_ = self.gt_model(input_b, pretrained_R, map_thr, map_encoder)
                    
                score_fake = self.discriminator(input_b, output_t)
                score_real = self.discriminator(input_b, gt_t)
                # [CODE CŨ GIỮ LẠI]: D_loss = 0.5 * torch.mean(-(torch.log(score_real + EPS) + torch.log(1 - score_fake + EPS)))
                # [OPT]: One-sided label smoothing cho nhãn thật (D mới khởi tạo, tránh quá tự tin)
                ls = getattr(self.args, 'd_label_smooth', 0.9)
                D_loss = 0.5 * torch.mean(-(ls * torch.log(score_real + EPS)
                                            + (1 - ls) * torch.log(1 - score_real + EPS)
                                            + torch.log(1 - score_fake + EPS)))
                D_loss_sum += D_loss.item()
                d_updates += 1
                D_loss.backward()
                self.D_opt.step()
                
                if index_ % self.args.print_freq == 0:
                    print(f"Epoch [{epoch+1}] Step [{index_}/{self.steps_per_epoch}]  D_loss: {D_loss.item():.4f}")
            
            # 2. Update Generator (GT + GR)
            pretrained_R = self.gr_model(input_b)
            output_t, list_map, list_R, list_mask, list_mask_encoder, list_map_encoder = \
                self.gt_model(input_b, pretrained_R, map_thr, map_encoder)
            
            score_fake = self.discriminator(input_b, output_t)
            self.G_opt.zero_grad(set_to_none=True)
            
            F_loss = self.feat_loss(output_t, gt_t)
            A_loss = torch.mean(-torch.log(score_fake + EPS))
            E_loss = self.exclusion_loss(output_t, pretrained_R, level=3)
            
            extra_t_loss = 0.0
            if use_custom:
                tl = self.t_losses(output_t, gt_t, gt_r=gt_r if is_ref_syn else None)
                extra_t_loss = tl['extra']
                Extra_loss_sum += float(extra_t_loss.item())
        
            # [v9s]: loss T trong vùng mạnh (cả syn lẫn real)
            strong_lam = getattr(self.args, 'strong_lam', 0.0)
            if strong_lam > 0:
                S_map = self.strong_map(input_b, gt_t)
                l_strong = self.strong_t_loss(output_t, gt_t, S_map)
                extra_t_loss = extra_t_loss + strong_lam * l_strong
                if index_ % self.args.print_freq == 0:
                    print(f"   [Strong {'syn' if bool(is_ref_syn) else 'real'}] S mean = {S_map.mean().item():.3f}"
                          f" | S>0.5 = {(S_map > 0.5).float().mean().item():.3f} | L_strong = {l_strong.item():.4f}"
                          f" (x λ = {strong_lam * l_strong.item():.4f}) | L1 toàn ảnh = {self.l1_loss(output_t, gt_t).item():.4f}")

            # [v6]: loss của RRM (L_g + L_R) trên mọi mẫu (cần I và T, có ở cả ảnh tổng hợp lẫn ảnh thật)
            rrm_loss = 0.0
            rrm_mod = getattr(self.gr_model, 'rrm', None) if getattr(self.gr_model, 'use_rrm', False) else None
            use_rrm_loss = rrm_mod is not None and (getattr(self.args, 'rrm_loss_on', 'all') == 'all' or bool(is_ref_syn))
            if rrm_mod is not None:
                l_g, l_r = rrm_losses(rrm_mod, input_b, gt_t, pretrained_R)
                if not use_rrm_loss:
                    l_g, l_r = l_g.detach() * 0.0, l_r.detach() * 0.0
                rrm_loss = getattr(self.args, 'rrm_lam_g', 0.5) * l_g + getattr(self.args, 'rrm_lam_r', 0.1) * l_r
                # loss R gốc của G_R tính trên R̂ thô (G_R đóng băng -> chỉ để giữ nguyên công thức),
                # RRM chỉ được dạy bằng L_g, L_R và các loss của T (đúng điều kiện oracle)
                r_for_loss = rrm_mod.last_raw
            else:
                r_for_loss = pretrained_R

            # [v8]: loss vị trí của RLH (ảnh tổng hợp: nhãn từ gt_r; ảnh thật: nhãn từ I - â·T)
            loc_term = 0.0
            if getattr(self.gr_model, 'use_rlh', False):
                syn_now = bool(is_ref_syn)
                lbl = loc_label(input_b, gt_t, gt_r if syn_now else None,
                                lo=getattr(self.args, 'rlh_lo', 0.02), hi=getattr(self.args, 'rlh_hi', 0.10),
                                mode=getattr(self.args, 'rlh_label', 'cur'), norm=getattr(self.args, 'rlh_norm', 0.3),
                                delta=getattr(self.args, 'maxrf_delta', 0.02))      # [RLH v2]
                l_loc = loc_loss(self.gr_model.last_loc_logit, lbl)
                on = getattr(self.args, 'rlh_loss_on', 'all')
                if on == 'all' or (on == 'real') != syn_now:
                    loc_term = getattr(self.args, 'rlh_lam', 0.1) * l_loc
            # [v11]: loss độ đậm L_S = L1(S, S*) trên cả syn lẫn real
            if getattr(self.gr_model, 'use_strength', False):
                S_hat = self.gr_model.last_S
                S_lbl = strength_label(input_b, gt_t, gt_r if bool(is_ref_syn) else None, size=S_hat.shape[-2:])
                l_S = strength_loss(S_hat, S_lbl, mode=getattr(self.args, 'strength_loss', 'l1'))
                loc_term = loc_term + getattr(self.args, 'strength_lam', 1.0) * l_S
                if index_ % self.args.print_freq == 0:
                    with torch.no_grad():
                        sc = torch.corrcoef(torch.stack([S_hat.flatten(), S_lbl.flatten()]))[0, 1].item()
                    f3 = self.gr_model.film3.stats or (0, 0); f2 = self.gr_model.film2.stats or (0, 0)
                    with torch.no_grad():   # [v11b]: S so với S* trong vùng có phản xạ / vùng sạch
                        pm = S_lbl >= 0.05
                        sp = f"{S_hat[pm].mean().item():.3f}/{S_lbl[pm].mean().item():.3f}" if pm.any() else "-"
                        sn = f"{S_hat[~pm].mean().item():.3f}/{S_lbl[~pm].mean().item():.3f}" if (~pm).any() else "-"
                    print(f"   [S vùng] có phản xạ S/S* = {sp} | sạch S/S* = {sn}")
                    print(f"   [S {'syn' if bool(is_ref_syn) else 'real'}] L_S = {l_S.item():.4f} | S mean/max = "
                          f"{S_hat.mean().item():.3f}/{S_hat.max().item():.3f} | S* mean/max = {S_lbl.mean().item():.3f}/"
                          f"{S_lbl.max().item():.3f} | corr = {sc:+.2f} | FiLM |γ|,|β| z3 {f3[0]:.3f},{f3[1]:.3f} z2 {f2[0]:.3f},{f2[1]:.3f}")
            # [v10]: ràng buộc nhẹ λ·mean|log s| của RGain
            rg_mod = getattr(self.gt_model, 'rgain', None) if getattr(self.gt_model, 'use_rgain', False) else None
            rg_term = getattr(self.args, 'rgain_lam', 0.01) * rgain_reg(rg_mod) if rg_mod is not None else 0.0
            loc_term = loc_term + rg_term
            # [v9gT]: loss nhãn tỉ lệ truyền (I ≈ a·T + b) cho bộ ước lượng, trên mọi mẫu
            if getattr(self.gt_model, 'use_trate', False) and self.gt_model.trate.last_params is not None:
                tr_pred = self.gt_model.trate.last_params
                tr_lbl = tr_label(input_b, gt_t)
                l_tr = tr_loss(tr_pred, tr_lbl)
                loc_term = loc_term + getattr(self.args, 'trate_lam', 1.0) * l_tr
                if index_ % self.args.print_freq == 0:
                    gs = self.gt_model.trate.stats or (0, 0)
                    print(f"   [TRate {'syn' if bool(is_ref_syn) else 'real'}] L_tr = {l_tr.item():.4f} | "
                          f"a/a* = {tr_pred[:, :3].mean().item():.3f}/{tr_lbl[:, :3].mean().item():.3f} | "
                          f"b/b* = {tr_pred[:, 3:].mean().item():+.3f}/{tr_lbl[:, 3:].mean().item():+.3f} | "
                          f"prompt |γ|,|β| = {gs[0]:.4f},{gs[1]:.4f}")
            if is_ref_syn:
                Thr_loss = self.thr_loss(list_map, list_R, list_mask, list_mask_encoder, list_map_encoder)
                # [CODE CŨ GIỮ LẠI BẰNG #]: F_loss = F_loss + self.feat_loss(pretrained_R, gt_r)
                # [CODE CŨ GIỮ LẠI BẰNG #]: R_loss = self.l1_loss(pretrained_R, gt_r)
                if rrm_mod is not None and any(p.requires_grad for p in self.gr_model.encoder.parameters()):
                    # [v6 - giai đoạn B, G_R mở]: loss R gốc của paper dạy G_R trên R̂ thô
                    F_loss = F_loss + self.feat_loss(r_for_loss, gt_r)
                    R_loss = self.l1_loss(r_for_loss, gt_r)
                elif rrm_mod is not None:
                    R_loss = self.l1_loss(r_for_loss, gt_r).detach()     # G_R đóng băng: chỉ theo dõi
                else:
                    F_loss = F_loss + self.feat_loss(pretrained_R, gt_r)
                    R_loss = self.l1_loss(pretrained_R, gt_r)
                # [HF]: loss tren phan cao tan cua R_hat (chi nhanh syn, noi co gt_r)
                hf_lam = getattr(self.args, 'hf_lam', 0.0)
                if hf_lam > 0:
                    hf_loss = hf_lam * self.l1_loss(pretrained_R - self.hf_blur(pretrained_R), gt_r - self.hf_blur(gt_r))
                    R_loss = R_loss + hf_loss
                
                G_loss = 0.2 * F_loss + E_loss + R_loss + 0.01 * A_loss + Thr_loss + extra_t_loss + rrm_loss + loc_term
                if hf_lam > 0 and index_ % self.args.print_freq == 0:
                    d_hf = getattr(self.gr_model, 'last_hf', None)
                    print(f"   [HF] L_hf = {hf_loss.item():.5f}" + (f" | |d| tb = {d_hf.abs().mean().item():.5f}" if d_hf is not None else ""))
                if index_ % self.args.print_freq == 0:
                    extra_str = f", Extra: {extra_t_loss.item():.4f}" if use_custom else ""
                    print(f"Epoch [{epoch+1}] Step [{index_}/{self.steps_per_epoch}] (Syn) G_loss: {G_loss.item():.4f} "
                          f"[A: {0.01*A_loss.item():.4f}, F: {0.2*F_loss.item():.4f}, E: {E_loss.item():.4f}{extra_str}]")
            else: 
                G_loss = 0.2 * F_loss + 0.01 * A_loss + E_loss + extra_t_loss + rrm_loss + loc_term
                if index_ % self.args.print_freq == 0:
                    extra_str = f", Extra: {extra_t_loss.item():.4f}" if use_custom else ""
                    print(f"Epoch [{epoch+1}] Step [{index_}/{self.steps_per_epoch}] (Real) G_loss: {G_loss.item():.4f} "
                          f"[A: {0.01*A_loss.item():.4f}, F: {0.2*F_loss.item():.4f}, E: {E_loss.item():.4f}{extra_str}]")
                
            # [OPT - LOG]: thống kê alpha / conf của SACM ở 4 tầng
            if index_ % self.args.print_freq == 0:
                for k, blk in enumerate([self.gt_model.upy1, self.gt_model.upy2,
                                         self.gt_model.upy3, self.gt_model.upy4], 1):
                    if hasattr(blk, 'sacm') and hasattr(blk.sacm, 'stats'):
                        a_min, a_mean, c_min, c_mean = blk.sacm.stats
                        n2 = getattr(blk.sacm, 'stats_names', ('alpha', 'conf'))[1]
                        print(f"   [SACM L{k}] alpha min/mean = {a_min:.3f}/{a_mean:.3f} | {n2} min/mean = {c_min:.3f}/{c_mean:.3f}")
                        sb = getattr(blk.sacm, 'stats_band', None)   # [v9]: (α mean, g mean) theo dải thấp -> cao
                        if sb:
                            print('        dải (α/g): ' + ' | '.join(f'{a:.3f}/{g:.3f}' for a, g in sb))
                        sdc = getattr(blk.sacm, 'stats_dc', None)    # [v9gD]: độ dời DC tương đối mà α, g muốn tạo (bị ép về 0)
                        if sdc is not None:
                            print(f'        [DC] độ dời DC dải LL bị chặn = {sdc:.3f}')
                        sg = getattr(blk.sacm, 'stats_gate', None)   # [v12]: z vùng sạch / phản xạ theo dải, c = logit nền
                        if sg:
                            cc = getattr(blk.sacm, 'stats_gate_c', ())
                            print('        cổng z (sạch/phản xạ): ' + ' | '.join(f'{a:.3f}/{b:.3f}' for a, b in sg)
                                  + '  | c = ' + ', '.join(f'{c:+.2f}' for c in cc))

                # [STAGE 1 - LOG]: |gamma| của khối Transformer (gamma > 0 nghĩa là G_R đang dùng ngữ cảnh toàn cục)
                for nm in ('tb4', 'tb5'):
                    blk = getattr(self.gr_model, nm, None)
                    if blk is not None and hasattr(blk, 'stats'):
                        print(f"   [G_R {nm}] |gamma| mean/max = {blk.stats[0]:.4f}/{blk.stats[1]:.4f}")
                # [v13 - LOG]: độ lớn trung bình phần cộng vào của từng khối mới (0 lúc đầu, tăng nếu được dùng)
                for tag, mdl in (('G_R', self.gr_model), ('G_T', self.gt_model)):
                    for nm in ('sem', 'dsc'):
                        blk = getattr(mdl, nm, None) if getattr(mdl, 'use_' + nm, False) else None
                        if blk is not None:
                            print(f"   [{tag} {nm}] |add| " + ' | '.join(f'{k} {v:.2e}' for k, v in blk.stats().items()))
                # [v4 - LOG]: độ lớn trung bình phần tiên nghiệm được cộng vào (0 lúc đầu, tăng dần nếu được dùng)
                for tag, mdl in (('G_T', self.gt_model), ('G_R', self.gr_model)):
                    pr = getattr(mdl, 'prior', None)
                    if pr is not None and hasattr(pr.adapt8, 'stats') and hasattr(pr.adapt16, 'stats'):
                        w8 = pr.adapt8.out.weight.abs().mean().item()
                        w16 = pr.adapt16.out.weight.abs().mean().item()
                        print(f"   [{tag} prior] |add| 1/8 = {pr.adapt8.stats:.2e} | 1/16 = {pr.adapt16.stats:.2e}"
                              f" | |W_out| 1/8 = {w8:.2e} | 1/16 = {w16:.2e}")
                # [v8 - LOG]: chất lượng định vị của RLH trên mẫu hiện tại
                if getattr(self.gr_model, 'use_rlh', False):
                    pm = self.gr_model.last_loc
                    if pm.shape[1] == 2:   # [v9gB]: log riêng L̂ (cấu trúc) và Ŝ (độ mạnh)
                        print(f"   [RLH {'syn' if bool(is_ref_syn) else 'real'}] L_loc = {l_loc.item():.4f}"
                              f" | L̂ mean/nhãn = {pm[:, 0].mean().item():.3f}/{lbl[:, 0].mean().item():.3f} IoU {loc_iou(pm[:, :1], lbl[:, :1]):.3f}"
                              f" | Ŝ mean/nhãn = {pm[:, 1].mean().item():.3f}/{lbl[:, 1].mean().item():.3f} IoU {loc_iou(pm[:, 1:], lbl[:, 1:]):.3f}")
                    else:
                        print(f"   [RLH {'syn' if bool(is_ref_syn) else 'real'}] L_loc = {l_loc.item():.4f} | M̂ mean = {pm.mean().item():.3f}"
                              f" | nhãn mean = {lbl.mean().item():.3f} | IoU@0.5 = {loc_iou(pm, lbl):.3f}")
                # [v10 - LOG]: hệ số s của RGain theo dải: trung vị trong M̂ / ngoài M̂, min, max
                if rg_mod is not None and rg_mod.stats is not None:
                    print('   [RGain] s (trong/ngoài M̂, min-max): ' + ' | '.join(
                        f'{b} {a:.2f}/{o:.2f} ({mn:.2f}-{mx:.2f})' for b, (a, o, mn, mx) in zip(('LL3', 'H3', 'H2', 'H1'), rg_mod.stats))
                          + f' | |log s| = {rg_mod.last_logs.abs().mean().item():.4f}')
                # [v6 - LOG]: hệ số g (1 = chưa tinh chỉnh) và offset b của RRM
                if rrm_mod is not None and rrm_mod.stats is not None:
                    gm, gmin, gmax, bm = rrm_mod.stats
                    print(f"   [RRM] g mean/min/max = {gm:.3f}/{gmin:.3f}/{gmax:.3f} | b mean = {bm:+.4f}"
                          f" | L_g = {l_g.item():.4f} | L_R = {l_r.item():.4f}"
                          f" | |W_head_g| = {rrm_mod.head_g.weight.abs().mean().item():.2e}"
                          f" | |h| = {rrm_mod.h_abs:.2f} | max|z| = {rrm_mod.z_abs:.3f}")
                # [v5 - LOG]: a, b của GIC (a = 1, b = 0 nghĩa là chưa hiệu chỉnh)
                gic = getattr(self.gt_model, 'gic', None)
                if gic is not None and gic.last is not None:
                    a, b = gic.last
                    print(f"   [GIC] a mean/min/max = {a.mean().item():.4f}/{a.min().item():.4f}/{a.max().item():.4f}"
                          f" | b mean/min/max = {b.mean().item():+.4f}/{b.min().item():+.4f}/{b.max().item():+.4f}"
                          f" | |W_fc2| = {gic.fc2.weight.abs().mean().item():.2e}")

            G_loss_sum += G_loss.item()
            G_loss.backward()

            # [OPT - LR SCHEDULE]: warmup tuyến tính + cosine decay, tính từ global_step (resume không lệch)
            # + đóng băng phần pretrained trong freeze_epochs đầu (chỉ SACM học)
            total_steps = max(1, self.args.num_epochs * self.steps_per_epoch)
            t = self.global_step
            warm = min(1.0, (t + 1) / max(1, getattr(self.args, 'warmup_steps', 1000)))
            min_ratio = getattr(self.args, 'lr_min_ratio', 0.1)
            cos = 0.5 * (1 + math.cos(math.pi * min(t / total_steps, 1.0)))
            scale = warm * (min_ratio + (1 - min_ratio) * cos)
            freeze_ep = getattr(self.args, 'freeze_epochs', 1)
            freeze = epoch < freeze_ep
            # Phần pretrained được warmup lại từ 0 ngay khi mở băng (tránh nhảy LR đột ngột)
            t_unfreeze = t - freeze_ep * self.steps_per_epoch
            base_warm = min(1.0, (t_unfreeze + 1) / max(1, getattr(self.args, 'warmup_steps', 1000)))
            # [CODE CŨ GIỮ LẠI BẰNG #]: self.G_opt.param_groups[0]['lr'] = ...; for grp in self.G_opt.param_groups[1:]:
            for grp in self.G_opt.param_groups:
                if grp.get('name') == 'base':
                    grp['lr'] = 0.0 if freeze else self.args.lr * scale * max(base_warm, 0.0)
                elif grp.get('name') == 'rlh':
                    grp['lr'] = getattr(self.args, 'rlh_lr', 1e-4) * scale
                elif grp.get('name') == 'strength':
                    grp['lr'] = getattr(self.args, 'strength_lr', 1e-4) * scale
                elif grp.get('name') == 'sem':       # [v13 B2]
                    grp['lr'] = getattr(self.args, 'sem_lr', 1e-4) * scale
                elif grp.get('name') == 'dsc':       # [v13 B3]
                    grp['lr'] = getattr(self.args, 'dsc_lr', 1e-4) * scale
                elif grp.get('name') == 'hfd':       # [HF]
                    grp['lr'] = getattr(self.args, 'hfd_lr', 1e-4) * scale
                elif grp.get('name') == 'gate':
                    grp['lr'] = getattr(self.args, 'gate_lr', 2e-3) * scale
                elif grp.get('name') == 'rgain':
                    grp['lr'] = getattr(self.args, 'rgain_lr', 1e-4) * scale
                elif grp.get('name') == 'trate':     # [v9gT]
                    grp['lr'] = getattr(self.args, 'trate_lr', 1e-4) * scale
                elif grp.get('name') == 'rrm':
                    grp['lr'] = getattr(self.args, 'rrm_lr', 2e-4) * scale
                elif grp.get('name') == 'tb':
                    grp['lr'] = getattr(self.args, 'tb_lr', 1e-4) * scale
                elif grp.get('name') == 'prior':
                    grp['lr'] = getattr(self.args, 'prior_lr', 1e-4) * scale
                elif grp.get('name') == 'gic':
                    grp['lr'] = getattr(self.args, 'gic_lr', 1e-4) * scale
                elif grp.get('name') == 'sacm_mask':
                    grp['lr'] = getattr(self.args, 'sacm_mask_lr', 1e-4) * scale
                elif grp.get('name') == 'band_rag':   # [THÊM MỚI - band_rag]
                    grp['lr'] = getattr(self.args, 'band_rag_lr', 1e-4) * scale
                else:
                    grp['lr'] = getattr(self.args, 'sacm_lr', 3e-5) * scale

            # [OPT]: gradient clipping chặn các bước đột biến
            # [OPT - CLIP]: clip RIÊNG từng nhóm (mạng gốc / SACM) để gradient lớn của mạng gốc
            # không kéo co gradient của SACM; bỏ qua tham số đang đóng băng (grad = None)
            clip = getattr(self.args, 'clip_norm', 1.0)
            if clip and clip > 0:
                for grp in self.G_opt.param_groups:
                    ps = [p for p in grp['params'] if p.grad is not None]
                    if ps:
                        torch.nn.utils.clip_grad_norm_(ps, max_norm=clip)
            self.G_opt.step()
            self.global_step += 1

            # [v6 - KIỂM TRA SỚM]: chấm nhanh Real20 mỗi check_steps bước để phát hiện mô hình hỏng
            ck_n = getattr(self.args, 'check_steps', 0)
            if ck_n > 0 and self.global_step % ck_n == 0:
                import test as _t
                saved = {k: getattr(_t.args, k, False) for k in ('sir_wild', 'sir_solid', 'sir_postcard', 'real45')}
                for k in saved:
                    setattr(_t.args, k, False)
                try:
                    p_chk, s_chk, _ = test_state(self.gt_model.state_dict(), self.gr_model.state_dict(), quiet=True)
                    print(f">> [CHECK step {self.global_step}] Real20 PSNR = {p_chk:.3f} dB | SSIM = {s_chk:.4f}", flush=True)
                except Exception as e:
                    print(f">> [CHECK] lỗi: {e}")
                for k, v in saved.items():
                    setattr(_t.args, k, v)
            
        avg_g = G_loss_sum / max(self.steps_per_epoch, 1)
        avg_d = D_loss_sum / max(d_updates, 1)
        avg_extra = Extra_loss_sum / max(self.steps_per_epoch, 1)
        return avg_g, avg_d, avg_extra
