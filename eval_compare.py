# -*- coding: utf-8 -*-
"""
eval_compare.py - So sánh 2 checkpoint (Full loss vs Full loss + SACM) trên các tập test.

Xuất ra (trong --out_dir):
  per_image.csv   : PSNR/SSIM từng ảnh + PSNR theo vùng (mạnh / dải viền / yếu)
  summary.csv     : trung bình theo tập, theo model, theo chế độ
  wilcoxon.txt    : kiểm định Wilcoxon theo cặp (SACM vs Full loss)
  images/<tập>/   : ảnh input, GT, kết quả Full loss, kết quả SACM
  maps/<tập>/     : bản đồ C^i và alpha của SACM ở 4 tầng (trung bình theo kênh)

Chế độ chạy với checkpoint SACM:
  normal  : bình thường
  conf1   : ép C^i = 1 (tắt 3B)   -> kiểm tra giả thuyết "mask lan"
  alpha1  : ép alpha = 1 (tắt 3A)

Giao thức test giống test.py gốc của RAGNet:
  Real20 resize cạnh ngắn về 300 px, các tập SIR^2 giữ nguyên kích thước.

Đặt file này ở thư mục gốc repo (cùng chỗ với train.py) rồi chạy:
  python eval_compare.py --ckpt_full <đường dẫn epoch_006 full loss> --ckpt_sacm <đường dẫn epoch_006 SACM>

Chạy RIÊNG từng checkpoint (ở 2 notebook khác nhau), rồi gộp:
  python eval_compare.py --ckpt_full <...> --out_dir ./eval_full     -> eval_full/per_image_full.csv
  python eval_compare.py --ckpt_sacm <...> --out_dir ./eval_sacm     -> eval_sacm/per_image_sacm.csv
  python eval_compare.py --merge per_image_full.csv,per_image_sacm.csv --out_dir ./eval_merged
"""
import os
import re
import csv
import argparse
from collections import defaultdict

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

from models.GT import GT_Model
from models.GR import GR_Model
from models.encoder_build import encoder
from models.semantic_prior import detect_backbone   # [v4]
from models.gic import detect_gic                    # [v5]
from models.rrm import detect_rrm                    # [v6]
from models.rlh import detect_rlh, detect_loc, detect_rlh_lap, detect_rlh_out   # [v8], [RLH v2], [v9gB]
from models.band_sacm import detect_v9               # [v9]
from models.rgain import detect_rgain
from models.trate import detect_trate      # [v9gT]                # [v10]
from models.strength import detect_strength, detect_strength_norm   # [v11], [v11b]
from utils import index

parser = argparse.ArgumentParser('So sánh Full loss vs SACM')
parser.add_argument('--ckpt_full', default='', help='Checkpoint bản Full loss (epoch_006.pth)')
parser.add_argument('--ckpt_sacm', default='', help='Checkpoint bản SACM v1 (epoch_006.pth)')
parser.add_argument('--ckpt_sacm2', default='', help='Checkpoint bản SACM+ v2 (epoch_006.pth)')
parser.add_argument('--ckpt_pretrain', default='', help='Checkpoint pretrain.pth gốc của tác giả')
parser.add_argument('--ckpt_avg', default='',
                    help='Trung bình trọng số nhiều checkpoint (cách nhau dấu phẩy), vd epoch_004,005,006 -> model "avg"')
parser.add_argument('--tta', default=0, type=int,
                    help='1 = thêm chế độ "tta": trung bình kết quả ảnh gốc và ảnh lật ngang (báo cáo riêng)')
parser.add_argument('--ckpt_v4', default='', help='Checkpoint bản v4 (tiên nghiệm MaxViT + SACM+ v2)')
parser.add_argument('--ckpt_gic', default='', help='Checkpoint bản v5 (SACM+ v2 + GIC)')
parser.add_argument('--ckpt_rrm', default='', help='Checkpoint bản v6 (SACM+ v2 + RRM-G)')
parser.add_argument('--ckpt_v10', default='', help='Checkpoint bản v10 (v9 + RGain)')
parser.add_argument('--ckpt_v11', default='', help='Checkpoint bản v11 (v9s + bản đồ độ đậm S)')
parser.add_argument('--ckpt_v11b', default='', help='Checkpoint bản v11b (v11 + loss S cân bằng, thang 0.15)')
parser.add_argument('--ckpt_v9gn', default='', help='[NATURE] v9g train lại có thêm Nature')
parser.add_argument('--ckpt_v9gL', default='', help='[RLH v2] v9g + RLH v2 (+ Nature)')
parser.add_argument('--ckpt_v9gB', default='', help='[v9gB] v9g + RLH theo dải (+ Nature)')
parser.add_argument('--ckpt_v9gD', default='', help='[v9gD] v9g + giữ DC dải LL của BandSACM (+ Nature)')
parser.add_argument('--ckpt_v9gBDp', default='', help='[v9gBDp] v9gBD + loss gốc + syn gốc (setting paper, + Nature)')
parser.add_argument('--ckpt_v9gM', default='', help='[v9gM] v9gD + RLH v2 + module chỉ chỉnh ở vùng M̂ (+ Nature)')
parser.add_argument('--ckpt_v9gT', default='', help='[v9gT] v9gD + prompt tỉ lệ truyền (+ Nature)')
parser.add_argument('--ckpt_v9gBD', default='', help='[v9gBD] v9gB (RLH theo dải) + v9gD (giữ DC dải LL) (+ Nature)')
parser.add_argument('--ckpt_v11n', default='', help='[NATURE] v11 train lại có thêm Nature')
parser.add_argument('--ckpt_papern', default='', help='[NATURE] giống paper: loss gốc + syn gốc + Nature')
parser.add_argument('--ckpt_ctrln', default='', help='[NATURE] đối chứng loss gốc (không SACM) có thêm Nature')
parser.add_argument('--ckpt_fulln', default='', help='[NATURE] baseline (không SACM) train lại có thêm Nature')
parser.add_argument('--ckpt_syncal', default='', help='[v12] fulln + bo tong hop da hieu chinh')
parser.add_argument('--ckpt_hf', default='', help='[v12] syncal + nhanh cao tan G_R')
parser.add_argument('--ckpt_fulln2', default='', help='[v12] fulln seed khac (do nhieu)')
parser.add_argument('--ckpt_b2', default='', help='[v13] B2: v9g + ConvNeXt-T song song encoder')
parser.add_argument('--ckpt_b3', default='', help='[v13] B3: v9g + đường tắt decoder sâu -> mịn')
# [THÊM MỚI - v13b]: thêm checkpoint B2-deep, B2-noV, B2-seed7
parser.add_argument('--ckpt_b2deep', default='', help='[v13] B2 + stage3 ConvNeXt')
parser.add_argument('--ckpt_b2nov', default='', help='[v13] B2 bỏ nhánh dọc')
parser.add_argument('--ckpt_b2s7', default='', help='[v13] B2 seed 7')
# [THÊM MỚI - ablation SACM]: checkpoint đối chứng TH2 (mask nhân) và TH3 (F_R cộng)
parser.add_argument('--ckpt_maskmul', default='', help='[ablation SACM - TH2] b2deep với mask_e dạng nhân (mul / mul2)')
parser.add_argument('--ckpt_subadd', default='', help='[ablation SACM - TH3] b2deep với F_R dạng cộng (sub_mode=add)')
# [THÊM MỚI - band_rag]: checkpoint Hướng B (band_mask), Hướng A (band_pconv) và Hướng C (band_hpconv)
parser.add_argument('--ckpt_band_mask', default='', help='[band_rag - Hướng B] SPF-B2 với SACM + Mask theo dải')
parser.add_argument('--ckpt_band_mask_residual', default='', help='[band_rag] Hướng B với residual theo M̂ sau partial conv')
parser.add_argument('--ckpt_band_mask_residual_nature', default='', help='[band_rag] Checkpoint residual train thêm dữ liệu Nature')
parser.add_argument('--band_mask_scales', nargs='+', type=float, default=[], metavar='SCALE',
                    help='Thử hệ số dx_m trong [0, 1] trên checkpoint band_mask, ví dụ 1 0.75 0.5 0')
parser.add_argument('--ckpt_band_pconv', default='', help='[band_rag - Hướng A] SPF-B2 với SACM + Mask + Partial Conv theo dải')
parser.add_argument('--ckpt_band_hpconv', default='', help='[band_rag - Hướng C] SPF-B2 với Safe Band Mask + Partial Conv dải trung/cao')
parser.add_argument('--ckpt_b23', default='', help='[v13] B2+B3: v9g + ConvNeXt-T + đường tắt decoder')
parser.add_argument('--ckpt_v9gn2', default='', help='[v13] v9gn seed khác (đo nhiễu)')
parser.add_argument('--ckpt_hfo', default='', help='[v12] fulln + nhanh HF (du lieu goc)')
parser.add_argument('--ckpt_sharp', default='', help='[v12] fulln + chi lam sac phan xa tong hop')
parser.add_argument('--ref', default='full', help='Mô hình làm mốc cho Wilcoxon (full | pretrain | v9g ...)')
parser.add_argument('--ckpt_v12', default='', help='Checkpoint bản v12 (v11b + cổng sạch trong BandSACM)')
parser.add_argument('--s_modes', default='',
                    help='[v12-eval] Thử thang/ngưỡng S̃ lúc eval cho các model có nhánh S, vd "sn0.2,sn0.3,st0.03,sn0.2st0.03" '
                         '(sn = thang S̃ = S/sn, st = ngưỡng mềm S̃ = (S − st)/thang). Không cần train lại.')
parser.add_argument('--ckpt_v9s', default='', help='Checkpoint bản v9s (v9g + loss vùng mạnh, fine-tune từ v9g)')
parser.add_argument('--ckpt_v9c', default='', help='Checkpoint bản đối chứng v9c (v9g train tiếp, không đổi gì)')
parser.add_argument('--ckpt_v9g', default='', help='Checkpoint bản v9 có cổng g (khi --ckpt_v9 dùng cho v9b)')
parser.add_argument('--ckpt_v9', default='', help='Checkpoint bản v9 (SACM theo dải)')
parser.add_argument('--ckpt_v8', default='', help='Checkpoint bản v8 (v7 + RLH)')
parser.add_argument('--ckpt_v7', default='', help='Checkpoint bản v7 (SACM+ v2 + dữ liệu mix_local/glass_atten)')
parser.add_argument('--ckpt_v3', default='', help='Checkpoint bản v3 (G_R Transformer + SACM+ v2)')
parser.add_argument('--merge', default='',
                    help='Gộp các file per_image_*.csv (cách nhau bằng dấu phẩy) thay vì chạy model')
parser.add_argument('--out_dir', default='./eval_compare')
parser.add_argument('--search_root', default='/kaggle/input',
                    help='Thư mục để tự tìm các tập test (nếu không chỉ định đường dẫn riêng)')
parser.add_argument('--real20', default='', help='Đường dẫn real20 (chứa blended/, transmission_layer/)')
parser.add_argument('--wild', default='', help='Đường dẫn WildSceneDataset/withgt')
parser.add_argument('--solid', default='', help='Đường dẫn SolidObjectDataset')
parser.add_argument('--postcard', default='', help='Đường dẫn PostcardDataset')
parser.add_argument('--nature', default='', help='[NATURE] Đường dẫn Nature-20 (blended/, transmission_layer/). Báo riêng, KHÔNG gộp vào ALL (474)')
parser.add_argument('--skip_nature', action='store_true', help='Bỏ qua Nature-20 khi eval')
parser.add_argument('--real45', default='', help='Đường dẫn Real45 (chỉ có ảnh đầu vào, không GT) -> chỉ xuất ảnh kết quả')
parser.add_argument('--modes', default='normal,conf1,alpha1',
                    help='Các chế độ: normal | conf1 | alpha1 (SACM) | rrm0 = tắt RRM (g=1,b=0) | rrmmean = g, b hằng theo ảnh')
parser.add_argument('--strong_thr', default=0.1, type=float, help='Ngưỡng vùng phản xạ mạnh trên |I - T| (0..1)')
parser.add_argument('--bins', default='0.01,0.3',
                    help='Ngưỡng chia 3 vùng theo paper (ξ, ϕ) trên |I - T|: <0.01 | 0.01-0.3 | >0.3')
parser.add_argument('--band', default=15, type=int, help='Độ rộng dải viền quanh vùng mạnh (pixel)')
parser.add_argument('--save_images', default=1, type=int, help='1 = lưu ảnh kết quả')
parser.add_argument('--save_r', default=1, type=int, help='[NATURE] 1 = lưu thêm R̂ (phản xạ G_R tách ra) cạnh T̂ khi --save_images 1')
parser.add_argument('--save_maps', default=1, type=int, help='1 = lưu bản đồ C^i / alpha')
parser.add_argument('--num_workers', default=2, type=int)
args = parser.parse_args()
if args.band_mask_scales and not args.ckpt_band_mask:
    parser.error('--band_mask_scales cần --ckpt_band_mask')
if any(not 0.0 <= scale <= 1.0 for scale in args.band_mask_scales):
    parser.error('--band_mask_scales chỉ nhận hệ số trong [0, 1]')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ----------------------------------------------------------------------------- dữ liệu
def find_dir(name, parent_hint=None):
    """Tìm thư mục test trong search_root: có blended/ và transmission_layer/."""
    for root, dirs, _ in os.walk(args.search_root):
        base = os.path.basename(root.rstrip('/'))
        ok_name = (base == name) and (parent_hint is None or parent_hint in root)
        if ok_name and 'blended' in dirs and 'transmission_layer' in dirs:
            return root
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


TESTSETS = [  # (tên, đường dẫn, có resize như Real20 gốc)
    ('real20', args.real20 or find_dir('real20'), True),
    ('sir_wild', args.wild or find_dir('withgt', 'WildSceneDataset') or find_dir('WildSceneDataset'), False),
    ('sir_solid', args.solid or find_dir('SolidObjectDataset'), False),
    ('sir_postcard', args.postcard or find_dir('PostcardDataset'), False),
]
if not args.skip_nature:
    TESTSETS.append(('nature20', args.nature or find_dir('nature20'), False))


class TestDataset(Dataset):
    """Giống TestDataset trong test.py gốc."""
    def __init__(self, path, transform):
        self.b_dir = os.path.join(path, 'blended')
        self.t_dir = os.path.join(path, 'transmission_layer')
        self.names = sorted(os.listdir(self.b_dir))
        self.transform = transform
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        blended = cv2.imread(os.path.join(self.b_dir, name))
        trans = cv2.imread(os.path.join(self.t_dir, name))
        if self.transform:
            h, w = trans.shape[:2]
            if h >= w:
                neww = 300
                newh = round((neww / w) * h)
            else:
                newh = 300
                neww = round((newh / h) * w)
            blended = cv2.resize(np.float32(blended), (neww, newh), cv2.INTER_CUBIC) / 255.0
            trans = cv2.resize(np.float32(trans), (neww, newh), cv2.INTER_CUBIC) / 255.0
        return self.to_tensor(blended), self.to_tensor(trans), name


# ----------------------------------------------------------------------------- model
def _read_ckpt(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if 'GT_state' not in ck and 'state_dict_T' in ck:      # định dạng pretrain.pth gốc
        ck = {'GT_state': ck['state_dict_T'], 'GR_state': ck['state_dict_R'], 'epoch': ck.get('epoch', 'pretrain')}
    return ck


def _average_ckpts(paths):
    """Trung bình trọng số (checkpoint averaging) của nhiều checkpoint cùng kiến trúc."""
    cks = [_read_ckpt(p) for p in paths]
    out = {'epoch': 'avg(' + ','.join(str(c.get('epoch', '?')) for c in cks) + ')'}
    for key in ('GT_state', 'GR_state'):
        avg = {}
        for k, v in cks[0][key].items():
            if torch.is_floating_point(v):
                avg[k] = sum(c[key][k].float() for c in cks) / len(cks)
            else:
                avg[k] = v.clone()
        out[key] = avg
    return out


# [CODE CŨ GIỮ LẠI BẰNG #]: from models.semfuse import detect_sem, detect_dsc   # [v13]
from models.semfuse import detect_sem, detect_dsc, detect_sem_vertical, detect_sem_deep   # [THÊM MỚI - v13b] [v13]


def load_models(ckpt_path, use_sacm=None):
    ck = _average_ckpts([x.strip() for x in ckpt_path.split(',') if x.strip()]) if ',' in ckpt_path \
        else _read_ckpt(ckpt_path)
    # Tự nhận cấu hình từ checkpoint: không SACM / v1 / v2
    use_sacm = any('.sacm.' in k for k in ck['GT_state'])
    version = 'v2' if any('head_mask' in k for k in ck['GT_state']) else 'v1'
    enc_I, enc_R, enc = encoder(), encoder(), encoder()
    bb_t, bb_r = detect_backbone(ck['GT_state']), detect_backbone(ck['GR_state'])   # [v4]
    use_gic, gic_use_r = detect_gic(ck['GT_state'])      # [v5]
    st_r, st_t = detect_strength(ck['GR_state'], ck['GT_state'])   # [v11]
    if st_t and 's_norm' not in ck['GT_state']:          # [v11b]: checkpoint v11 cũ -> thang 0.3
        ck['GT_state']['s_norm'] = torch.tensor(0.3)
    gt = GT_Model(enc_I, enc_R, use_sacm=use_sacm, sacm_version=version,
                  use_prior=bb_t is not None, prior_backbone=bb_t or 'maxvit', prior_pretrained=False,
                  use_gic=use_gic, gic_use_r=gic_use_r, use_loc=detect_loc(ck['GT_state']),
                  **detect_v9(ck['GT_state']), **detect_rgain(ck['GT_state']), **detect_trate(ck['GT_state']), use_strength=st_t,
                  strength_norm=detect_strength_norm(ck['GT_state']),
                  band_loc=detect_rlh_out(ck['GR_state']) == 2,
                  # [CODE CŨ GIỮ LẠI BẰNG #]: use_sem=detect_sem(ck['GT_state']), sem_pretrained=False, use_dsc=detect_dsc(ck['GT_state'])).to(device)   # [v13]
                  use_sem=detect_sem(ck['GT_state']), sem_pretrained=False, use_dsc=detect_dsc(ck['GT_state']), sem_vertical=detect_sem_vertical(ck['GT_state']), sem_deep=detect_sem_deep(ck['GT_state'])).to(device)   # [THÊM MỚI - v13b] [v13]
    gt.sacm_version_tag = version
    # [STAGE 1]: nhận G_R có Transformer hay không
    use_tb = any(k.startswith('tb') for k in ck['GR_state'])
    tb_blocks = len({k.split('.')[2] for k in ck['GR_state'] if k.startswith('tb4.blocks.')}) if use_tb else 1
    use_rrm = detect_rrm(ck['GR_state'])                 # [v6]
    gr = GR_Model(enc, use_tb=use_tb, tb_blocks=tb_blocks,
                  use_prior=bb_r is not None, prior_backbone=bb_r or 'maxvit', prior_pretrained=False,
                  use_rrm=use_rrm, use_rlh=detect_rlh(ck['GR_state']), use_strength=st_r,
                  rlh_lap=detect_rlh_lap(ck['GR_state']), rlh_out=detect_rlh_out(ck['GR_state']),
                  use_hfd=any(k.startswith('hfd.') for k in ck['GR_state']),
                  # [CODE CŨ GIỮ LẠI BẰNG #]: use_sem=detect_sem(ck['GR_state']), sem_pretrained=False, use_dsc=detect_dsc(ck['GR_state'])).to(device)   # [HF], [v13]
                  use_sem=detect_sem(ck['GR_state']), sem_pretrained=False, use_dsc=detect_dsc(ck['GR_state']), sem_vertical=detect_sem_vertical(ck['GR_state']), sem_deep=detect_sem_deep(ck['GR_state'])).to(device)   # [THÊM MỚI - v13b] [HF], [v13]
    gt.bind_gr(gr)                                       # [v8]
    gt.load_state_dict(ck['GT_state'], strict=True)
    gr.load_state_dict(ck['GR_state'], strict=True)
    gt.eval(); gr.eval()
    print(f'Loaded {ckpt_path} (prior G_T={bb_t}, prior G_R={bb_r}, use_tb={use_tb}, use_sacm={use_sacm}, version={version}, gic={use_gic}, rrm={use_rrm}, epoch={ck.get("epoch", "?")})')
    return gt, gr


MODE = {'value': 'normal'}
CAPTURE = {}


def sacm_hook(level, version='v1'):
    # v1: output = (alpha, conf)   -> conf1 ép conf = 1
    # v2: output = (alpha, dlogit) -> conf1 ép dlogit = 0 (tắt 3B, mask về như RAGNet gốc)
    def hook(module, inputs, output):
        if getattr(module, 'is_band', False):   # [v9]: BandSACM trả (F_diff, dlogit) -> chỉ ghi dlogit, không can thiệp
            CAPTURE[(version, level)] = (output[0].new_ones(1, 1, *output[1].shape[-2:]).mean(1)[0].cpu().numpy(), output[1].mean(1)[0].detach().cpu().numpy())
            return output
        alpha, conf = output
        CAPTURE[(version, level)] = (alpha.mean(1)[0].detach().cpu().numpy(), conf.mean(1)[0].detach().cpu().numpy())
        if MODE['value'] == 'conf1':
            conf = torch.zeros_like(conf) if version == 'v2' else torch.ones_like(conf)
        elif MODE['value'] == 'alpha1':
            alpha = torch.ones_like(alpha)
        return alpha, conf
    return hook


# ----------------------------------------------------------------------------- vùng & PSNR
def bin_masks(img_in, img_gt):
    """3 vùng theo ngưỡng của paper trên |I - T| (đã làm mượt): b0 < ξ <= b1 < ϕ <= b2."""
    lo, hi = [float(x) for x in args.bins.split(',')]
    diff = np.abs(img_in.astype(np.float32) - img_gt.astype(np.float32)).mean(2) / 255.0
    diff = cv2.GaussianBlur(diff, (0, 0), 3)
    return diff < lo, (diff >= lo) & (diff < hi), diff >= hi


def region_masks(img_in, img_gt):
    """Vùng mạnh = LowPass(|I - T|) > ngưỡng; dải viền = giãn vùng mạnh - vùng mạnh; yếu = phần còn lại."""
    diff = np.abs(img_in.astype(np.float32) - img_gt.astype(np.float32)).mean(2) / 255.0
    diff = cv2.GaussianBlur(diff, (0, 0), 3)
    strong = (diff > args.strong_thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.band + 1, 2 * args.band + 1))
    band = cv2.dilate(strong, k) - strong
    weak = 1 - strong - band
    return strong.astype(bool), band.astype(bool), weak.astype(bool)


def intensity_stats(out, gt):
    """[v8 - cường độ]: gain = mean(T̂)/mean(T); psnr_affine = PSNR sau khi khớp a·T̂+b từng kênh
    (đo phần lỗi KHÔNG do cường độ toàn ảnh). psnr_affine - psnr lớn -> lỗi chủ yếu là sáng/tối đều."""
    o = out.astype(np.float64); g = gt.astype(np.float64)
    gain = float(o.mean() / max(g.mean(), 1e-6))
    fit = np.empty_like(o)
    for c in range(o.shape[2]):
        A = np.stack([o[..., c].ravel(), np.ones(o[..., c].size)], 1)
        coef, *_ = np.linalg.lstsq(A, g[..., c].ravel(), rcond=None)
        fit[..., c] = np.clip(A @ coef, 0, 255).reshape(o.shape[:2])
    mse = ((fit - g) ** 2).mean()
    return gain, (100.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse)))


def masked_psnr(a, b, m):
    if m.sum() == 0:
        return float('nan')
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    mse = d[m].mean()
    return 100.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def save_maps(path, img_in, version='v1'):
    # v1: hàng 1 = C^i (0..1); v2: hàng 1 = dlogit (-3..3, xanh = đóng mask, đỏ = mở mask)
    h, w = img_in.shape[:2]
    rows = []
    rng = (-3.0, 3.0) if version == 'v2' else (0.0, 1.0)
    for key, lo, hi in (('conf',) + rng, ('alpha', 0.5, 1.5)):
        tiles = []
        for lv in sorted(k[1] for k in CAPTURE if k[0] == version):
            a, c = CAPTURE[(version, lv)]
            m = c if key == 'conf' else a
            m = np.clip((m - lo) / (hi - lo), 0, 1)
            m = cv2.resize((m * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            tiles.append(cv2.applyColorMap(m, cv2.COLORMAP_JET))
        rows.append(np.concatenate([img_in] + tiles, 1))
    cv2.imwrite(path, np.concatenate(rows, 0))


def parse_s_mode(mode):
    """[v12-eval] 'sn0.2' -> (0.2, 0) | 'st0.03' -> (None, 0.03) | 'sn0.2st0.03' -> (0.2, 0.03). Không khớp -> None."""
    mt = re.fullmatch(r'(?:sn([0-9.]+))?(?:st([0-9.]+))?', mode or '')
    if not mt or not (mt.group(1) or mt.group(2)):
        return None
    return (float(mt.group(1)) if mt.group(1) else None, float(mt.group(2)) if mt.group(2) else 0.0)


# ----------------------------------------------------------------------------- chạy
def run_models():
    models = {}
    if args.ckpt_pretrain:
        models['pretrain'] = load_models(args.ckpt_pretrain)
    if args.ckpt_full:
        models['full'] = load_models(args.ckpt_full, False)
    if args.ckpt_fulln:   # [NATURE]
        models['fulln'] = load_models(args.ckpt_fulln, False)
    for _nm, _p in (('syncal', args.ckpt_syncal), ('hf', args.ckpt_hf), ('fulln2', args.ckpt_fulln2),
                    ('hfo', args.ckpt_hfo), ('sharp', args.ckpt_sharp)):   # [v12]
        if _p:
            models[_nm] = load_models(_p, False)
    if args.ckpt_ctrln:   # [NATURE]
        models['ctrln'] = load_models(args.ckpt_ctrln, False)
    if args.ckpt_papern:  # [NATURE]
        models['papern'] = load_models(args.ckpt_papern, False)
    # [CODE CŨ GIỮ LẠI BẰNG #]: for name, path in (('sacm', args.ckpt_sacm), ('sacm2', args.ckpt_sacm2), ('v3', args.ckpt_v3), ('v4', args.ckpt_v4), ('gic', args.ckpt_gic), ('rrm', args.ckpt_rrm), ('v7', args.ckpt_v7), ('v8', args.ckpt_v8), ('v9', args.ckpt_v9), ('v9g', args.ckpt_v9g), ('v10', args.ckpt_v10), ('v9s', args.ckpt_v9s), ('v9c', args.ckpt_v9c), ('v11', args.ckpt_v11), ('v11b', args.ckpt_v11b), ('v12', args.ckpt_v12), ('v9gn', args.ckpt_v9gn), ('v11n', args.ckpt_v11n), ('v9gL', args.ckpt_v9gL), ('v9gB', args.ckpt_v9gB), ('v9gD', args.ckpt_v9gD), ('v9gBD', args.ckpt_v9gBD), ('v9gBDp', args.ckpt_v9gBDp), ('v9gT', args.ckpt_v9gT), ('v9gM', args.ckpt_v9gM), ('v9gn2', args.ckpt_v9gn2), ('b2', args.ckpt_b2), ('b3', args.ckpt_b3), ('avg', args.ckpt_avg)):
    # [CODE CŨ GIỮ LẠI BẰNG #]: for name, path in (('sacm', args.ckpt_sacm), ('sacm2', args.ckpt_sacm2), ('v3', args.ckpt_v3), ('v4', args.ckpt_v4), ('gic', args.ckpt_gic), ('rrm', args.ckpt_rrm), ('v7', args.ckpt_v7), ('v8', args.ckpt_v8), ('v9', args.ckpt_v9), ('v9g', args.ckpt_v9g), ('v10', args.ckpt_v10), ('v9s', args.ckpt_v9s), ('v9c', args.ckpt_v9c), ('v11', args.ckpt_v11), ('v11b', args.ckpt_v11b), ('v12', args.ckpt_v12), ('v9gn', args.ckpt_v9gn), ('v11n', args.ckpt_v11n), ('v9gL', args.ckpt_v9gL), ('v9gB', args.ckpt_v9gB), ('v9gD', args.ckpt_v9gD), ('v9gBD', args.ckpt_v9gBD), ('v9gBDp', args.ckpt_v9gBDp), ('v9gT', args.ckpt_v9gT), ('v9gM', args.ckpt_v9gM), ('v9gn2', args.ckpt_v9gn2), ('b2', args.ckpt_b2), ('b3', args.ckpt_b3), ('b23', args.ckpt_b23), ('avg', args.ckpt_avg)):
    # [CODE CŨ GIỮ LẠI BẰNG #]: for name, path in (('sacm', args.ckpt_sacm), ('sacm2', args.ckpt_sacm2), ('v3', args.ckpt_v3), ('v4', args.ckpt_v4), ('gic', args.ckpt_gic), ('rrm', args.ckpt_rrm), ('v7', args.ckpt_v7), ('v8', args.ckpt_v8), ('v9', args.ckpt_v9), ('v9g', args.ckpt_v9g), ('v10', args.ckpt_v10), ('v9s', args.ckpt_v9s), ('v9c', args.ckpt_v9c), ('v11', args.ckpt_v11), ('v11b', args.ckpt_v11b), ('v12', args.ckpt_v12), ('v9gn', args.ckpt_v9gn), ('v11n', args.ckpt_v11n), ('v9gL', args.ckpt_v9gL), ('v9gB', args.ckpt_v9gB), ('v9gD', args.ckpt_v9gD), ('v9gBD', args.ckpt_v9gBD), ('v9gBDp', args.ckpt_v9gBDp), ('v9gT', args.ckpt_v9gT), ('v9gM', args.ckpt_v9gM), ('v9gn2', args.ckpt_v9gn2), ('b2', args.ckpt_b2), ('b3', args.ckpt_b3), ('b23', args.ckpt_b23), ('b2deep', args.ckpt_b2deep), ('b2nov', args.ckpt_b2nov), ('b2s7', args.ckpt_b2s7), ('avg', args.ckpt_avg)):   # [THÊM MỚI - v13b]
    # [CODE CŨ GIỮ LẠI BẰNG #]: for name, path in (('sacm', args.ckpt_sacm), ('sacm2', args.ckpt_sacm2), ('v3', args.ckpt_v3), ('v4', args.ckpt_v4), ('gic', args.ckpt_gic), ('rrm', args.ckpt_rrm), ('v7', args.ckpt_v7), ('v8', args.ckpt_v8), ('v9', args.ckpt_v9), ('v9g', args.ckpt_v9g), ('v10', args.ckpt_v10), ('v9s', args.ckpt_v9s), ('v9c', args.ckpt_v9c), ('v11', args.ckpt_v11), ('v11b', args.ckpt_v11b), ('v12', args.ckpt_v12), ('v9gn', args.ckpt_v9gn), ('v11n', args.ckpt_v11n), ('v9gL', args.ckpt_v9gL), ('v9gB', args.ckpt_v9gB), ('v9gD', args.ckpt_v9gD), ('v9gBD', args.ckpt_v9gBD), ('v9gBDp', args.ckpt_v9gBDp), ('v9gT', args.ckpt_v9gT), ('v9gM', args.ckpt_v9gM), ('v9gn2', args.ckpt_v9gn2), ('b2', args.ckpt_b2), ('b3', args.ckpt_b3), ('b23', args.ckpt_b23), ('b2deep', args.ckpt_b2deep), ('b2nov', args.ckpt_b2nov), ('b2s7', args.ckpt_b2s7), ('maskmul', args.ckpt_maskmul), ('subadd', args.ckpt_subadd), ('avg', args.ckpt_avg)):   # [THÊM MỚI - ablation SACM]
    # [CODE CŨ GIỮ LẠI BẰNG #]: for name, path in (('sacm', args.ckpt_sacm), ..., ('band_mask', args.ckpt_band_mask), ('band_pconv', args.ckpt_band_pconv), ('avg', args.ckpt_avg)):
    for name, path in (('sacm', args.ckpt_sacm), ('sacm2', args.ckpt_sacm2), ('v3', args.ckpt_v3), ('v4', args.ckpt_v4), ('gic', args.ckpt_gic), ('rrm', args.ckpt_rrm), ('v7', args.ckpt_v7), ('v8', args.ckpt_v8), ('v9', args.ckpt_v9), ('v9g', args.ckpt_v9g), ('v10', args.ckpt_v10), ('v9s', args.ckpt_v9s), ('v9c', args.ckpt_v9c), ('v11', args.ckpt_v11), ('v11b', args.ckpt_v11b), ('v12', args.ckpt_v12), ('v9gn', args.ckpt_v9gn), ('v11n', args.ckpt_v11n), ('v9gL', args.ckpt_v9gL), ('v9gB', args.ckpt_v9gB), ('v9gD', args.ckpt_v9gD), ('v9gBD', args.ckpt_v9gBD), ('v9gBDp', args.ckpt_v9gBDp), ('v9gT', args.ckpt_v9gT), ('v9gM', args.ckpt_v9gM), ('v9gn2', args.ckpt_v9gn2), ('b2', args.ckpt_b2), ('b3', args.ckpt_b3), ('b23', args.ckpt_b23), ('b2deep', args.ckpt_b2deep), ('b2nov', args.ckpt_b2nov), ('b2s7', args.ckpt_b2s7), ('maskmul', args.ckpt_maskmul), ('subadd', args.ckpt_subadd), ('band_mask', args.ckpt_band_mask), ('band_pconv', args.ckpt_band_pconv), ('band_hpconv', args.ckpt_band_hpconv), ('avg', args.ckpt_avg)):   # [THÊM MỚI - band_rag]
        if not path:
            continue
        models[name] = load_models(path)
        gt_s = models[name][0]
        if not gt_s.use_sacm:
            continue
        ver = gt_s.sacm_version_tag
        for lv, blk in enumerate([gt_s.upy1, gt_s.upy2, gt_s.upy3, gt_s.upy4], 1):
            blk.sacm.register_forward_hook(sacm_hook(lv, ver))
    residual_paths = (
        ('band_mask_residual', args.ckpt_band_mask_residual),
        ('band_mask_residual_nature', args.ckpt_band_mask_residual_nature),
    )
    for name, path in residual_paths:
        if not path:
            continue
        models[name] = load_models(path)
        gt_residual = models[name][0]
        if gt_residual.band_rag_mode != 'mask_residual':
            raise SystemExit(f'--ckpt_{name} cần checkpoint train với --band_rag_mode mask_residual')
        for lv, block in enumerate((gt_residual.upy1, gt_residual.upy2, gt_residual.upy3, gt_residual.upy4), 1):
            block.sacm.register_forward_hook(sacm_hook(lv, gt_residual.sacm_version_tag))
    if not models:
        raise SystemExit('Cần ít nhất một trong --ckpt_full / --ckpt_sacm / --ckpt_sacm2 (hoặc dùng --merge)')

    runs = []
    for name in ('pretrain', 'full', 'fulln', 'ctrln', 'papern', 'syncal', 'hf', 'fulln2', 'hfo', 'sharp'):
        if name in models:
            runs.append((name, 'normal'))
    if 'avg' in models and not models['avg'][0].use_sacm:
        runs.append(('avg', 'normal'))
    # [CODE CŨ GIỮ LẠI BẰNG #]: for name in ('sacm', 'sacm2', 'v3', 'v4', 'gic', 'rrm', 'v7', 'v8', 'v9', 'v9g', 'v10', 'v9s', 'v9c', 'v11', 'v11b', 'v12', 'v9gn', 'v11n', 'v9gL', 'v9gB', 'v9gD', 'v9gBD', 'v9gBDp', 'v9gT', 'v9gM', 'v9gn2', 'b2', 'b3', 'avg'):
    # [CODE CŨ GIỮ LẠI BẰNG #]: for name in ('sacm', 'sacm2', 'v3', 'v4', 'gic', 'rrm', 'v7', 'v8', 'v9', 'v9g', 'v10', 'v9s', 'v9c', 'v11', 'v11b', 'v12', 'v9gn', 'v11n', 'v9gL', 'v9gB', 'v9gD', 'v9gBD', 'v9gBDp', 'v9gT', 'v9gM', 'v9gn2', 'b2', 'b3', 'b23', 'avg'):
    # [CODE CŨ GIỮ LẠI BẰNG #]: for name in ('sacm', 'sacm2', 'v3', 'v4', 'gic', 'rrm', 'v7', 'v8', 'v9', 'v9g', 'v10', 'v9s', 'v9c', 'v11', 'v11b', 'v12', 'v9gn', 'v11n', 'v9gL', 'v9gB', 'v9gD', 'v9gBD', 'v9gBDp', 'v9gT', 'v9gM', 'v9gn2', 'b2', 'b3', 'b23', 'b2deep', 'b2nov', 'b2s7', 'avg'):   # [THÊM MỚI - v13b]
    # [CODE CŨ GIỮ LẠI BẰNG #]: for name in ('sacm', 'sacm2', 'v3', 'v4', 'gic', 'rrm', 'v7', 'v8', 'v9', 'v9g', 'v10', 'v9s', 'v9c', 'v11', 'v11b', 'v12', 'v9gn', 'v11n', 'v9gL', 'v9gB', 'v9gD', 'v9gBD', 'v9gBDp', 'v9gT', 'v9gM', 'v9gn2', 'b2', 'b3', 'b23', 'b2deep', 'b2nov', 'b2s7', 'maskmul', 'subadd', 'avg'):   # [THÊM MỚI - ablation SACM]
    # [CODE CŨ GIỮ LẠI BẰNG #]: for name in ('sacm', ..., 'band_mask', 'band_pconv', 'avg'):
    for name in ('sacm', 'sacm2', 'v3', 'v4', 'gic', 'rrm', 'v7', 'v8', 'v9', 'v9g', 'v10', 'v9s', 'v9c', 'v11', 'v11b', 'v12', 'v9gn', 'v11n', 'v9gL', 'v9gB', 'v9gD', 'v9gBD', 'v9gBDp', 'v9gT', 'v9gM', 'v9gn2', 'b2', 'b3', 'b23', 'b2deep', 'b2nov', 'b2s7', 'maskmul', 'subadd', 'band_mask', 'band_pconv', 'band_hpconv', 'avg'):   # [THÊM MỚI - band_rag]
        if name == 'avg' and 'avg' in models and not models['avg'][0].use_sacm:
            continue
        if name in models:
            runs += [(name, m.strip()) for m in args.modes.split(',') if m.strip()]
    for name, _ in residual_paths:
        if name in models:
            runs += [(name, mode.strip()) for mode in args.modes.split(',') if mode.strip()]
    if args.s_modes:   # [v12-eval]: chỉ áp cho model có nhánh S trong G_T
        sm = [x.strip() for x in args.s_modes.split(',') if x.strip()]
        for x in sm:
            assert parse_s_mode(x) is not None, f'--s_modes sai cú pháp: {x}'
        runs += [(n, x) for n in dict.fromkeys(r[0] for r in runs) if getattr(models[n][0], 'use_strength', False) for x in sm]
    if args.band_mask_scales:
        band_mask = models['band_mask'][0]
        branches = [block.band_rag for block in (band_mask.upy1, band_mask.upy2, band_mask.upy3, band_mask.upy4)
                    if getattr(block, 'band_rag', None) is not None]
        if band_mask.band_rag_mode != 'mask' or not branches:
            raise SystemExit('--band_mask_scales cần checkpoint Hướng B (band_mask)')
        scales = {f'band_scale_{scale}': scale for scale in args.band_mask_scales}

        def scale_band_delta(_module, _inputs, output):
            # BandRAGBranch trả dx_m trước phép cộng vào x * mask trong GT.py.
            # Hệ số 0 tắt riêng dx_m; hệ số 1 trả nguyên đầu ra của checkpoint.
            scale = scales.get(MODE['value'], 1.0)
            dx_m, dy_pc = output
            return (dx_m * scale, dy_pc) if scale != 1.0 else output

        for branch in branches:
            branch.register_forward_hook(scale_band_delta)
        runs += [('band_mask', mode) for mode in scales]
    if args.tta:
        runs += [(m, 'tta') for m in dict.fromkeys(r[0] for r in runs)]
    rows = []

    for ds_name, ds_path, resize in TESTSETS:
        if not ds_path or not os.path.isdir(ds_path):
            print(f'[BỎ QUA] Không tìm thấy tập {ds_name}. Chỉ định bằng tham số --{ds_name.replace("sir_", "")}')
            continue
        print(f'\n=== {ds_name}: {ds_path}')
        loader = DataLoader(TestDataset(ds_path, resize), batch_size=1, shuffle=False, num_workers=args.num_workers)
        img_dir = os.path.join(args.out_dir, 'images', ds_name)
        map_dir = os.path.join(args.out_dir, 'maps', ds_name)
        os.makedirs(img_dir, exist_ok=True); os.makedirs(map_dir, exist_ok=True)

        for image, gt, name in loader:
            name = os.path.splitext(name[0])[0]
            image, gt = image.to(device), gt.to(device)
            img_in, img_gt = index.tensor2im(image), index.tensor2im(gt)
            strong, band, weak = region_masks(img_in, img_gt)
            b0, b1, b2 = bin_masks(img_in, img_gt)
            if args.save_images:
                cv2.imwrite(os.path.join(img_dir, f'{name}_input.png'), img_in)
                cv2.imwrite(os.path.join(img_dir, f'{name}_gt.png'), img_gt)

            for model_name, mode in runs:
                gt_m, gr_m = models[model_name]
                MODE['value'] = 'normal' if mode == 'tta' else mode
                sp = parse_s_mode(mode)                    # [v12-eval]: thang / ngưỡng S̃ tạm thời
                gt_m.s_norm_eval, gt_m.s_thr = (sp if sp is not None else (None, 0.0))
                if sp is not None:
                    MODE['value'] = 'normal'
                # [v6]: chế độ ablation của RRM (chỉ có tác dụng với checkpoint có RRM)
                if getattr(gr_m, 'use_rrm', False):
                    gr_m.rrm.mode = {'rrm0': 'off', 'rrmmean': 'mean'}.get(mode, 'normal')
                CAPTURE.clear()
                with torch.no_grad():
                    R = gr_m(image)
                    out, *_ = gt_m(image, R)
                    if mode == 'tta':                      # lật ngang, chạy lại, lật về rồi lấy trung bình
                        imf = torch.flip(image, dims=[3])
                        outf, *_ = gt_m(imf, gr_m(imf))
                        out = (out + torch.flip(outf, dims=[3])) / 2
                out_img = index.tensor2im(out)
                _, psnr, ssim = index.quality_assess(out_img, img_gt)
                rows.append({
                    'dataset': ds_name, 'image': name, 'model': model_name, 'mode': mode,
                    'psnr': psnr, 'ssim': ssim,
                    'psnr_strong': masked_psnr(out_img, img_gt, strong),
                    'psnr_band': masked_psnr(out_img, img_gt, band),
                    'psnr_weak': masked_psnr(out_img, img_gt, weak),
                    'frac_strong': float(strong.mean()),
                    # [3 vùng theo ngưỡng paper]: none (<ξ) | mid (ξ..ϕ) | heavy (>=ϕ)
                    'psnr_none': masked_psnr(out_img, img_gt, b0),
                    'psnr_mid': masked_psnr(out_img, img_gt, b1),
                    'psnr_heavy': masked_psnr(out_img, img_gt, b2),
                    'frac_none': float(b0.mean()), 'frac_mid': float(b1.mean()), 'frac_heavy': float(b2.mean()),
                })
                rows[-1]['gain'], rows[-1]['psnr_affine'] = intensity_stats(out_img, img_gt)   # [v8]
                # [v5]: ghi lại a, b của GIC (trung bình 3 kênh) để phân tích
                g = getattr(gt_m, 'gic', None) if getattr(gt_m, 'use_gic', False) else None
                rows[-1]['gic_a'] = float(g.last[0].mean()) if g is not None and g.last is not None else float('nan')
                rows[-1]['gic_b'] = float(g.last[1].mean()) if g is not None and g.last is not None else float('nan')
                # [v6]: hệ số g trung bình của RRM
                rm = getattr(gr_m, 'rrm', None) if getattr(gr_m, 'use_rrm', False) else None
                rows[-1]['rrm_g'] = rm.stats[0] if rm is not None and rm.stats is not None and rm.mode != 'off' else float('nan')
                if args.save_images and mode == 'normal':
                    cv2.imwrite(os.path.join(img_dir, f'{name}_{model_name}.png'), out_img)
                    if args.save_r:   # [NATURE]: R̂ của G_R (chỉ 3 kênh màu)
                        cv2.imwrite(os.path.join(img_dir, f'{name}_{model_name}_R.png'), index.tensor2im(R[:, :3]))
                if args.save_maps and models[model_name][0].use_sacm and mode == 'normal':
                    ver = models[model_name][0].sacm_version_tag
                    save_maps(os.path.join(map_dir, f'{name}_maps_{model_name}.png'), img_in, ver)
            print(f'  {name}: ' + ' | '.join(
                f"{r['model']}/{r['mode']} {r['psnr']:.2f}" for r in rows[-len(runs):]))

    # ----- Real45: không có GT -> chỉ lưu ảnh kết quả để so sánh bằng mắt (như paper)
    if args.real45 and os.path.isdir(args.real45):
        r45_dir = os.path.join(args.real45, 'blended') if os.path.isdir(os.path.join(args.real45, 'blended')) else args.real45
        out45 = os.path.join(args.out_dir, 'images', 'real45')
        os.makedirs(out45, exist_ok=True)
        to_tensor = transforms.ToTensor()
        names45 = sorted(f for f in os.listdir(r45_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')))
        print(f'\n=== real45 (không GT, chỉ xuất ảnh): {len(names45)} ảnh')
        for f in names45:
            img = cv2.imread(os.path.join(r45_dir, f))
            x = to_tensor(img).unsqueeze(0).to(device)
            stem = os.path.splitext(f)[0]
            cv2.imwrite(os.path.join(out45, f'{stem}_input.png'), img)
            for model_name in models:
                MODE['value'] = 'normal'
                gt_m, gr_m = models[model_name]
                gt_m.s_norm_eval, gt_m.s_thr = None, 0.0   # [v12-eval]: Real45 luôn dùng thang đã train
                with torch.no_grad():
                    R = gr_m(x)
                    out, *_ = gt_m(x, R)
                cv2.imwrite(os.path.join(out45, f'{stem}_{model_name}.png'), index.tensor2im(out))
                cv2.imwrite(os.path.join(out45, f'{stem}_{model_name}_R.png'), index.tensor2im(R))
        print(f'Đã lưu ảnh Real45 vào: {out45}')

    tag = '_'.join(models.keys())
    out_csv = os.path.join(args.out_dir, f'per_image_{tag}.csv')
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f'Đã lưu: {out_csv}')
    return rows


def load_rows(paths):
    rows = []
    for pth in [x.strip() for x in paths.split(',') if x.strip()]:
        with open(pth, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                for k in list(r.keys()):
                    if k.startswith(('psnr', 'ssim', 'frac', 'gic_', 'rrm_', 'gain')):
                        r[k] = float(r[k]) if r[k] not in ('', 'nan', None) else float('nan')
                rows.append(r)
        print(f'Đã đọc: {pth}')
    return rows


def summarize(rows):
    # ----- tổng hợp
    groups = defaultdict(list)
    for r in rows:
        groups[(r['dataset'], r['model'], r['mode'])].append(r)
        # [NATURE]: ALL giữ đúng 4 tập (474 ảnh) để so được với các bản trước; nature20 báo riêng
        if r['dataset'] != 'nature20':
            groups[('ALL', r['model'], r['mode'])].append(r)
    metrics = ['psnr', 'ssim', 'psnr_strong', 'psnr_band', 'psnr_weak']
    if 'psnr_heavy' in rows[0]:
        metrics += ['psnr_none', 'psnr_mid', 'psnr_heavy', 'frac_none', 'frac_mid', 'frac_heavy']
    if 'gain' in rows[0]:
        metrics += ['gain', 'psnr_affine']
    summ = []
    for (ds, m, mode), rs in groups.items():
        d = {'dataset': ds, 'model': m, 'mode': mode, 'n': len(rs)}
        for k in metrics:
            d[k] = float(np.nanmean([r[k] for r in rs]))
        summ.append(d)
    order = {'real20': 0, 'sir_wild': 1, 'sir_solid': 2, 'sir_postcard': 3, 'nature20': 4, 'ALL': 5}
    summ.sort(key=lambda d: (order.get(d['dataset'], 9), d['model'], d['mode']))
    with open(os.path.join(args.out_dir, 'summary.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)

    print('\n' + '=' * 96)
    print(f"{'dataset':<13}{'model/mode':<16}{'n':>4}{'PSNR':>9}{'SSIM':>8}{'strong':>9}{'band':>9}{'weak':>9}")
    for d in summ:
        print(f"{d['dataset']:<13}{d['model'] + '/' + d['mode']:<16}{d['n']:>4}{d['psnr']:>9.3f}{d['ssim']:>8.4f}"
              f"{d['psnr_strong']:>9.3f}{d['psnr_band']:>9.3f}{d['psnr_weak']:>9.3f}")
    if 'gain' in metrics:
        print('\n[v8] Cường độ: gain = mean(T̂)/mean(T) (1.0 = đúng), psnr_affine = PSNR nếu sửa hết lỗi sáng/tối')
        for d in summ:
            print(f"{d['dataset']:<13}{d['model'] + '/' + d['mode']:<16}gain {d['gain']:.4f} | psnr {d['psnr']:.3f} -> affine {d['psnr_affine']:.3f} (+{d['psnr_affine'] - d['psnr']:.3f})")
    if 'psnr_heavy' in metrics:
        print(f"\n3 vùng theo ngưỡng paper ({args.bins}) trên |I - T|: PSNR (tỉ lệ pixel)")
        print(f"{'dataset':<13}{'model/mode':<16}{'none <ξ':>18}{'mid':>18}{'heavy >=ϕ':>18}")
        for d in summ:
            print(f"{d['dataset']:<13}{d['model'] + '/' + d['mode']:<16}"
                  f"{d['psnr_none']:>9.3f} ({d['frac_none']*100:4.1f}%)"
                  f"{d['psnr_mid']:>9.3f} ({d['frac_mid']*100:4.1f}%)"
                  f"{d['psnr_heavy']:>9.3f} ({d['frac_heavy']*100:4.1f}%)")

    # ----- Wilcoxon theo cặp: SACM normal vs Full loss
    lines = []
    try:
        from scipy.stats import wilcoxon
        by = {(r['dataset'], r['image'], r['model'], r['mode']): r for r in rows}
        REF = args.ref
        others = sorted({r['model'] for r in rows if r['model'] != REF})
        for other in others:
          lines.append(f'--- {other}/normal vs {REF} ---')
          for ds in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard', 'nature20', 'ALL']:
            for k in metrics:
                a, b = [], []
                for (d, img, m, mode), r in by.items():
                    if m != REF or mode != 'normal' or (ds != 'ALL' and d != ds) or (ds == 'ALL' and d == 'nature20'):
                        continue
                    s = by.get((d, img, other, 'normal'))
                    if s is not None and not np.isnan(r[k]) and not np.isnan(s[k]):
                        a.append(s[k]); b.append(r[k])
                if len(a) < 5:
                    continue
                diff = np.array(a) - np.array(b)
                if np.allclose(diff, 0):
                    continue
                p = wilcoxon(a, b).pvalue
                lines.append(f"{ds:<13}{k:<12} n={len(a):<4} mean diff ({other} - {REF}) = {diff.mean():+.4f}  "
                             f"{other} tốt hơn ở {(diff > 0).mean() * 100:5.1f}% ảnh  p = {p:.4g}"
                             + ('  *' if p < 0.05 else ''))
    except ImportError:
        lines.append('Không có scipy: pip install scipy')
    txt = '\n'.join(lines)
    print(f'\nWilcoxon (từng model/normal vs {args.ref}), * = p < 0.05\n' + txt)
    with open(os.path.join(args.out_dir, 'wilcoxon.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print(f'\nĐã lưu kết quả vào: {args.out_dir}')


if __name__ == '__main__':
    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_rows(args.merge) if args.merge else run_models()
    summarize(rows)
