# -*- coding: utf-8 -*-
"""
diag_decoder.py - Chẩn đoán decoder G_T của RAGNet (KHÔNG train, chỉ suy luận).

Đo 2 giả thuyết cho từng checkpoint:
  (1) Lệch cường độ toàn cục (do BatchNorm track_running_stats=False = InstanceNorm):
      - bias_*      : trung bình có dấu (T_hat - T) theo thang 0..255 (toàn ảnh / vùng mạnh / vùng yếu)
      - psnr_shift  : PSNR sau khi trừ lệch trung bình từng kênh (chỉ sửa độ sáng)
      - psnr_affine : PSNR sau khi khớp a*T_hat + b từng kênh (sửa độ sáng + độ tương phản)
      -> gain = psnr_affine - psnr lớn hơn hẳn pretrain (nhất là Solid) => giả thuyết đúng.
      (a, b tính TỪ GT -> chỉ để CHẨN ĐOÁN, không dùng làm kết quả.)
  (2) Chuẩn hoá partial conv trộn 2 nửa mask: mask_avg = mean_kênh(AvgPool3x3([mask_e, mask_d]))
      - mavg_L{k}_strong / mavg_L{k}_weak : mask_avg trung bình trong vùng mạnh / yếu ở tầng k
      -> hệ số phóng đại 1/mask_avg ở vùng mạnh >> vùng yếu => đặc trưng vùng mạnh bị nhân lên.

Đặt cùng thư mục với train.py (code v3), chạy:
  python diag_decoder.py --ckpt pretrain=<pretrain.pth> --ckpt v2=<epoch_006.pth> --out_dir ./diag
"""
import os
import csv
import argparse
import warnings
from collections import defaultdict
warnings.filterwarnings('ignore', category=RuntimeWarning)   # nanmean trên vùng rỗng

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

from models.GT import GT_Model
from models.GR import GR_Model
from models.encoder_build import encoder
from models.semantic_prior import detect_backbone   # [v4]
from models.gic import detect_gic                    # [v5]
from models.rrm import detect_rrm                    # [v6]
from models.rlh import detect_rlh, detect_loc        # [v8]
from models.band_sacm import detect_v9               # [v9]
from models.rgain import detect_rgain                # [v10]

parser = argparse.ArgumentParser('Chẩn đoán decoder RAGNet')
parser.add_argument('--ckpt', action='append', default=[],
                    help='tên=đường_dẫn, lặp lại nhiều lần. Vd: --ckpt pretrain=/.../pretrain.pth')
parser.add_argument('--search_root', default='/kaggle/input')
parser.add_argument('--out_dir', default='./diag')
parser.add_argument('--strong_thr', default=0.1, type=float)
parser.add_argument('--band', default=15, type=int)
parser.add_argument('--max_per_set', default=0, type=int, help='0 = tất cả ảnh; >0 = chạy thử nhanh')
args = parser.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ----------------------------------------------------------------------------- dữ liệu (giống eval_compare)
def find_dir(name, parent_hint=None):
    for root, dirs, _ in os.walk(args.search_root):
        base = os.path.basename(root.rstrip('/'))
        if base == name and (parent_hint is None or parent_hint in root) \
                and 'blended' in dirs and 'transmission_layer' in dirs:
            return root
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


TESTSETS = [('real20', find_dir('real20'), True),
            ('sir_wild', find_dir('withgt', 'WildSceneDataset') or find_dir('WildSceneDataset'), False),
            ('sir_solid', find_dir('SolidObjectDataset'), False),
            ('sir_postcard', find_dir('PostcardDataset'), False)]
to_tensor = transforms.ToTensor()


def load_pair(path, name, resize):
    b = cv2.imread(os.path.join(path, 'blended', name))
    t = cv2.imread(os.path.join(path, 'transmission_layer', name))
    if resize:   # Real20: cạnh ngắn 300 px như test.py gốc
        h, w = t.shape[:2]
        if h >= w:
            nw, nh = 300, round(300 / w * h)
        else:
            nh, nw = 300, round(300 / h * w)
        b = cv2.resize(np.float32(b), (nw, nh), cv2.INTER_CUBIC) / 255.0
        t = cv2.resize(np.float32(t), (nw, nh), cv2.INTER_CUBIC) / 255.0
    return to_tensor(b).unsqueeze(0), to_tensor(t).unsqueeze(0)


def to_u8(x):
    # giống utils.index.tensor2im: [0,1] -> uint8 HWC (BGR)
    return np.clip(x[0].detach().cpu().float().numpy().transpose(1, 2, 0) * 255.0, 0, 255).round().astype(np.uint8)


# ----------------------------------------------------------------------------- model
def read_ckpt(p):
    ck = torch.load(p, map_location='cpu', weights_only=False)
    if 'GT_state' not in ck and 'state_dict_T' in ck:
        ck = {'GT_state': ck['state_dict_T'], 'GR_state': ck['state_dict_R']}
    return ck


def build(p):
    ck = read_ckpt(p)
    use_sacm = any('.sacm.' in k for k in ck['GT_state'])
    ver = 'v2' if any('head_mask' in k for k in ck['GT_state']) else 'v1'
    bb_t, bb_r = detect_backbone(ck['GT_state']), detect_backbone(ck['GR_state'])
    use_gic, gic_use_r = detect_gic(ck['GT_state'])
    gt = GT_Model(encoder(), encoder(), use_sacm=use_sacm, sacm_version=ver,
                  use_prior=bb_t is not None, prior_backbone=bb_t or 'maxvit', prior_pretrained=False,
                  use_gic=use_gic, gic_use_r=gic_use_r, use_loc=detect_loc(ck['GT_state']),
                  **detect_v9(ck['GT_state']), **detect_rgain(ck['GT_state'])).to(device)
    use_tb = any(k.startswith('tb') for k in ck['GR_state'])
    tb_blocks = len({k.split('.')[2] for k in ck['GR_state'] if k.startswith('tb4.blocks.')}) if use_tb else 1
    gr = GR_Model(encoder(), use_tb=use_tb, tb_blocks=tb_blocks,
                  use_prior=bb_r is not None, prior_backbone=bb_r or 'maxvit', prior_pretrained=False,
                  use_rrm=detect_rrm(ck['GR_state']), use_rlh=detect_rlh(ck['GR_state'])).to(device)
    gt.bind_gr(gr)   # [v8]
    gt.load_state_dict(ck['GT_state'], strict=True)
    gr.load_state_dict(ck['GR_state'], strict=True)
    gt.eval(); gr.eval()
    # hook lấy mask_avg ở 4 tầng: pooling(mask) -> mean theo kênh
    cap = {}
    for lv, blk in enumerate([gt.upy1, gt.upy2, gt.upy3, gt.upy4], 1):   # L1 = sâu nhất (1/8)
        def hook(m, inp, out, lv=lv):
            cap[lv] = out.mean(1, keepdim=True).detach()
        blk.pooling.register_forward_hook(hook)
    print(f'Loaded {p} (sacm={use_sacm}, ver={ver}, tb={use_tb}, gic={use_gic})')
    return gt, gr, cap


# ----------------------------------------------------------------------------- đo
def regions(img_in, img_gt):
    d = np.abs(img_in.astype(np.float32) - img_gt.astype(np.float32)).mean(2) / 255.0
    d = cv2.GaussianBlur(d, (0, 0), 3)
    strong = (d > args.strong_thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.band + 1,) * 2)
    band = cv2.dilate(strong, k) - strong
    weak = 1 - strong - band
    return strong.astype(bool), weak.astype(bool)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 100.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def corrected(out, gt, mode):
    o, g = out.astype(np.float64), gt.astype(np.float64)
    res = np.empty_like(o)
    for c in range(3):
        x, y = o[..., c].ravel(), g[..., c].ravel()
        if mode == 'shift':
            res[..., c] = o[..., c] + (y.mean() - x.mean())
        else:
            A = np.stack([x, np.ones_like(x)], 1)
            a, b = np.linalg.lstsq(A, y, rcond=None)[0]
            res[..., c] = a * o[..., c] + b
    return np.clip(res, 0, 255)


def masked_mean(m, region):
    return float(m[region].mean()) if region.any() else float('nan')


rows = []
models = {}
for item in args.ckpt:
    name, path = item.split('=', 1)
    models[name] = build(path)

for ds, path, resize in TESTSETS:
    if not path:
        print(f'[BỎ QUA] không thấy {ds}')
        continue
    names = sorted(os.listdir(os.path.join(path, 'blended')))
    if args.max_per_set > 0:
        names = names[:args.max_per_set]
    print(f'=== {ds}: {len(names)} ảnh')
    for nm in names:
        img, gt_t = load_pair(path, nm, resize)
        img = img.to(device)
        img_in, img_gt = to_u8(img), to_u8(gt_t)
        strong, weak = regions(img_in, img_gt)
        for mname, (gt_m, gr_m, cap) in models.items():
            cap.clear()
            with torch.no_grad():
                out, *_ = gt_m(img, gr_m(img))
            o = to_u8(out)
            diff = o.astype(np.float64).mean(2) - img_gt.astype(np.float64).mean(2)   # lệch độ sáng có dấu
            r = {'dataset': ds, 'image': os.path.splitext(nm)[0], 'model': mname,
                 'psnr': psnr(o, img_gt),
                 'psnr_shift': psnr(corrected(o, img_gt, 'shift'), img_gt),
                 'psnr_affine': psnr(corrected(o, img_gt, 'affine'), img_gt),
                 'bias_all': float(diff.mean()),
                 'bias_strong': masked_mean(diff, strong),
                 'bias_weak': masked_mean(diff, weak),
                 'absbias_ch': float(np.abs(o.astype(np.float64).mean((0, 1)) - img_gt.astype(np.float64).mean((0, 1))).mean()),
                 'frac_strong': float(strong.mean())}
            for lv, m in cap.items():
                h, w = m.shape[-2:]
                s = F.interpolate(torch.from_numpy(strong.astype(np.float32))[None, None], size=(h, w), mode='area')[0, 0].numpy() > 0.5
                wk = F.interpolate(torch.from_numpy(weak.astype(np.float32))[None, None], size=(h, w), mode='area')[0, 0].numpy() > 0.5
                mm = m[0, 0].cpu().numpy()
                r[f'mavg_L{lv}_strong'] = masked_mean(mm, s)
                r[f'mavg_L{lv}_weak'] = masked_mean(mm, wk)
            rows.append(r)

os.makedirs(args.out_dir, exist_ok=True)
keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0].keys()).index(k) if k in rows[0] else 99)
with open(os.path.join(args.out_dir, 'diag_per_image.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

# ----------------------------------------------------------------------------- tóm tắt
g = defaultdict(list)
for r in rows:
    g[(r['dataset'], r['model'])].append(r)
    if r['dataset'] != 'real20':
        g[('SIR2', r['model'])].append(r)
print('\n' + '=' * 110)
print(f"{'tập':<13}{'model':<10}{'PSNR':>8}{'+shift':>8}{'+affine':>9}{'gain':>7}"
      f"{'bias':>8}{'b_mạnh':>8}{'b_yếu':>8}{'|b|kênh':>8}")
for (ds, m), rs in sorted(g.items()):
    mean = lambda k: float(np.nanmean([x.get(k, np.nan) for x in rs]))
    print(f"{ds:<13}{m:<10}{mean('psnr'):>8.3f}{mean('psnr_shift'):>8.3f}{mean('psnr_affine'):>9.3f}"
          f"{mean('psnr_affine') - mean('psnr'):>7.3f}{mean('bias_all'):>8.2f}{mean('bias_strong'):>8.2f}"
          f"{mean('bias_weak'):>8.2f}{mean('absbias_ch'):>8.2f}")
print('\nmask_avg (vùng mạnh / vùng yếu) theo tầng, L1 = sâu nhất. Hệ số phóng đại = 1/mask_avg')
for (ds, m), rs in sorted(g.items()):
    mean = lambda k: float(np.nanmean([x.get(k, np.nan) for x in rs]))
    print(f"{ds:<13}{m:<10}" + ''.join(
        f"  L{lv}: {mean(f'mavg_L{lv}_strong'):.3f}/{mean(f'mavg_L{lv}_weak'):.3f}" for lv in (1, 2, 3, 4)))
print(f"\nĐã lưu: {os.path.join(args.out_dir, 'diag_per_image.csv')}")
