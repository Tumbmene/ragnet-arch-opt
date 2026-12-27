# -*- coding: utf-8 -*-
"""
mhat_oracle_test.py - Chứng minh nguyên nhân: M̂ bật nhầm ở vùng sạch có GÂY RA việc trừ nhầm / tối ảnh không? KHÔNG train.

Mỗi ảnh: chạy G_R một lần (lấy R̂ và M̂), rồi chạy G_T nhiều lần với M̂ bị thay:
  normal     : M̂ của mô hình
  oracle_cur : nhãn 'cur' tính từ GT (đúng thứ RLH được dạy để đoán)
  oracle_s03 : nhãn 's03' tính từ GT (chọn lọc hơn, phủ ít hơn)
  zero_clean : M̂ của mô hình, đặt = 0 ở vùng SẠCH theo GT (|I − T| làm mượt < --clean_thr)
  sharpen    : M̂² (hạ các giá trị lưng chừng, giữ vùng chắc chắn)
  zero       : M̂ = 0 mọi nơi (chỉ dùng head "ngoài vùng phản xạ")
  one        : M̂ = 1 mọi nơi (chỉ dùng head "trong vùng phản xạ")
oracle_* và zero_clean dùng GT -> chỉ là phép chẩn đoán / mức trần, KHÔNG phải kết quả công bố.

Đầu ra (--out_dir): per_image_mhat.csv, summary.txt (bảng + Δ so với normal + Wilcoxon + gain, Δaffine, vùng)
"""
import os
import csv
import argparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

from models.GT import GT_Model
from models.GR import GR_Model
from models.encoder_build import encoder
from models.semantic_prior import detect_backbone
from models.gic import detect_gic
from models.rrm import detect_rrm
from models.rlh import detect_rlh, detect_loc, detect_rlh_lap, detect_rlh_out, loc_label
from models.band_sacm import detect_v9
from models.rgain import detect_rgain
from models.trate import detect_trate      # [v9gT]
from models.strength import detect_strength, detect_strength_norm
from utils import index

p = argparse.ArgumentParser('Thay M̂ lúc suy luận')
p.add_argument('--ckpt', required=True)
p.add_argument('--name', default='v9gn')
p.add_argument('--modes', default='normal,oracle_cur,oracle_s03,zero_clean,sharpen,zero,one')
p.add_argument('--clean_thr', default=0.01, type=float)
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--real20', default=''); p.add_argument('--wild', default='')
p.add_argument('--solid', default=''); p.add_argument('--postcard', default='')
p.add_argument('--bins', default='0.01,0.3')
p.add_argument('--out_dir', default='./mhat_oracle')
p.add_argument('--num_workers', default=2, type=int)
args = p.parse_args()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(args.out_dir, exist_ok=True)


def find_dir(name, hint=None):
    for root, dirs, _ in os.walk(args.search_root):
        if os.path.basename(root.rstrip('/')) == name and (hint is None or hint in root) and 'blended' in dirs and 'transmission_layer' in dirs:
            return root
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


TESTSETS = [
    ('real20', args.real20 or find_dir('real20'), True),
    ('sir_wild', args.wild or find_dir('withgt', 'WildSceneDataset') or find_dir('WildSceneDataset'), False),
    ('sir_solid', args.solid or find_dir('SolidObjectDataset'), False),
    ('sir_postcard', args.postcard or find_dir('PostcardDataset'), False),
]


class TestDataset(Dataset):
    def __init__(self, path, resize):
        self.b_dir, self.t_dir = os.path.join(path, 'blended'), os.path.join(path, 'transmission_layer')
        self.names, self.resize, self.tt = sorted(os.listdir(self.b_dir)), resize, transforms.ToTensor()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        b, t = cv2.imread(os.path.join(self.b_dir, n)), cv2.imread(os.path.join(self.t_dir, n))
        if self.resize:
            h, w = t.shape[:2]
            nw, nh = (300, round(300 / w * h)) if h >= w else (round(300 / h * w), 300)
            b = cv2.resize(np.float32(b), (nw, nh), cv2.INTER_CUBIC) / 255.0
            t = cv2.resize(np.float32(t), (nw, nh), cv2.INTER_CUBIC) / 255.0
        return self.tt(b), self.tt(t), n


def load(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    S_T, S_R = ck['GT_state'], ck['GR_state']
    assert detect_loc(S_T), 'Checkpoint không dùng M̂ trong G_T'
    bb_t, bb_r = detect_backbone(S_T), detect_backbone(S_R)
    use_gic, gic_use_r = detect_gic(S_T)
    st_r, st_t = detect_strength(S_R, S_T)
    if st_t and 's_norm' not in S_T:
        S_T['s_norm'] = torch.tensor(0.3)
    version = 'v2' if any('head_mask' in k for k in S_T) else 'v1'
    gt = GT_Model(encoder(), encoder(), use_sacm=True, sacm_version=version,
                  use_prior=bb_t is not None, prior_backbone=bb_t or 'maxvit', prior_pretrained=False,
                  use_gic=use_gic, gic_use_r=gic_use_r, use_loc=True,
                  **detect_v9(S_T), **detect_rgain(S_T), **detect_trate(S_T), use_strength=st_t,
                  strength_norm=detect_strength_norm(S_T), band_loc=detect_rlh_out(S_R) == 2).to(dev)
    use_tb = any(k.startswith('tb') for k in S_R)
    tb_blocks = len({k.split('.')[2] for k in S_R if k.startswith('tb4.blocks.')}) if use_tb else 1
    gr = GR_Model(encoder(), use_tb=use_tb, tb_blocks=tb_blocks,
                  use_prior=bb_r is not None, prior_backbone=bb_r or 'maxvit', prior_pretrained=False,
                  use_rrm=detect_rrm(S_R), use_rlh=detect_rlh(S_R), use_strength=st_r,
                  rlh_lap=detect_rlh_lap(S_R), rlh_out=detect_rlh_out(S_R)).to(dev)
    gt.bind_gr(gr)
    gt.load_state_dict(S_T, strict=True); gr.load_state_dict(S_R, strict=True)
    gt.eval(); gr.eval()
    print(f'Loaded {path}  epoch={ck.get("epoch", "?")}  rlh_out={detect_rlh_out(S_R)}')
    return gt, gr


def make_loc(mode, m, I, T):
    """m: M̂ (B, n, H, W) của mô hình. Trả về M̂ thay thế cùng shape."""
    n = m.shape[1]
    if mode == 'normal':
        return m
    if mode in ('oracle_cur', 'oracle_s03'):
        lab = loc_label(I, T, None, mode=mode.split('_')[1])
        return lab.expand(-1, n, -1, -1).contiguous()
    if mode == 'zero_clean':
        d = (I - T).abs().mean(1, keepdim=True)
        k = 19
        g = torch.arange(k, device=I.device, dtype=I.dtype) - k // 2
        g = torch.exp(-g ** 2 / (2 * 3.0 ** 2)); g = g / g.sum()
        d = F.conv2d(F.pad(d, (k // 2, k // 2, 0, 0), mode='reflect'), g.view(1, 1, 1, k))
        d = F.conv2d(F.pad(d, (0, 0, k // 2, k // 2), mode='reflect'), g.view(1, 1, k, 1))
        return m * (d >= args.clean_thr).to(m.dtype)
    if mode == 'sharpen':
        return m * m
    if mode.startswith('thr'):                     # thr05 / thr10 / thr20: m' = clamp((m - τ) / (1 - τ)), KHÔNG dùng GT
        tau = int(mode[3:]) / 100.0
        return ((m - tau) / (1.0 - tau)).clamp(0.0, 1.0)
    if mode == 'zero':
        return torch.zeros_like(m)
    if mode == 'one':
        return torch.ones_like(m)
    raise ValueError(mode)


def bin_masks(img_in, img_gt):
    lo, hi = [float(x) for x in args.bins.split(',')]
    d = cv2.GaussianBlur(np.abs(img_in.astype(np.float32) - img_gt.astype(np.float32)).mean(2) / 255.0, (0, 0), 3)
    return d < lo, (d >= lo) & (d < hi), d >= hi


def masked_psnr(a, b, m):
    if m.sum() == 0:
        return float('nan')
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2)[m].mean()
    return 100.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def intensity_stats(out, gt):
    o, g = out.astype(np.float64), gt.astype(np.float64)
    gain = float(o.mean() / max(g.mean(), 1e-6))
    fit = np.empty_like(o)
    for c in range(o.shape[2]):
        A = np.stack([o[..., c].ravel(), np.ones(o[..., c].size)], 1)
        coef, *_ = np.linalg.lstsq(A, g[..., c].ravel(), rcond=None)
        fit[..., c] = np.clip(A @ coef, 0, 255).reshape(o.shape[:2])
    mse = ((fit - g) ** 2).mean()
    return gain, (100.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse)))


def main():
    gt_m, gr_m = load(args.ckpt)
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    rows = []
    for ds, path, resize in TESTSETS:
        if not path or not os.path.isdir(path):
            print(f'[BỎ QUA] {ds}')
            continue
        print(f'\n=== {ds}: {path}')
        for image, tgt, name in DataLoader(TestDataset(path, resize), batch_size=1, num_workers=args.num_workers):
            name = os.path.splitext(name[0])[0]
            image, tgt = image.to(dev), tgt.to(dev)
            img_in, img_gt = index.tensor2im(image), index.tensor2im(tgt)
            b0, b1, b2 = bin_masks(img_in, img_gt)
            with torch.no_grad():
                R = gr_m(image)
                m = gr_m.last_loc.clone()
                for mode in modes:
                    loc = make_loc(mode, m, image, tgt)
                    out, *_ = gt_m(image, R, loc=loc)
                    o = index.tensor2im(out)
                    _, ps, ss = index.quality_assess(o, img_gt)
                    gain, paff = intensity_stats(o, img_gt)
                    lc = F.interpolate(loc[:, :1].float(), size=image.shape[-2:], mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
                    lc_none = float(lc[b0].mean()) if (b0.shape == lc.shape and b0.any()) else float('nan')
                    rows.append(dict(dataset=ds, image=name, model=args.name, mode=mode, psnr=ps, ssim=ss,
                                     gain=gain, psnr_affine=paff, loc_mean=float(loc[:, :1].mean()), loc_none=lc_none,
                                     psnr_none=masked_psnr(o, img_gt, b0), psnr_mid=masked_psnr(o, img_gt, b1),
                                     psnr_heavy=masked_psnr(o, img_gt, b2)))
            print(f'  {name}: ' + ' | '.join(f"{r['mode']} {r['psnr']:.2f}" for r in rows[-len(modes):]))
    with open(os.path.join(args.out_dir, 'per_image_mhat.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summarize(rows, modes)


def summarize(rows, modes):
    import pandas as pd
    from scipy.stats import wilcoxon
    df = pd.DataFrame(rows)
    lines = []
    P = lines.append
    sets = [s for s in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard'] if s in set(df.dataset)]
    groups = {s: df[df.dataset == s] for s in sets}
    groups['ALL474'] = df
    groups['SIR2'] = df[df.dataset != 'real20']
    P('PSNR / SSIM theo chế độ thay M̂')
    P(pd.DataFrame({m: {g: f"{d[d['mode'] == m].psnr.mean():.3f}/{d[d['mode'] == m].ssim.mean():.4f}" for g, d in groups.items()} for m in modes}).T.to_string())
    key = ['dataset', 'image']
    ref = df[df['mode'] == 'normal'].set_index(key)
    for g, d in groups.items():
        P(f'\n--- {g}: Δ so với normal (* = Wilcoxon p < 0.05)')
        P(f"{'mode':11s} {'M̂ mean':>7s} {'M̂ sạch':>7s} {'ΔPSNR':>7s} {'tốt hơn':>8s} {'p':>8s} {'gain':>6s} {'Δaffine':>8s} {'Δnone':>7s} {'Δmid':>7s} {'Δheavy':>7s}")
        r0 = ref.loc[ref.index.intersection(d.set_index(key).index)]
        for m in modes:
            o = d[d['mode'] == m].set_index(key).loc[r0.index]
            dl = o.psnr.values - r0.psnr.values
            pv = wilcoxon(o.psnr.values, r0.psnr.values).pvalue if (m != 'normal' and not np.allclose(dl, 0) and len(dl) >= 5) else float('nan')
            P(f"{m:11s} {o.loc_mean.mean():7.3f} {np.nanmean(o.loc_none):7.3f} {dl.mean():+7.3f} {(dl > 0).mean() * 100:7.1f}% {pv:8.3g} {o.gain.mean():6.3f} "
              f"{(o.psnr_affine - r0.psnr_affine).mean():+8.3f} {np.nanmean(o.psnr_none - r0.psnr_none):+7.2f} "
              f"{np.nanmean(o.psnr_mid - r0.psnr_mid):+7.2f} {np.nanmean(o.psnr_heavy - r0.psnr_heavy):+7.2f}" + ('  *' if pv < 0.05 else ''))
    txt = '\n'.join(lines)
    print('\n' + txt)
    open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8').write(txt)


if __name__ == '__main__':
    main()
