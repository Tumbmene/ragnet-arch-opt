# -*- coding: utf-8 -*-
"""
oracle_band.py - R̂ cần nhân bao nhiêu ở từng dải tần? (không train, dùng đáp án T để tính "hệ số lý tưởng")

1) ĐO: tách R̂ và phản xạ thật Rt = clamp(I - T) bằng Haar 3 tầng TRÊN ẢNH:
      LL3 (1/8, phần mượt / độ mạnh nền) | H3 (1/8) | H2 (1/4) | H1 (1/2, nét mảnh)
   Hệ số lý tưởng mỗi dải: g* = độ lớn dải của Rt / độ lớn dải của R̂ (lấy trung bình theo ô 8x8 rồi làm mượt).
   Thống kê trung vị g* trong vùng mạnh / đậm / yếu, theo từng tập.

2) THỬ (G_T giữ nguyên, chỉ thay R̂ đưa vào G_T):
      base       : R̂ gốc (= mô hình như đang có)
      all        : nhân CẢ R̂ với g* của LL3 (cùng hệ số mọi dải) - giống ý tưởng RRM v6
      ll         : chỉ LL3 × g*_LL, các dải chi tiết giữ nguyên
      band       : mỗi dải × g* riêng (biên rộng: LL [0.5,3], H [0.5,2])
      band_safe  : như band nhưng khoá dải chi tiết (H3 [0.5,2], H2 [0.7,1.5], H1 [0.8,1.2])
      band_in    : band_safe nhưng chỉ trong M̂ (ngoài vùng phản xạ giữ R̂ gốc)
      const_in   : hệ số HẰNG theo dải (trung vị g* vùng mạnh của cả tập) nhân trong M̂ - không cần đáp án lúc chạy
   Đo PSNR toàn ảnh / vùng mạnh / vùng đậm / vùng yếu + sai số có dấu vùng mạnh.

Dùng:
  python oracle_band.py --ckpt <v9 epoch_006.pth> --out_dir ./oracle_band
"""
import os
import sys
import csv
import argparse
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True, help='checkpoint dùng làm nền (v9 epoch_006)')
p.add_argument('--out_dir', default='./oracle_band')
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--sets', default='real20,sir_wild,sir_solid,sir_postcard')
p.add_argument('--max_per_set', default=0, type=int)
args = p.parse_args()

_argv = sys.argv
sys.argv = [_argv[0], '--search_root', args.search_root]
import eval_compare as EC                                   # noqa: E402
sys.argv = _argv
from models.band_sacm import haar_dwt, haar_idwt            # noqa: E402
from utils import index                                     # noqa: E402

device = EC.device
BANDS = ('LL3', 'H3', 'H2', 'H1')
LEVEL = {'LL3': 3, 'H3': 3, 'H2': 2, 'H1': 1}               # tầng Haar của mỗi dải
WIDE = {'LL3': (0.5, 3.0), 'H3': (0.5, 2.0), 'H2': (0.5, 2.0), 'H1': (0.5, 2.0)}
SAFE = {'LL3': (0.5, 3.0), 'H3': (0.5, 2.0), 'H2': (0.7, 1.5), 'H1': (0.8, 1.2)}
VARIANTS = ('base', 'all', 'll', 'band', 'band_safe', 'band_in', 'const_in')


def pad8(x):
    H, W = x.shape[-2:]
    ph, pw = (-H) % 8, (-W) % 8
    return (F.pad(x, (0, pw, 0, ph), mode='replicate') if ph or pw else x), (H, W)


def decompose(x):
    """Haar 3 tầng trên ảnh (B,3,H,W, H,W chia hết 8) -> dict dải. H_k = (LH, HL, HH)."""
    l1 = haar_dwt(x); l2 = haar_dwt(l1[0]); l3 = haar_dwt(l2[0])
    return {'LL3': l3[0], 'H3': l3[1:], 'H2': l2[1:], 'H1': l1[1:]}


def recompose(d):
    l2 = haar_idwt(d['LL3'], *d['H3'])
    l1 = haar_idwt(l2, *d['H2'])
    return haar_idwt(l1, *d['H1'])


def amp(d, b):
    """Độ lớn dải (trung bình kênh màu), quy về thang pixel (chia 2^tầng), đưa về lưới 1/8."""
    k = LEVEL[b]
    a = d[b].clamp(min=0) if b == 'LL3' else torch.stack([t.abs() for t in d[b]], 0).mean(0)
    a = a.mean(1, keepdim=True) / (2 ** k)
    f = 2 ** (3 - k)
    return F.avg_pool2d(a, f) if f > 1 else a


def smooth(a):
    return F.avg_pool2d(F.pad(a, (1, 1, 1, 1), mode='replicate'), 3, stride=1)


def gain_maps(dr, dt, eps=0.01):
    """g* mỗi dải ở lưới 1/8 (chưa kẹp, giới hạn [0.05, 20] để thống kê)."""
    return {b: ((smooth(amp(dt, b)) + eps) / (smooth(amp(dr, b)) + eps)).clamp(0.05, 20.0) for b in BANDS}


def apply(dr, g8, rng=None, inside=None):
    """Nhân từng dải với hệ số (bản đồ 1/8 hoặc số), có thể kẹp và chỉ áp trong M̂ (inside ở 1/8)."""
    out = {}
    for b in BANDS:
        g = g8[b]
        if not torch.is_tensor(g):
            g = torch.full_like(g8['_ref'], float(g))
        if rng is not None:
            g = g.clamp(*rng[b])
        if inside is not None:
            g = 1 + inside * (g - 1)
        size = dr[b].shape[-2:] if b == 'LL3' else dr[b][0].shape[-2:]
        gu = F.interpolate(g, size=size, mode='bilinear', align_corners=False)
        out[b] = dr[b] * gu if b == 'LL3' else tuple(t * gu for t in dr[b])
    return out


def to8(mask, size):
    return F.adaptive_avg_pool2d(torch.from_numpy(mask.astype(np.float32))[None, None].to(device), size)


def psnr(o, t, m=None):
    d = (o.astype(np.float64) - t.astype(np.float64)) ** 2
    if m is not None:
        if m.sum() == 0:
            return np.nan
        d = d[m]
    mse = d.mean()
    return 100.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    os.makedirs(args.out_dir, exist_ok=True)
    gt_m, gr_m = EC.load_models(args.ckpt)
    want = [s.strip() for s in args.sets.split(',') if s.strip()]
    stat_rows, eval_rows = [], []
    for ds_name, ds_path, resize in EC.TESTSETS:
        if ds_name not in want or not ds_path or not os.path.isdir(ds_path):
            continue
        ds = EC.TestDataset(ds_path, resize)
        n = len(ds) if not args.max_per_set else min(len(ds), args.max_per_set)
        print(f'=== {ds_name}: {n} ảnh')
        cache = []
        # ---- lượt 1: đo g* theo dải
        for i in range(n):
            image, tgt, name = ds[i]
            image, tgt = image[None].to(device), tgt[None].to(device)
            img_in, img_gt = index.tensor2im(image), index.tensor2im(tgt)
            strong, band, weak = EC.region_masks(img_in, img_gt)
            b0, b1, heavy = EC.bin_masks(img_in, img_gt)
            if strong.sum() == 0:
                continue
            with torch.no_grad():
                R = gr_m(image)
            loc = getattr(gr_m, 'last_loc', None)
            Rp, (H, W) = pad8(R); Tp, _ = pad8((image - tgt).clamp(0, 1))
            dr, dt = decompose(Rp), decompose(Tp)
            g8 = gain_maps(dr, dt)
            s8 = g8['LL3'].shape[-2:]
            pad_mask = lambda m: np.pad(m, ((0, Rp.shape[-2] - H), (0, Rp.shape[-1] - W)))
            ms, mh, mw = (to8(pad_mask(m), s8) > 0.5 for m in (strong, heavy, weak))
            row = {'dataset': ds_name, 'image': os.path.splitext(name)[0]}
            for b in BANDS:
                for rn, m in (('strong', ms), ('heavy', mh), ('weak', mw)):
                    v = g8[b][m.expand_as(g8[b])]
                    row[f'g_{b}_{rn}'] = float(v.median()) if v.numel() else np.nan
            stat_rows.append(row)
            cache.append((i, strong, weak, heavy))
        const = {b: float(np.nanmedian([r[f'g_{b}_strong'] for r in stat_rows if r['dataset'] == ds_name])) for b in BANDS}
        print('   hệ số hằng (trung vị vùng mạnh):', {b: round(v, 2) for b, v in const.items()})
        # ---- lượt 2: thử các cách nhân
        for i, strong, weak, heavy in cache:
            image, tgt, name = ds[i]
            image, tgt = image[None].to(device), tgt[None].to(device)
            img_gt = index.tensor2im(tgt)
            T = tgt[0].permute(1, 2, 0).cpu().numpy()
            with torch.no_grad():
                R = gr_m(image)
                loc = getattr(gr_m, 'last_loc', None)
                Rp, (H, W) = pad8(R); Tp, _ = pad8((image - tgt).clamp(0, 1))
                dr, dt = decompose(Rp), decompose(Tp)
                g8 = gain_maps(dr, dt)
                g8['_ref'] = g8['LL3']
                inside = None
                if loc is not None:
                    inside = F.adaptive_avg_pool2d(pad8(loc)[0], g8['LL3'].shape[-2:]).clamp(0, 1)
                same = {b: g8['LL3'] for b in BANDS}; same['_ref'] = g8['LL3']
                ll = {b: (g8['LL3'] if b == 'LL3' else 1.0) for b in BANDS}; ll['_ref'] = g8['LL3']
                cst = dict(const); cst['_ref'] = g8['LL3']
                cand = {
                    'base': Rp,
                    'all': recompose(apply(dr, same, {b: WIDE['LL3'] for b in BANDS})),
                    'll': recompose(apply(dr, ll, WIDE)),
                    'band': recompose(apply(dr, g8, WIDE)),
                    'band_safe': recompose(apply(dr, g8, SAFE)),
                    'band_in': recompose(apply(dr, g8, SAFE, inside)),
                    'const_in': recompose(apply(dr, cst, SAFE, inside if inside is not None else torch.ones_like(g8['LL3']))),
                }
                for vname in VARIANTS:
                    Rv = cand[vname][..., :H, :W].clamp(0, 1)
                    out, *_ = gt_m(image, Rv)
                    o = index.tensor2im(out)
                    err = (out[0].permute(1, 2, 0).cpu().numpy() - T).mean(2) * 255
                    eval_rows.append({'dataset': ds_name, 'image': os.path.splitext(name)[0], 'variant': vname,
                                      'psnr': psnr(o, img_gt), 'psnr_strong': psnr(o, img_gt, strong),
                                      'psnr_heavy': psnr(o, img_gt, heavy), 'psnr_weak': psnr(o, img_gt, weak),
                                      'err_strong': float(err[strong].mean())})
        print(f'   xong {len(cache)} ảnh có vùng mạnh')

    for fn, rows in (('oracle_gain_per_image.csv', stat_rows), ('oracle_eval_per_image.csv', eval_rows)):
        if rows:
            with open(os.path.join(args.out_dir, fn), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
    report(stat_rows, eval_rows)


def report(stat_rows, eval_rows):
    sets = sorted({r['dataset'] for r in stat_rows}) + ['ALL']
    lines = ['==== 1. R̂ cần nhân bao nhiêu ở từng dải (trung vị theo ảnh của g*; 1 = R̂ đúng biên độ)']
    lines.append(f'{"tập":13s}{"vùng":8s}' + ''.join(f'{b:>8s}' for b in BANDS))
    for ds in sets:
        rs = [r for r in stat_rows if ds == 'ALL' or r['dataset'] == ds]
        for rn in ('strong', 'heavy', 'weak'):
            vals = [np.nanmedian([r[f'g_{b}_{rn}'] for r in rs]) for b in BANDS]
            lines.append(f'{ds:13s}{rn:8s}' + ''.join(f'{v:8.2f}' for v in vals))
    lines.append('\n==== 2. Thử nhân (G_T giữ nguyên). Δ so với base; err_st = sai số có dấu vùng mạnh (0..255)')
    lines.append(f'{"tập":13s}{"cách":11s}{"PSNR":>8s}{"Δ":>7s}{"Δmạnh":>8s}{"Δđậm":>8s}{"Δyếu":>8s}{"err_st":>8s}{"thắng%":>8s}')
    by = defaultdict(dict)
    for r in eval_rows:
        by[(r['dataset'], r['image'])][r['variant']] = r
    for ds in sets:
        keys = [k for k in by if ds == 'ALL' or k[0] == ds]
        for v in VARIANTS:
            def mean(m, v=v):
                return np.nanmean([by[k][v][m] for k in keys])
            def dmean(m, v=v):
                return np.nanmean([by[k][v][m] - by[k]['base'][m] for k in keys])
            win = np.mean([by[k][v]['psnr'] > by[k]['base']['psnr'] for k in keys]) * 100
            lines.append(f'{ds:13s}{v:11s}{mean("psnr"):8.3f}{dmean("psnr"):+7.3f}{dmean("psnr_strong"):+8.3f}'
                         f'{dmean("psnr_heavy"):+8.3f}{dmean("psnr_weak"):+8.3f}{mean("err_strong"):8.2f}{win:8.0f}')
        lines.append('')
    txt = '\n'.join(lines)
    print(txt)
    with open(os.path.join(args.out_dir, 'oracle_band_report.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print(f'Đã lưu: {args.out_dir}')


if __name__ == '__main__':
    main()
