# -*- coding: utf-8 -*-
"""
region_profile.py - α có bị "trộn" với vùng xung quanh không? (CPU, chỉ đọc ảnh đã lưu, KHÔNG cần GPU/checkpoint)

Giả thuyết: bản đồ α, g của BandSACM thô (1 ô LL2 ≈ khối 8x8 px, vùng nhìn ≈ 72 px) nên:
  - ngoài vùng phản xạ, sát biên: bị kéo theo "trừ mạnh"  -> trừ thừa, tối (lem ra ngoài)
  - trong vùng phản xạ, sát biên / vùng nhỏ: bị pha loãng -> trừ thiếu, sót phản xạ
Dự đoán nếu đúng: Δ lỗi (model − ref) có "thung lũng" hai bên biên, vùng mạnh nhỏ được lợi ít hơn vùng lớn.

Vùng phản xạ = GaussianBlur(|I − T|, σ=3) > --thr (mặc định 0.1, trùng 'strong' của eval_compare).
Khoảng cách có dấu tới biên (px): âm = bên trong vùng phản xạ, dương = bên ngoài.

Đầu vào (--models): danh sách 'nhãn=thư_mục_images:tag', ví dụ
  v9gD=/kaggle/input/.../eval_v9gD/images:v9gD,fulln=/kaggle/input/.../eval_fulln/images:fulln
  (ảnh: <thư_mục>/<tập>/<tên>_<tag>.png ; input/gt lấy từ thư mục đầu tiên có <tên>_input.png, <tên>_gt.png)
Đầu ra (--out_dir): profile.csv, size.csv, summary.txt
"""
import os
import csv
import argparse
from collections import defaultdict

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--models', required=True, help="'nhãn=thư_mục_images:tag', cách nhau dấu phẩy")
p.add_argument('--ref', required=True, help='Nhãn mô hình làm mốc (vd fulln)')
p.add_argument('--sets', default='sir_postcard,sir_solid,sir_wild,real20')
p.add_argument('--thr', default=0.1, type=float)
p.add_argument('--edges', default='-64,-32,-16,-8,0,8,16,32,64', help='Biên các khoảng (px), có dấu')
p.add_argument('--min_px', default=100, type=int, help='Bỏ khoảng của ảnh có ít hơn số điểm ảnh này')
p.add_argument('--out_dir', default='./region_profile')
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

MODELS = []
for item in [s for s in args.models.split(',') if s.strip()]:
    lab, rest = item.split('=', 1)
    root, tag = rest.rsplit(':', 1)
    MODELS.append((lab.strip(), root.strip(), tag.strip()))
labels = [m[0] for m in MODELS]
assert args.ref in labels, f'--ref {args.ref} không có trong --models'
edges = [float(x) for x in args.edges.split(',')]
BINS = [(-1e9, edges[0])] + [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)] + [(edges[-1], 1e9)]


def bin_name(lo, hi):
    if lo <= -1e8:
        return f'trong <{int(hi)}'
    if hi >= 1e8:
        return f'ngoài >{int(lo)}'
    side = 'trong' if hi <= 0 else 'ngoài'
    return f'{side} [{int(lo)},{int(hi)})'


SIZE_BINS = [(0, 256, 'nhỏ <16x16'), (256, 4096, 'vừa'), (4096, 1e12, 'lớn >64x64')]


def read(path):
    im = cv2.imread(path)
    return None if im is None else im.astype(np.float64)


def psnr_from(se, n):
    return float('nan') if n == 0 else (100.0 if se == 0 else 10 * np.log10(255.0 ** 2 / (se / n)))


rows_prof, rows_size, lines = [], [], []
P = lines.append
for ds in [s.strip() for s in args.sets.split(',') if s.strip()]:
    dirs = {lab: os.path.join(root, ds) for lab, root, _ in MODELS}
    if not all(os.path.isdir(d) for d in dirs.values()):
        miss = [lab for lab, d in dirs.items() if not os.path.isdir(d)]
        print(f'[BỎ QUA] {ds}: thiếu thư mục ảnh của {miss}')
        continue
    ref_dir = next((d for d in dirs.values() if any(f.endswith('_gt.png') for f in os.listdir(d))), None)
    assert ref_dir, f'{ds}: không thư mục nào có *_gt.png'
    names = sorted(f[:-7] for f in os.listdir(ref_dir) if f.endswith('_gt.png'))
    pooled = defaultdict(lambda: [0.0, 0])             # (model, bin) -> [tổng SE, số px]
    pooled_bias = defaultdict(float)                   # (model, bin) -> tổng (out − gt)
    pooled_sz = defaultdict(lambda: [0.0, 0])
    per_img = defaultdict(dict)                        # (bin) -> {image: {model: psnr}}
    n_used = 0
    for nm in names:
        I, G = read(os.path.join(ref_dir, f'{nm}_input.png')), read(os.path.join(ref_dir, f'{nm}_gt.png'))
        outs = {lab: read(os.path.join(dirs[lab], f'{nm}_{tag}.png')) for lab, _, tag in MODELS}
        if I is None or G is None or any(o is None or o.shape != G.shape for o in outs.values()):
            continue
        n_used += 1
        diff = cv2.GaussianBlur(np.abs(I - G).mean(2) / 255.0, (0, 0), 3)
        refl = (diff > args.thr).astype(np.uint8)
        d_out = cv2.distanceTransform(1 - refl, cv2.DIST_L2, 5)        # khoảng cách của điểm ngoài tới vùng phản xạ
        d_in = cv2.distanceTransform(refl, cv2.DIST_L2, 5)             # khoảng cách của điểm trong tới biên
        sd = np.where(refl > 0, -d_in, d_out) if refl.any() else np.full(refl.shape, 1e9 - 1)
        se = {lab: ((o - G) ** 2).sum(2) for lab, o in outs.items()}
        bias = {lab: (o - G).mean(2) for lab, o in outs.items()}
        for lo, hi in BINS:
            m = (sd >= lo) & (sd < hi)
            n = int(m.sum())
            if n < args.min_px:
                continue
            b = bin_name(lo, hi)
            for lab in labels:
                s_ = float(se[lab][m].sum())
                pooled[(lab, b)][0] += s_; pooled[(lab, b)][1] += n * 3
                pooled_bias[(lab, b)] += float(bias[lab][m].sum())
                per_img[b].setdefault(nm, {})[lab] = psnr_from(s_, n * 3)
        # theo kích thước vùng phản xạ (thành phần liên thông)
        k, lab_map, stats, _ = cv2.connectedComponentsWithStats(refl, connectivity=8)
        for ci in range(1, k):
            area = stats[ci, cv2.CC_STAT_AREA]
            name_sz = next(nm_ for lo_, hi_, nm_ in SIZE_BINS if lo_ <= area < hi_)
            m = lab_map == ci
            for lab in labels:
                pooled_sz[(lab, name_sz)][0] += float(se[lab][m].sum()); pooled_sz[(lab, name_sz)][1] += int(m.sum()) * 3
    if not n_used:
        print(f'[BỎ QUA] {ds}: không ghép được ảnh nào (kiểm tra tag/tên file)')
        continue
    from scipy.stats import wilcoxon
    P(f'\n=== {ds}: {n_used} ảnh | vùng phản xạ = |I−T| làm mượt > {args.thr} | Δ = model − {args.ref} (PSNR, dB)')
    others = [l for l in labels if l != args.ref]
    P(f"{'khoảng cách tới biên':22s} {'%px':>6s} {args.ref + ' PSNR':>12s} " +
      ' '.join(f"{'Δ' + l + ' gộp':>13s} {'Δ/ảnh':>7s} {'p':>7s} {'lệch sáng ' + l:>14s}" for l in others) + f" {'lệch sáng ' + args.ref:>16s}")
    tot_px = sum(pooled[(args.ref, bin_name(lo, hi))][1] for lo, hi in BINS)
    for lo, hi in BINS:
        b = bin_name(lo, hi)
        n = pooled[(args.ref, b)][1]
        if n == 0:
            continue
        pr = psnr_from(*pooled[(args.ref, b)])
        cells = []
        for l in others:
            pl = psnr_from(*pooled[(l, b)])
            pi = [(v[l], v[args.ref]) for v in per_img[b].values() if l in v and args.ref in v]
            d_img = np.mean([a - r for a, r in pi]) if pi else float('nan')
            pv = wilcoxon([a for a, _ in pi], [r for _, r in pi]).pvalue if len(pi) >= 8 else float('nan')
            bl = pooled_bias[(l, b)] / (n / 3)
            cells.append(f"{pl - pr:+13.3f} {d_img:+7.3f} {pv:7.2g} {bl:+14.2f}")
            rows_prof.append(dict(dataset=ds, bin=b, frac_px=n / tot_px, ref=args.ref, ref_psnr=pr, model=l,
                                  d_pooled=pl - pr, d_per_img=d_img, p=pv, n_img=len(pi), bias_model=bl,
                                  bias_ref=pooled_bias[(args.ref, b)] / (n / 3)))
        P(f"{b:22s} {n / tot_px * 100:5.1f}% {pr:12.2f} " + ' '.join(cells) + f" {pooled_bias[(args.ref, b)] / (n / 3):+16.2f}")
    P(f'  (lệch sáng = trung bình (T̂ − T) trên thang 0–255; âm = tối hơn GT)')
    P(f"\n  Vùng phản xạ theo kích thước (gộp mọi thành phần liên thông): PSNR {args.ref} | Δ từng model")
    for _, _, nm_ in SIZE_BINS:
        n = pooled_sz[(args.ref, nm_)][1]
        if n == 0:
            continue
        pr = psnr_from(*pooled_sz[(args.ref, nm_)])
        ds_ = []
        for l in others:
            d = psnr_from(*pooled_sz[(l, nm_)]) - pr
            ds_.append(f'Δ{l} {d:+.3f}')
            rows_size.append(dict(dataset=ds, size=nm_, n_px=n // 3, ref_psnr=pr, model=l, d=d))
        P(f"  {nm_:12s} ({n // 3:>9d} px) {pr:7.2f} | " + ' | '.join(ds_))

for fn, rows in (('profile.csv', rows_prof), ('size.csv', rows_size)):
    if rows:
        with open(os.path.join(args.out_dir, fn), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
txt = '\n'.join(lines)
print(txt)
open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8').write(txt)

try:   # hình: Δ theo khoảng cách có dấu
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    sets_ = sorted({r['dataset'] for r in rows_prof})
    fig, axes = plt.subplots(1, len(sets_), figsize=(5 * len(sets_), 3.6), squeeze=False)
    for ax, ds in zip(axes[0], sets_):
        for l in sorted({r['model'] for r in rows_prof}):
            rr = [r for r in rows_prof if r['dataset'] == ds and r['model'] == l]
            ax.plot(range(len(rr)), [r['d_pooled'] for r in rr], marker='o', label=f'{l} − {args.ref}')
            ax.set_xticks(range(len(rr))); ax.set_xticklabels([r['bin'] for r in rr], rotation=60, ha='right', fontsize=7)
        ax.axhline(0, color='gray', lw=0.8)
        ax.axvline([i for i, r in enumerate([r for r in rows_prof if r['dataset'] == ds and r['model'] == rr[0]['model']]) if r['bin'].startswith('ngoài')][0] - 0.5, color='k', ls='--', lw=0.8)
        ax.set_title(ds); ax.set_ylabel('Δ PSNR (dB)'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, 'profile.png'), dpi=130)
    print('Đã lưu hình:', os.path.join(args.out_dir, 'profile.png'))
except Exception as e:
    print('Không vẽ được hình:', e)
