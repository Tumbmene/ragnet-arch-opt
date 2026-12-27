# -*- coding: utf-8 -*-
"""
diag_images.py - Chẩn đoán từ ẢNH ĐÃ LƯU (CPU, không checkpoint). Gộp C1, C2, C4, C5.

  C1  Thua ở LOẠI CẢNH nào?   Δ = PSNR(model) − PSNR(ref) từng ảnh; tương quan Spearman với đặc điểm ảnh:
      frac_refl (độ phủ phản xạ), refl_mean (độ mạnh |I−T|), texture (chi tiết nền = |∇T|), bright (độ sáng T),
      và bảng Δ theo tứ phân vị của từng đặc điểm.
  C2  Lỗi TRÔNG như thế nào?   Lưới 10 ảnh thua nặng nhất / tập:
      I | ref | model | GT | |I−T| | bản đồ Δsai số (đỏ = model sai hơn ref, xanh = model tốt hơn)
  C4  Lỗi ở DẢI TẦN nào?       Haar trực chuẩn 3 tầng trên sai số e = T̂ − T (độ xám): năng lượng bảo toàn nên
      ΔSE(model − ref) chia CHÍNH XÁC ra LL3, H3, H2, H1 (H1 = chi tiết mịn nhất), tách trong / ngoài vùng phản xạ.
      Thêm: tỉ lệ năng lượng dải H của T̂ so với GT ở vùng ngoài phản xạ (<1 = mất chi tiết, >1 = thêm nhiễu/sót).
  C5  Lệch sáng hay ÁM MÀU?    gain = mean(T̂)/mean(T) theo từng kênh B, G, R.

Đầu vào giống region_profile.py: --models 'nhãn=thư_mục_images:tag,...' --ref <nhãn> --model <nhãn cần soi>
Đầu ra (--out_dir): per_image.csv, worst_<tập>.csv (cho dump_maps.py), grids/, summary.txt
"""
import os
import csv
import argparse
from collections import defaultdict

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--models', required=True)
p.add_argument('--ref', required=True)
p.add_argument('--model', required=True, help='Mô hình cần soi (vd v9gD)')
p.add_argument('--sets', default='sir_postcard,sir_solid,sir_wild,real20')
p.add_argument('--thr', default=0.1, type=float, help='Vùng phản xạ: |I−T| làm mượt > thr (trùng strong của eval)')
p.add_argument('--n_worst', default=10, type=int)
p.add_argument('--out_dir', default='./diag_images')
args = p.parse_args()
os.makedirs(os.path.join(args.out_dir, 'grids'), exist_ok=True)

MODELS = {}
for item in [s for s in args.models.split(',') if s.strip()]:
    lab, rest = item.split('=', 1)
    root, tag = rest.rsplit(':', 1)
    MODELS[lab.strip()] = (root.strip(), tag.strip())
assert args.ref in MODELS and args.model in MODELS, '--ref và --model phải có trong --models'
REF, MOD = args.ref, args.model


def read(path):
    im = cv2.imread(path)
    return None if im is None else im.astype(np.float64)


def psnr(a, b, m=None):
    d = (a - b) ** 2
    mse = d.mean() if m is None else (d[m].mean() if m.any() else np.nan)
    return 100.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def haar(x):
    """1 tầng Haar trực chuẩn trên ảnh 2D (cạnh chẵn). Trả LL, (LH, HL, HH)."""
    a, b, c, d = x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]
    return (a + b + c + d) / 2, ((a + b - c - d) / 2, (a - b + c - d) / 2, (a - b - c + d) / 2)


def band_energy(e, mask, levels=3):
    """Năng lượng (tổng bình phương) của e theo dải: {'H1','H2','H3','LL3'}, chỉ tính hệ số có mask (theo khối) = True."""
    h, w = e.shape
    k = 2 ** levels
    e, mask = e[:h - h % k, :w - w % k], mask[:h - h % k, :w - w % k].astype(np.float64)
    out = {}
    cur, mk = e, mask
    for L in range(1, levels + 1):
        cur, hs = haar(cur)
        mk = (mk[0::2, 0::2] + mk[0::2, 1::2] + mk[1::2, 0::2] + mk[1::2, 1::2]) / 4
        sel = mk > 0.5
        out[f'H{L}'] = float(sum((hh[sel] ** 2).sum() for hh in hs))
    out[f'LL{levels}'] = float((cur[mk > 0.5] ** 2).sum())
    return out


def gray(x):
    return x @ np.array([0.114, 0.587, 0.299])     # BGR -> Y


rows = []
lines = []
P = lines.append
energy = defaultdict(float)          # (ds, model, region, band) -> năng lượng sai số
det = defaultdict(float)             # (ds, model|GT, band) -> năng lượng dải H của ảnh ở vùng ngoài phản xạ
gains = defaultdict(list)            # (ds, model) -> list[(gB, gG, gR)]
for ds in [s.strip() for s in args.sets.split(',') if s.strip()]:
    dirs = {lab: os.path.join(root, ds) for lab, (root, _) in MODELS.items()}
    if not all(os.path.isdir(d) for d in dirs.values()):
        print(f'[BỎ QUA] {ds}: thiếu thư mục ảnh của {[l for l, d in dirs.items() if not os.path.isdir(d)]}')
        continue
    gdir = next((d for d in dirs.values() if any(f.endswith('_gt.png') for f in os.listdir(d))), None)
    names = sorted(f[:-7] for f in os.listdir(gdir) if f.endswith('_gt.png'))
    recs = []
    for nm in names:
        I, G = read(os.path.join(gdir, f'{nm}_input.png')), read(os.path.join(gdir, f'{nm}_gt.png'))
        outs = {lab: read(os.path.join(dirs[lab], f'{nm}_{tag}.png')) for lab, (_, tag) in MODELS.items()}
        if I is None or G is None or any(o is None or o.shape != G.shape for o in outs.values()):
            continue
        diff = cv2.GaussianBlur(np.abs(I - G).mean(2) / 255.0, (0, 0), 3)
        refl = diff > args.thr
        gy = gray(G)
        tex = float(np.hypot(cv2.Sobel(gy, cv2.CV_64F, 1, 0), cv2.Sobel(gy, cv2.CV_64F, 0, 1)).mean())
        r = dict(dataset=ds, image=nm, frac_refl=float(refl.mean()), refl_mean=float(diff.mean()),
                 texture=tex, bright=float(G.mean()))
        for lab, o in outs.items():
            r[f'psnr_{lab}'] = psnr(o, G)
            r[f'psnr_out_{lab}'] = psnr(o, G, ~refl)
            r[f'psnr_in_{lab}'] = psnr(o, G, refl)
            g3 = [o[..., c].mean() / max(G[..., c].mean(), 1e-6) for c in range(3)]
            r[f'gain_{lab}'] = float(o.mean() / max(G.mean(), 1e-6))
            gains[(ds, lab)].append(g3)
            e = gray(o) - gy
            for reg, mk in (('ngoài', ~refl), ('trong', refl), ('toàn ảnh', np.ones_like(refl))):
                for band, v in band_energy(e, mk).items():
                    energy[(ds, lab, reg, band)] += v
            for band, v in band_energy(gray(o), ~refl).items():
                det[(ds, lab, band)] += v
        for band, v in band_energy(gy, ~refl).items():
            det[(ds, 'GT', band)] += v
        r['delta'] = r[f'psnr_{MOD}'] - r[f'psnr_{REF}']
        r['delta_out'] = r[f'psnr_out_{MOD}'] - r[f'psnr_out_{REF}']
        r['delta_in'] = r[f'psnr_in_{MOD}'] - r[f'psnr_in_{REF}']
        recs.append((r, I, G, outs[REF], outs[MOD], diff))
    if not recs:
        print(f'[BỎ QUA] {ds}: không ghép được ảnh nào'); continue
    rows += [x[0] for x in recs]
    R = [x[0] for x in recs]
    # ------------------------------------------------------------------ C1
    from scipy.stats import spearmanr
    dlt = np.array([r['delta'] for r in R])
    P(f'\n=================== {ds}: {len(R)} ảnh | Δ = PSNR({MOD}) − PSNR({REF}) ===================')
    P(f'Δ trung bình {dlt.mean():+.3f} | {MOD} tốt hơn ở {(dlt > 0).mean() * 100:.0f}% ảnh | '
      f'Δ vùng ngoài phản xạ {np.nanmean([r["delta_out"] for r in R]):+.3f} | trong {np.nanmean([r["delta_in"] for r in R]):+.3f}')
    P('\n[C1] Δ tương quan với đặc điểm ảnh (Spearman ρ; ρ<0 = đặc điểm càng lớn, model càng thua):')
    for f_ in ('frac_refl', 'refl_mean', 'texture', 'bright', f'gain_{MOD}'):
        x = np.array([r[f_] for r in R])
        rho, pv = spearmanr(x, dlt)
        qs = np.quantile(x, [0.25, 0.5, 0.75])
        sel = [x <= qs[0], (x > qs[0]) & (x <= qs[1]), (x > qs[1]) & (x <= qs[2]), x > qs[2]]
        qd = [dlt[m].mean() if m.any() else float('nan') for m in sel]
        P(f'  {f_:12s} ρ = {rho:+.2f} (p = {pv:.2g}) | Δ theo tứ phân vị thấp→cao: ' + '  '.join(f'{v:+.2f}' for v in qd))
    # ------------------------------------------------------------------ C5
    P('\n[C5] gain theo kênh (B, G, R) và độ lệch giữa các kênh:')
    for lab in MODELS:
        g = np.array(gains[(ds, lab)])
        P(f'  {lab:8s} B {g[:, 0].mean():.3f} | G {g[:, 1].mean():.3f} | R {g[:, 2].mean():.3f} | '
          f'chênh max−min trung bình {np.mean(g.max(1) - g.min(1)):.3f}')
    # ------------------------------------------------------------------ C4
    P(f'\n[C4] Chênh lệch tổng bình phương sai số ({MOD} − {REF}) chia theo dải Haar (độ xám). '
      f'Dương = {MOD} sai hơn ở dải đó. % = phần của tổng chênh lệch toàn ảnh.')
    bands = ['LL3', 'H3', 'H2', 'H1']
    tot = sum(energy[(ds, MOD, 'toàn ảnh', b)] - energy[(ds, REF, 'toàn ảnh', b)] for b in bands)
    P(f"  {'vùng':10s} " + ' '.join(f'{b:>16s}' for b in bands))
    for reg in ('ngoài', 'trong', 'toàn ảnh'):
        cells = []
        for b in bands:
            d = energy[(ds, MOD, reg, b)] - energy[(ds, REF, reg, b)]
            cells.append(f'{d / len(R):+10.0f} ({d / tot * 100 if tot else 0:+4.0f}%)')
        P(f'  {reg:10s} ' + ' '.join(f'{c:>16s}' for c in cells))
    P(f'  (đơn vị: tổng bình phương / ảnh, thang 0–255; tổng chênh lệch toàn ảnh = {tot / len(R):+.0f} / ảnh)')
    P(f'  Năng lượng dải H của ẢNH ở vùng ngoài phản xạ, so với GT (<1 = mất chi tiết, >1 = thêm cạnh/nhiễu/sót):')
    for lab in MODELS:
        P(f'    {lab:8s} ' + ' | '.join(f'{b} {det[(ds, lab, b)] / max(det[(ds, "GT", b)], 1e-9):.3f}' for b in ('H3', 'H2', 'H1')))
    # ------------------------------------------------------------------ C2
    worst = sorted(recs, key=lambda x: x[0]['delta'])[:args.n_worst]
    with open(os.path.join(args.out_dir, f'worst_{ds}.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['dataset', 'image', 'delta'])
        for r, *_ in worst:
            w.writerow([ds, r['image'], f"{r['delta']:.3f}"])
    P(f'\n[C2] {args.n_worst} ảnh thua nặng nhất: ' + ', '.join(f"{r['image']} ({r['delta']:+.2f})" for r, *_ in worst))
    tiles = []
    for r, I, G, o_ref, o_mod, diff in worst:
        h = 220; s_ = h / G.shape[0]
        rs = lambda x: cv2.resize(np.clip(x, 0, 255).astype(np.uint8), (int(G.shape[1] * s_), h))
        dm = cv2.applyColorMap(np.clip(diff * 255 / 0.3, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        de = np.abs(o_mod - G).mean(2) - np.abs(o_ref - G).mean(2)          # >0: model sai hơn
        dv = np.clip(de / 20.0, -1, 1)
        dmap = np.stack([np.clip(-dv, 0, 1) * 255, np.zeros_like(dv), np.clip(dv, 0, 1) * 255], -1)   # BGR: đỏ = model sai hơn
        row = np.concatenate([rs(I), rs(o_ref), rs(o_mod), rs(G), rs(dm), rs(dmap)], 1)
        cv2.putText(row, f"{r['image']}  d={r['delta']:+.2f}  gain {r['gain_' + MOD]:.3f}/{r['gain_' + REF]:.3f}", (5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(row)
    wmax = max(t.shape[1] for t in tiles)
    grid = np.concatenate([np.pad(t, ((0, 0), (0, wmax - t.shape[1]), (0, 0))) for t in tiles], 0)
    cv2.imwrite(os.path.join(args.out_dir, 'grids', f'worst_{ds}.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    P(f'     lưới: grids/worst_{ds}.jpg  (cột: I | {REF} | {MOD} | GT | |I−T| | Δsai số: đỏ = {MOD} sai hơn, xanh = tốt hơn)')

if rows:
    with open(os.path.join(args.out_dir, 'per_image.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
txt = '\n'.join(lines)
print(txt)
open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8').write(txt)
