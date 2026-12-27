# -*- coding: utf-8 -*-
"""
dump_maps.py - C6: soi BÊN TRONG BandSACM trên checkpoint (GPU, KHÔNG train).

Với mỗi khối có BandSACM (upy2, upy3, upy4), lấy các bản đồ (trung bình theo kênh):
  α_LL, g_LL (dải thấp nhất), α_giữa/g_giữa (H2 hoặc H1 ở khối 1 tầng), α_H1/g_H1, dlogit (mask),
  ΔF = |F_diff(SACM) − (F_I − F_R)|  (module thay đổi đặc trưng bao nhiêu so với phép trừ gốc RAGNet),
  ΔF có dấu (dời đặc trưng lên/xuống).
Rồi đo:
  (a) giá trị trung bình ở vùng none (|I−T|<0.01) / mid / strong (>0.1)  -> module có "động" vào vùng sạch không
  (b) theo khoảng cách có dấu tới biên vùng strong (âm = trong)          -> α trải rộng qua biên bao xa (trộn)
  (c) lưới hình cho các ảnh thua nặng nhất (worst_<tập>.csv của diag_images.py)

Đầu ra (--out_dir): region_stats.csv, profile.csv, summary.txt, grids/
"""
import os
import csv
import glob
import argparse
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

from models.GT import GT_Model
from models.GR import GR_Model
from models.encoder_build import encoder
from models.semantic_prior import detect_backbone
from models.gic import detect_gic
from models.rrm import detect_rrm
from models.rlh import detect_rlh, detect_loc, detect_rlh_lap, detect_rlh_out
from models.band_sacm import detect_v9, BandSACM
from models.rgain import detect_rgain
from models.trate import detect_trate
from models.strength import detect_strength, detect_strength_norm

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True)
p.add_argument('--name', default='v9gD')
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--sets', default='sir_postcard,sir_solid,sir_wild,real20')
p.add_argument('--worst', default='', help="glob tới worst_*.csv (diag_images.py) để vẽ lưới; trống = 6 ảnh đầu mỗi tập")
p.add_argument('--max_images', default=0, type=int, help='0 = mọi ảnh (thống kê)')
p.add_argument('--thr', default=0.1, type=float)
p.add_argument('--edges', default='-32,-16,-8,0,8,16,32')
p.add_argument('--out_dir', default='./dump_maps')
args = p.parse_args()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(os.path.join(args.out_dir, 'grids'), exist_ok=True)


def find_dir(name, hint=None):
    for root, dirs, _ in os.walk(args.search_root):
        if os.path.basename(root.rstrip('/')) == name and (hint is None or hint in root) and 'blended' in dirs:
            return root
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


SETDIR = {'real20': (find_dir('real20'), True),
          'sir_wild': (find_dir('withgt', 'WildSceneDataset') or find_dir('WildSceneDataset'), False),
          'sir_solid': (find_dir('SolidObjectDataset'), False),
          'sir_postcard': (find_dir('PostcardDataset'), False)}


def load(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    S_T, S_R = ck['GT_state'], ck['GR_state']
    bb_t, bb_r = detect_backbone(S_T), detect_backbone(S_R)
    use_gic, gic_use_r = detect_gic(S_T)
    st_r, st_t = detect_strength(S_R, S_T)
    gt = GT_Model(encoder(), encoder(), use_sacm=True, sacm_version='v2', use_prior=bb_t is not None,
                  prior_backbone=bb_t or 'maxvit', prior_pretrained=False, use_gic=use_gic, gic_use_r=gic_use_r,
                  use_loc=detect_loc(S_T), **detect_v9(S_T), **detect_rgain(S_T), **detect_trate(S_T), use_strength=st_t,
                  strength_norm=detect_strength_norm(S_T), band_loc=detect_rlh_out(S_R) == 2).to(dev)
    use_tb = any(k.startswith('tb') for k in S_R)
    tb_blocks = len({k.split('.')[2] for k in S_R if k.startswith('tb4.blocks.')}) if use_tb else 1
    gr = GR_Model(encoder(), use_tb=use_tb, tb_blocks=tb_blocks, use_prior=bb_r is not None, prior_backbone=bb_r or 'maxvit',
                  prior_pretrained=False, use_rrm=detect_rrm(S_R), use_rlh=detect_rlh(S_R), use_strength=st_r,
                  rlh_lap=detect_rlh_lap(S_R), rlh_out=detect_rlh_out(S_R)).to(dev)
    gt.bind_gr(gr)
    gt.load_state_dict(S_T, strict=True); gr.load_state_dict(S_R, strict=True)
    gt.eval(); gr.eval()
    print(f'Loaded {path} | {detect_v9(S_T)}')
    return gt, gr


def load_img(path_b, path_t, resize):
    b, t = cv2.imread(path_b), cv2.imread(path_t)
    if resize:
        h, w = t.shape[:2]
        nw, nh = (300, round(300 / w * h)) if h >= w else (round(300 / h * w), 300)
        b = cv2.resize(np.float32(b), (nw, nh), cv2.INTER_CUBIC) / 255.0
        t = cv2.resize(np.float32(t), (nw, nh), cv2.INTER_CUBIC) / 255.0
    tt = transforms.ToTensor()
    return tt(b)[None], tt(t)[None]


def to_img(x):
    return np.clip(x[0].permute(1, 2, 0).cpu().numpy() * 255, 0, 255).astype(np.uint8)


gt_m, gr_m = load(args.ckpt)
blocks = {}
for lv, blk in enumerate([gt_m.upy1, gt_m.upy2, gt_m.upy3, gt_m.upy4], 1):
    sc = getattr(blk, 'sacm', None)
    if isinstance(sc, BandSACM):
        sc._capture = True
        blocks[f'upy{lv}'] = sc
assert blocks, 'Checkpoint không có BandSACM'
edges = [float(x) for x in args.edges.split(',')]
BINS = [(-1e9, edges[0])] + [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)] + [(edges[-1], 1e9)]
BNAME = [('trong <%d' % hi if lo < -1e8 else ('ngoài >%d' % lo if hi > 1e8 else ('%s [%d,%d)' % ('trong' if hi <= 0 else 'ngoài', lo, hi)))) for lo, hi in BINS]

worst = defaultdict(list)
for f in sorted(glob.glob(args.worst)) if args.worst else []:
    with open(f, encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            worst[r['dataset']].append(r['image'])

stats = defaultdict(lambda: [0.0, 0])        # (ds, blk, map, region) -> [tổng, số px]
prof = defaultdict(lambda: [0.0, 0])         # (ds, blk, map, bin)
MAPS = ['α_LL', 'g_LL', 'α_giữa', 'g_giữa', 'α_H1', 'g_H1', 'dlogit', 'ΔF/|F_I−F_R|', 'ΔF có dấu/|F_I−F_R|']
for ds in [s.strip() for s in args.sets.split(',') if s.strip()]:
    path, resize = SETDIR.get(ds, ('', False))
    if not path:
        print(f'[BỎ QUA] {ds}'); continue
    names = sorted(os.listdir(os.path.join(path, 'blended')))
    if args.max_images:
        names = names[:args.max_images]
    want = set(worst.get(ds, [])) or set(os.path.splitext(n)[0] for n in names[:6])
    tiles = []
    print(f'=== {ds}: {len(names)} ảnh')
    for fn in names:
        stem = os.path.splitext(fn)[0]
        I, T = load_img(os.path.join(path, 'blended', fn), os.path.join(path, 'transmission_layer', fn), resize)
        I = I.to(dev)
        with torch.no_grad():
            R = gr_m(I)
            gt_m(I, R)
        Ii, Ti = to_img(I), to_img(T)
        H, W = Ti.shape[:2]
        diff = cv2.GaussianBlur(np.abs(Ii.astype(np.float32) - Ti.astype(np.float32)).mean(2) / 255.0, (0, 0), 3)
        strong = diff > args.thr
        regions = {'none': diff < 0.01, 'mid': (diff >= 0.01) & ~strong, 'strong': strong}
        d_out = cv2.distanceTransform((~strong).astype(np.uint8), cv2.DIST_L2, 5)
        d_in = cv2.distanceTransform(strong.astype(np.uint8), cv2.DIST_L2, 5)
        sd = np.where(strong, -d_in, d_out) if strong.any() else np.full(strong.shape, 1e9 - 1)
        up = {}
        for bname, sc in blocks.items():
            c = sc.cap
            al, ga = c['alphas'], c['gates']
            m = {'α_LL': al[0], 'g_LL': ga[0], 'α_giữa': al[1], 'g_giữa': ga[1],
                 'α_H1': al[2] if len(al) > 2 else None, 'g_H1': ga[2] if len(ga) > 2 else None,
                 'dlogit': c['dlogit'],
                 'ΔF/|F_I−F_R|': c['dF'] / c['base_abs'].mean().clamp_min(1e-6),
                 'ΔF có dấu/|F_I−F_R|': c['dF_signed'] / c['base_abs'].mean().clamp_min(1e-6)}
            for k, v in m.items():
                if v is None:
                    continue
                v = F.interpolate(v.float(), size=(H, W), mode='nearest')[0, 0].numpy()
                up[(bname, k)] = v
                for rn, rm in regions.items():
                    if rm.any():
                        stats[(ds, bname, k, rn)][0] += float(v[rm].sum()); stats[(ds, bname, k, rn)][1] += int(rm.sum())
                if k in ('α_LL', 'g_LL', 'α_H1', 'dlogit', 'ΔF/|F_I−F_R|', 'ΔF có dấu/|F_I−F_R|'):
                    for (lo, hi), bn in zip(BINS, BNAME):
                        mm = (sd >= lo) & (sd < hi)
                        if mm.any():
                            prof[(ds, bname, k, bn)][0] += float(v[mm].sum()); prof[(ds, bname, k, bn)][1] += int(mm.sum())
        if stem in want:
            h = 200; s_ = h / H
            rs = lambda x: cv2.resize(x, (int(W * s_), h), interpolation=cv2.INTER_NEAREST)
            def cm(v, lo, hi):
                return rs(cv2.applyColorMap(np.clip((v - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET))
            last = list(blocks)[-1]
            panels = [rs(Ii), cm(diff, 0, 0.3)]
            labels = ['I', '|I-T|']
            for key, lo, hi in (('α_LL', 0.5, 1.5), ('g_LL', 0.5, 1.5), ('α_H1', 0.5, 1.5), ('dlogit', -2, 2), ('ΔF/|F_I−F_R|', 0, 1.0)):
                if (last, key) in up:
                    panels.append(cm(up[(last, key)], lo, hi)); labels.append(f'{last} {key}')
            if len(blocks) > 1:
                prev = list(blocks)[-2]
                panels.append(cm(up[(prev, 'α_LL')], 0.5, 1.5)); labels.append(f'{prev} α_LL')
            row = np.concatenate(panels, 1)
            x = 0
            for pnl, lb in zip(panels, labels):
                cv2.putText(row, lb.replace('α', 'a').replace('Δ', 'd').replace('−', '-'), (x + 4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                x += pnl.shape[1]
            cv2.putText(row, stem, (4, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(row)
    if tiles:
        wmax = max(t.shape[1] for t in tiles)
        grid = np.concatenate([np.pad(t, ((0, 0), (0, wmax - t.shape[1]), (0, 0))) for t in tiles], 0)
        cv2.imwrite(os.path.join(args.out_dir, 'grids', f'maps_{ds}.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])

lines = []
P = lines.append
P(f'C6 - bản đồ bên trong BandSACM của {args.name}. Giá trị là trung bình theo kênh, kéo về kích thước ảnh.')
P('  α, g: 1 = như RAGNet (trừ đúng 1·R, không nhân). dlogit: 0 = mask như RAGNet, >0 mở thêm nhánh F_diff, <0 đóng bớt.')
P('  ΔF/|F_I−F_R|: module làm đặc trưng khác phép trừ gốc bao nhiêu (tương đối). Có dấu: <0 = kéo đặc trưng xuống.')
rows_s, rows_p = [], []
for ds in [s.strip() for s in args.sets.split(',') if s.strip()]:
    if not any(k[0] == ds for k in stats):
        continue
    P(f'\n=== {ds}: (a) theo vùng   none (|I−T|<0.01) | mid | strong (>{args.thr})')
    for bname in blocks:
        P(f'  [{bname}]')
        for k in MAPS:
            vals = [stats[(ds, bname, k, rn)] for rn in ('none', 'mid', 'strong')]
            if not any(v[1] for v in vals):
                continue
            mv = [v[0] / v[1] if v[1] else float('nan') for v in vals]
            P(f'    {k:22s} ' + ' | '.join(f'{x:+8.3f}' for x in mv))
            rows_s.append(dict(dataset=ds, block=bname, map=k, none=mv[0], mid=mv[1], strong=mv[2]))
    P(f'  (b) theo khoảng cách tới biên vùng strong (px; âm = trong):')
    P(f"    {'':28s} " + ' '.join(f'{b:>14s}' for b in BNAME))
    for bname in blocks:
        for k in ('α_LL', 'g_LL', 'α_H1', 'dlogit', 'ΔF/|F_I−F_R|', 'ΔF có dấu/|F_I−F_R|'):
            vals = [prof[(ds, bname, k, b)] for b in BNAME]
            if not any(v[1] for v in vals):
                continue
            mv = [v[0] / v[1] if v[1] else float('nan') for v in vals]
            P(f'    {bname + " " + k:28s} ' + ' '.join(f'{x:+14.3f}' for x in mv))
            rows_p.append(dict(dataset=ds, block=bname, map=k, **{b: x for b, x in zip(BNAME, mv)}))
for fn, rows in (('region_stats.csv', rows_s), ('profile.csv', rows_p)):
    if rows:
        with open(os.path.join(args.out_dir, fn), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
txt = '\n'.join(lines)
print(txt)
open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8').write(txt)
