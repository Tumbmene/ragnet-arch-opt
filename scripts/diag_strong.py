# -*- coding: utf-8 -*-
"""
diag_strong.py - Chẩn đoán VÙNG PHẢN XẠ MẠNH (không train, chỉ chạy suy luận).

Mục tiêu: tìm vì sao vùng mạnh / vùng đậm còn kém, để chọn hướng sửa:
  (1) cháy sáng      : tỉ lệ pixel I > 0.95 trong vùng mạnh   -> mất hẳn thông tin T, cần "khôi phục" (attention theo mask)
  (2) R̂ đoán thiếu   : sum R̂ / sum (I - T)+ trong vùng mạnh   -> thấp = G_R là nút thắt
  (3) sai số có dấu  : mean(T̂ - T) trong vùng mạnh / đậm / yếu -> dương = sót phản xạ (trừ thiếu), âm = trừ lố / tối
  (4) α theo khối & dải trong vùng mạnh, tỉ lệ α chạm trần (>= 1.45) -> trừ bị chặn
  (5) dlogit và mask_e trong vùng mạnh theo khối               -> mask có đóng để decoder tự khôi phục không

Dùng:
  python diag_strong.py --ckpt pretrain=<pretrain.pth> --ckpt v84=<v8.4 epoch_006> \
                        --ckpt v9=<v9 có g epoch_006> --ckpt v9b=<v9 không g epoch_006> --out_dir ./diag_strong

Kết quả: diag_strong_per_image.csv, diag_strong_summary.csv (+ bảng in ra màn hình).
Vùng mạnh / viền / yếu và 3 mức (không/vừa/đậm) định nghĩa y hệt eval_compare.py.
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
p.add_argument('--ckpt', action='append', default=[], help='tên=đường_dẫn (lặp lại nhiều lần)')
p.add_argument('--out_dir', default='./diag_strong')
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--sets', default='real20,sir_wild,sir_solid,sir_postcard')
p.add_argument('--max_per_set', default=0, type=int, help='0 = tất cả ảnh')
p.add_argument('--only_strong', default=1, type=int, help='1 = bỏ ảnh không có vùng mạnh')
p.add_argument('--sat_thr', default=0.95, type=float)
p.add_argument('--cap', default=1.45, type=float, help='ngưỡng coi α chạm trần (trần = 1.5)')
p.add_argument('--floor', default=0.55, type=float, help='ngưỡng coi α chạm sàn (sàn = 0.5)')
args = p.parse_args()

# Mượn dữ liệu / nạp model / định nghĩa vùng từ eval_compare.py (không chạy phần main của nó)
_argv = sys.argv
sys.argv = [_argv[0], '--search_root', args.search_root]
import eval_compare as EC                      # noqa: E402
sys.argv = _argv
from models.band_sacm import BandSACM          # noqa: E402
from models.GT import SACMv2                   # noqa: E402
from utils import index                        # noqa: E402

device = EC.device

# ----------------------------------------------------------------------------- ghi α / g của BandSACM
_orig_ag = BandSACM._ag


def _ag_rec(self, t, m, *rest):                 # [v11]: _ag có thêm (ts, s)
    a, g = _orig_ag(self, t, m, *rest)
    if hasattr(self, '_rec'):
        self._rec.append((a.detach(), None if g is None else g.detach()))
    return a, g


BandSACM._ag = _ag_rec
BAND_NAMES = {2: ('LL2', 'H2', 'H1'), 1: ('LL1', 'H1')}


def attach(gt):
    """Gắn hook vào 4 khối up: ghi α (theo dải), g, dlogit, mask_e. Trả về dict REC dùng chung."""
    rec = {}
    for lv, blk in enumerate([gt.upy1, gt.upy2, gt.upy3, gt.upy4], 1):
        def up_hook(mod, inp, out, lv=lv):
            rec[('mask_e', lv)] = out[2].detach()
        blk.register_forward_hook(up_hook)
        s = getattr(blk, 'sacm', None) if getattr(blk, 'use_sacm', False) else None
        if s is None:
            continue
        if isinstance(s, BandSACM):
            s._rec = []
            def b_hook(mod, inp, out, lv=lv):
                names = BAND_NAMES[mod.levels]
                for nm, (a, g) in zip(names, mod._rec):
                    rec[('alpha', lv, nm)] = a
                    if g is not None:
                        rec[('g', lv, nm)] = g
                mod._rec.clear()
                rec[('dlogit', lv)] = out[1].detach()
            s.register_forward_hook(b_hook)
        else:
            def s_hook(mod, inp, out, lv=lv):
                rec[('alpha', lv, 'sp')] = out[0].detach()
                rec[('dlogit', lv)] = out[1].detach()
            s.register_forward_hook(s_hook)
    return rec


def wmean(t, w):
    """Trung bình có trọng số của bản đồ t (1,C,h,w) theo mặt nạ vùng w (H,W bool) đưa về (h,w)."""
    h, wd = t.shape[-2:]
    ww = F.adaptive_avg_pool2d(torch.from_numpy(w.astype(np.float32))[None, None].to(t.device), (h, wd)) \
        if (h, wd) != w.shape else torch.from_numpy(w.astype(np.float32))[None, None].to(t.device)
    s = ww.sum()
    if s < 1e-6:
        return float('nan')
    return float((t * ww).sum() / (s * t.shape[1]))


def main():
    os.makedirs(args.out_dir, exist_ok=True)
    models = {}
    for item in args.ckpt:
        name, path = item.split('=', 1)
        gt, gr = EC.load_models(path)
        models[name] = (gt, gr, attach(gt))
    assert models, 'Cần ít nhất một --ckpt tên=đường_dẫn'
    want = [s.strip() for s in args.sets.split(',') if s.strip()]
    rows = []
    for ds_name, ds_path, resize in EC.TESTSETS:
        if ds_name not in want:
            continue
        if not ds_path or not os.path.isdir(ds_path):
            print(f'[BỎ QUA] không thấy {ds_name}')
            continue
        ds = EC.TestDataset(ds_path, resize)
        n_done = 0
        print(f'=== {ds_name}: {len(ds)} ảnh')
        for i in range(len(ds)):
            image, tgt, name = ds[i]
            image, tgt = image[None].to(device), tgt[None].to(device)
            img_in, img_gt = index.tensor2im(image), index.tensor2im(tgt)
            strong, band, weak = EC.region_masks(img_in, img_gt)
            b0, b1, b2 = EC.bin_masks(img_in, img_gt)
            if args.only_strong and strong.sum() == 0:
                continue
            I = image[0].permute(1, 2, 0).cpu().numpy()
            T = tgt[0].permute(1, 2, 0).cpu().numpy()
            sat = I.max(2) > args.sat_thr
            pos = np.clip(I - T, 0, None).mean(2)
            base = {'dataset': ds_name, 'image': os.path.splitext(name)[0],
                    'frac_strong': float(strong.mean()), 'frac_heavy': float(b2.mean()),
                    'sat_strong': float(sat[strong].mean()) if strong.any() else np.nan,
                    'sat_heavy': float(sat[b2].mean()) if b2.any() else np.nan,
                    'sat_weak': float(sat[weak].mean()) if weak.any() else np.nan}
            for mname, (gt_m, gr_m, rec) in models.items():
                rec.clear()
                with torch.no_grad():
                    R = gr_m(image)
                    out, *_ = gt_m(image, R)
                    if getattr(gt_m, 'use_rgain', False):      # [v10]: đo trên R̂' thật sự đi vào G_T
                        R = gt_m.rgain(image, R, getattr(gr_m, 'last_loc', None), getattr(gr_m, 'last_z3', None))
                S_vals = {}
                if getattr(gr_m, 'use_strength', False):        # [v11]: S trung bình theo vùng (so với ImT_*)
                    Sm = F.interpolate(gr_m.last_S, size=image.shape[-2:], mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
                    for rn, m in (('strong', strong), ('heavy', b2), ('weak', weak)):
                        S_vals[f'S_{rn}'] = float(Sm[m].mean()) if m.any() else np.nan
                O = out[0].permute(1, 2, 0).cpu().numpy()
                Rh = R[0].permute(1, 2, 0).cpu().numpy().mean(2)
                err = (O - T).mean(2) * 255.0
                row = dict(base, model=mname)
                for rn, m in (('strong', strong), ('heavy', b2), ('band', band), ('weak', weak)):
                    row[f'err_{rn}'] = float(err[m].mean()) if m.any() else np.nan          # có dấu, đơn vị 0..255
                    row[f'abserr_{rn}'] = float(np.abs(err[m]).mean()) if m.any() else np.nan
                    row[f'rhat_ratio_{rn}'] = float(Rh[m].sum() / max(pos[m].sum(), 1e-6)) if m.any() else np.nan
                    row[f'rhat_{rn}'] = float(Rh[m].mean()) if m.any() else np.nan
                    row[f'ImT_{rn}'] = float(pos[m].mean()) if m.any() else np.nan
                row.update(S_vals)
                for key, t in rec.items():
                    kind = key[0]
                    tag = f'{kind}_L{key[1]}' + (f'_{key[2]}' if len(key) > 2 else '')
                    for rn, m in (('strong', strong), ('weak', weak)):
                        row[f'{tag}_{rn}'] = wmean(t, m)
                    if kind == 'alpha':
                        row[f'{tag}_cap_strong'] = wmean((t >= args.cap).float(), strong)
                        row[f'{tag}_floor_strong'] = wmean((t <= args.floor).float(), strong)
                rows.append(row)
            n_done += 1
            if args.max_per_set and n_done >= args.max_per_set:
                break
        print(f'    đã chạy {n_done} ảnh có vùng mạnh')

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('dataset', 'image', 'model'), k))
    with open(os.path.join(args.out_dir, 'diag_strong_per_image.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summarize(rows, keys)


def summarize(rows, keys):
    num = [k for k in keys if k not in ('dataset', 'image', 'model')]
    groups = defaultdict(list)
    for r in rows:
        groups[(r['dataset'], r['model'])].append(r)
        groups[('ALL', r['model'])].append(r)
    out = []
    for (ds, m), rs in groups.items():
        s = {'dataset': ds, 'model': m, 'n': len(rs)}
        for k in num:
            v = np.array([r.get(k, np.nan) for r in rs], dtype=float)
            s[k] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        out.append(s)
    out.sort(key=lambda s: (s['dataset'] != 'ALL', s['dataset'], s['model']))
    with open(os.path.join(args.out_dir, 'diag_strong_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'model', 'n'] + num)
        w.writeheader()
        w.writerows(out)

    def g(s, k):
        v = s.get(k, np.nan)
        return '   -  ' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:6.3f}'
    print('\n==== 1-3. Cháy sáng, R̂, sai số có dấu (T̂ - T, đơn vị 0..255) trong vùng mạnh / đậm / yếu')
    print(f'{"tập":13s}{"model":9s}{"n":>4s} {"sat_st":>6s} {"sat_hv":>6s} {"R/(I-T)st":>9s} {"R/(I-T)hv":>9s} '
          f'{"err_st":>6s} {"err_hv":>6s} {"err_wk":>6s} {"|e|_st":>6s}')
    for s in out:
        print(f'{s["dataset"]:13s}{s["model"]:9s}{s["n"]:4d} {g(s,"sat_strong")} {g(s,"sat_heavy")} '
              f'{g(s,"rhat_ratio_strong"):>9s} {g(s,"rhat_ratio_heavy"):>9s} {g(s,"err_strong")} '
              f'{g(s,"err_heavy")} {g(s,"err_weak")} {g(s,"abserr_strong")}')
    print('\n==== 4-5. α / g / dlogit / mask_e trong vùng MẠNH (so với vùng yếu), chỉ dòng ALL')
    for s in out:
        if s['dataset'] != 'ALL':
            continue
        print(f'\n-- {s["model"]}')
        for lv in (1, 2, 3, 4):
            parts = []
            for k in sorted(x for x in num if x.startswith(f'alpha_L{lv}_') and x.endswith('_strong')
                            and not x.endswith(('cap_strong', 'floor_strong'))):
                tag = k[:-len('_strong')]
                if np.isnan(s.get(k, np.nan)):
                    continue
                parts.append(f'α{tag[len(f"alpha_L{lv}"):]} {g(s,k)}/{g(s,tag+"_weak")} '
                             f'trần {g(s,tag+"_cap_strong")} sàn {g(s,tag+"_floor_strong")}')
            for k in sorted(x for x in num if x.startswith(f'g_L{lv}_') and x.endswith('_strong')):
                tag = k[:-len('_strong')]
                if np.isnan(s.get(k, np.nan)):
                    continue
                parts.append(f'g{tag[len(f"g_L{lv}"):]} {g(s,k)}/{g(s,tag+"_weak")}')
            if not np.isnan(s.get(f'dlogit_L{lv}_strong', np.nan)):
                parts.append(f'dlogit {g(s,f"dlogit_L{lv}_strong")}/{g(s,f"dlogit_L{lv}_weak")}')
            parts.append(f'mask_e {g(s,f"mask_e_L{lv}_strong")}/{g(s,f"mask_e_L{lv}_weak")}')
            print(f'  L{lv}: ' + ' | '.join(parts))
    print('\n(dạng mạnh/yếu; "trần" = tỉ lệ α >= %.2f, "sàn" = tỉ lệ α <= %.2f trong vùng mạnh)' % (args.cap, args.floor))
    print(f'Đã lưu: {args.out_dir}')


if __name__ == '__main__':
    main()
