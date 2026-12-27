# -*- coding: utf-8 -*-
"""
[MGCA - kiểm tra trước khi train] "Lấp vùng phản xạ đậm từ xung quanh" có lợi hơn để decoder tự đoán không?

Lấy T̂ của một mô hình đã train (mặc định v11), inpaint cổ điển (OpenCV Telea / Navier-Stokes) lên một
vùng mask, rồi đo PSNR theo vùng so với T̂ gốc. KHÔNG train gì.

Các mask (mỗi mask là một "mode"; [quét ngưỡng] W0.5..W0.9, S0.8..S0.95 + precision/recall so với vùng đậm thật):
    base        : T̂ gốc (đối chứng)
    or_heavy    : vùng đậm THẬT, lowpass|I − T| > 0.3      (dùng GT -> trần, không dùng được lúc test)
    or_strong   : vùng mạnh THẬT, lowpass|I − T| > 0.1     (dùng GT)
    sat         : pixel ảnh vào gần cháy sáng, max_c(I) > 0.95   (dùng được lúc test)
    W           : M̂ · S̃ > 0.5   (dùng được lúc test; đúng cổng W của MGCA)
    M           : M̂ > 0.5        (dùng được lúc test)
Mỗi mask được giãn 2 pixel để inpaint lấy thông tin từ vùng sạch xung quanh.

Đọc kết quả (file inpaint_summary.txt, phần "CHỈ ẢNH CÓ MASK"):
    or_heavy tăng psnr_heavy rõ, không làm giảm psnr tổng  -> lấp từ xung quanh có ích, MGCA đáng làm
    thêm W (hoặc sat) cũng tăng                              -> bản đồ dùng lúc test đủ tốt
    or_heavy cũng không tăng                                 -> decoder đã lấp tốt hơn inpaint cổ điển

Ví dụ:
    python inpaint_test.py --ckpt V11.pth --name v11 --out_dir ./inpaint
"""
import os
import sys
import argparse

_p = argparse.ArgumentParser()
_p.add_argument('--ckpt', required=True, help='Checkpoint mô hình (nên dùng bản có S, vd v11)')
_p.add_argument('--name', default='v11')
_p.add_argument('--out_dir', default='./inpaint')
_p.add_argument('--radius', default=5, type=int, help='Bán kính inpaint OpenCV')
_p.add_argument('--dilate', default=2, type=int, help='Giãn mask (pixel)')
_p.add_argument('--heavy_thr', default=0.3, type=float)
_p.add_argument('--sat_thr', default=0.95, type=float)
_p.add_argument('--w_thrs', default='0.5,0.7,0.8,0.9', help='Các ngưỡng cho W = M̂·S̃ (cách nhau dấu phẩy)')
_p.add_argument('--s_thrs', default='0.8,0.9,0.95', help='Các ngưỡng cho S̃ (một mình)')
_p.add_argument('--full', default=0, type=int, help='1 = chạy cả or_strong, sat, M (đã biết là hại)')
_p.add_argument('--num_workers', default=2, type=int)
ARGS, _rest = _p.parse_known_args()

sys.argv = [sys.argv[0], '--out_dir', ARGS.out_dir, '--save_images', '0', '--save_maps', '0',
            '--num_workers', str(ARGS.num_workers)] + _rest
import eval_compare as EC                                  # noqa: E402
import cv2                                                 # noqa: E402
import numpy as np                                         # noqa: E402
import torch                                               # noqa: E402
import torch.nn.functional as F                            # noqa: E402
from torch.utils.data import DataLoader                    # noqa: E402

W_THRS = [float(x) for x in ARGS.w_thrs.split(',') if x.strip()]
S_THRS = [float(x) for x in ARGS.s_thrs.split(',') if x.strip()]
MODES = (['base', 'or_heavy'] + ([ 'or_strong', 'sat', 'M'] if ARGS.full else [])
         + [f'W{t:g}' for t in W_THRS] + [f'S{t:g}' for t in S_THRS])
METHODS = {'telea': cv2.INPAINT_TELEA, 'ns': cv2.INPAINT_NS}


def to_map(t, hw):
    if t is None:
        return None
    t = F.interpolate(t.float(), size=hw, mode='bilinear', align_corners=False)
    return t[0, 0].clamp(0, 1).cpu().numpy()


def prep(mask):
    m = mask.astype(np.uint8)
    if ARGS.dilate > 0 and m.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ARGS.dilate + 1, 2 * ARGS.dilate + 1))
        m = cv2.dilate(m, k)
    return m


def run():
    os.makedirs(ARGS.out_dir, exist_ok=True)
    gt_m, gr_m = EC.load_models(ARGS.ckpt)
    s_norm = float(getattr(gt_m, 's_norm', torch.tensor(0.3))) if getattr(gt_m, 'use_strength', False) else None
    print(f'Mô hình: {ARGS.name} | có M̂: {getattr(gr_m, "use_rlh", False)} | có S: {s_norm is not None} (thang {s_norm})')
    rows = []
    for ds_name, ds_path, resize in EC.TESTSETS:
        if not ds_path or not os.path.isdir(ds_path):
            print(f'[BỎ QUA] {ds_name}')
            continue
        print(f'\n=== {ds_name}: {ds_path}')
        loader = DataLoader(EC.TestDataset(ds_path, resize), batch_size=1, shuffle=False,
                            num_workers=ARGS.num_workers)
        for image, gt, name in loader:
            name = os.path.splitext(name[0])[0]
            image = image.to(EC.device)
            img_in, img_gt = EC.index.tensor2im(image), EC.index.tensor2im(gt)
            H, W = img_gt.shape[:2]
            with torch.no_grad():
                out, *_ = gt_m(image, gr_m(image))
                M = to_map(getattr(gr_m, 'last_loc', None), (H, W))
                S = getattr(gr_m, 'last_S', None)
                S = to_map(S / s_norm, (H, W)) if (S is not None and s_norm) else None
            base = EC.index.tensor2im(out)                                   # uint8, cùng thứ tự kênh với GT

            strong, band, weak = EC.region_masks(img_in, img_gt)
            b0, b1, b2 = EC.bin_masks(img_in, img_gt)
            diff = np.abs(img_in.astype(np.float32) - img_gt.astype(np.float32)).mean(2) / 255.0
            diff = cv2.GaussianBlur(diff, (0, 0), 3)
            heavy = diff > ARGS.heavy_thr
            masks = {'base': None, 'or_heavy': heavy,
                     'or_strong': diff > EC.args.strong_thr,
                     'sat': img_in.max(2) > ARGS.sat_thr * 255,
                     'M': (M > 0.5) if M is not None else None}
            for t in W_THRS:
                masks[f'W{t:g}'] = (M * S > t) if (M is not None and S is not None) else None
            for t in S_THRS:
                masks[f'S{t:g}'] = (S > t) if S is not None else None
            line = []
            for mode in MODES:
                if mode != 'base' and masks[mode] is None:
                    continue
                meths = ['-'] if mode == 'base' else (list(METHODS) if mode == 'or_heavy' else ['telea'])
                for meth in meths:
                    if mode == 'base':
                        res, frac = base, 0.0
                        tp = npred = 0; ntrue = int(heavy.sum())
                    else:
                        raw = masks[mode].astype(bool)
                        tp, npred, ntrue = int((raw & heavy).sum()), int(raw.sum()), int(heavy.sum())
                        mk = prep(masks[mode])
                        frac = float(mk.mean())
                        res = base if not mk.any() else cv2.inpaint(base, mk, ARGS.radius, METHODS[meth])
                    tag = mode if meth in ('-', 'telea') else f'{mode}_{meth}'
                    _, psnr, ssim = EC.index.quality_assess(res, img_gt)
                    rows.append({'dataset': ds_name, 'image': name, 'mode': tag, 'psnr': psnr, 'ssim': ssim,
                                 'psnr_strong': EC.masked_psnr(res, img_gt, strong),
                                 'psnr_band': EC.masked_psnr(res, img_gt, band),
                                 'psnr_weak': EC.masked_psnr(res, img_gt, weak),
                                 'psnr_none': EC.masked_psnr(res, img_gt, b0),
                                 'psnr_heavy': EC.masked_psnr(res, img_gt, b2),
                                 'mask_frac': frac, 'tp': tp, 'npred': npred, 'ntrue': ntrue})
                    line.append(f'{tag} {psnr:.2f}' + (f' ({frac:.1%})' if mode != 'base' else ''))
            print(f'  {name}: ' + ' | '.join(line), flush=True)
    return rows


def summarize(rows):
    import pandas as pd
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(ARGS.out_dir, 'inpaint_per_image.csv'), index=False)
    mets = ['psnr', 'ssim', 'psnr_heavy', 'psnr_strong', 'psnr_band', 'psnr_weak', 'psnr_none']
    piv = d.set_index(['dataset', 'image', 'mode'])
    base = piv.xs('base', level='mode')
    out = []
    tbl = d.groupby(['dataset', 'mode'])[mets + ['mask_frac']].mean()
    allm = d.groupby('mode')[mets + ['mask_frac']].mean()
    allm.index = pd.MultiIndex.from_product([['ALL'], allm.index])
    out.append(f'===== TRUNG BÌNH ({ARGS.name}) =====\n' + pd.concat([tbl, allm]).round(4).to_string())
    # [quét ngưỡng]: mask dùng được lúc test khoanh đúng vùng đậm thật tới đâu (tính trên tổng pixel)
    pr = ['\n===== ĐỊNH VỊ vs vùng đậm thật (|I−T| > %.2f) — precision = đúng/mask, recall = đúng/vùng đậm =====' % ARGS.heavy_thr]
    for mode in [m for m in d['mode'].unique() if m not in ('base', 'or_heavy')]:
        for ds in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard', 'ALL']:
            sel = d[(d['mode'] == mode) & ((d['dataset'] == ds) if ds != 'ALL' else True)]
            if sel.empty:
                continue
            tp, npd, nt = sel['tp'].sum(), sel['npred'].sum(), sel['ntrue'].sum()
            pr.append(f'{mode:<10}{ds:<13}precision {tp / max(npd, 1):6.1%} | recall {tp / max(nt, 1):6.1%} | '
                      f'mask TB {sel["mask_frac"].mean():6.2%} | ảnh có mask {(sel["npred"] > 0).mean():4.0%}')
    out.append('\n'.join(pr))
    for only_masked in (False, True):
        title = ('CHỈ ẢNH CÓ MASK (mask_frac > 0)' if only_masked else 'TẤT CẢ ẢNH')
        lines = [f'\n===== Δ SO VỚI base — {title} — * = Wilcoxon p < 0.05 =====']
        for mode in [m for m in d['mode'].unique() if m != 'base']:
            cur = piv.xs(mode, level='mode')
            for ds in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard', 'ALL']:
                sel = cur if ds == 'ALL' else cur[cur.index.get_level_values(0) == ds]
                if only_masked:
                    sel = sel[sel['mask_frac'] > 0]
                if len(sel) < 5:
                    continue
                parts = []
                for k in mets:
                    z = (sel[k] - base.loc[sel.index, k]).dropna()
                    if len(z) < 5:
                        continue
                    p = wilcoxon(z).pvalue if (wilcoxon and (z != 0).any()) else 1.0
                    nm = k[5:] if k.startswith('psnr_') else k
                    parts.append(f'{nm}: {z.mean():+.3f}{"*" if p < 0.05 else ""}')
                zz = sel['psnr'] - base.loc[sel.index, 'psnr']
                lines.append(f'{mode:<15}{ds:<13}n={len(sel):<4}' + ' | '.join(parts)
                             + f' | tốt hơn {(zz > 0).mean():.0%} | mask TB {sel["mask_frac"].mean():.2%}')
        out.append('\n'.join(lines))
    txt = '\n'.join(out)
    print('\n' + txt)
    with open(os.path.join(ARGS.out_dir, 'inpaint_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print(f'\nĐã lưu: {ARGS.out_dir}/inpaint_per_image.csv, inpaint_summary.txt')


if __name__ == '__main__':
    summarize(run())
