# -*- coding: utf-8 -*-
"""
[v13 - kiểm tra trước khi train] Trộn đầu ra của 2 mô hình đã train theo vùng, KHÔNG train gì cả.

    T̂_trộn = w · T̂_B + (1 − w) · T̂_A
        A = mô hình nền, tốt ở vùng yếu / sạch   (mặc định v9g)
        B = mô hình mạnh, tốt ở vùng đậm         (mặc định v11)
        w = bản đồ trọng số theo vùng

Các cách tính w (mỗi cách là một "mode" trong file kết quả):
    A, B        : từng mô hình riêng (đối chứng)
    avg         : w = 0.5 khắp nơi  -> tách phần lợi do "trộn 2 mô hình" khỏi phần lợi do "theo vùng"
    M           : w = M̂ (RLH của B, đã làm mượt)                 -> mô phỏng v13 dùng M̂
    Mhard       : w = 1[M̂ > 0.5]                                  (làm mượt biên)
    S           : w = clamp(S / s_norm) của B (phóng lên)          -> mô phỏng v13 dùng S
    MS          : w = M̂ · clamp(S / s_norm)
    oracle      : w = vùng mạnh THẬT từ |I − T| (dùng GT, chỉ để biết TRẦN, không dùng được lúc test)

Nếu 'M' (hoặc 'S', 'MS') tốt hơn cả A, B VÀ avg một cách có ý nghĩa  -> tách nhánh vùng mạnh (v13) đáng train.
Nếu chỉ 'oracle' tốt hơn -> ý tưởng đúng nhưng M̂/S chưa đủ chính xác để định vùng.
Nếu cả 'oracle' cũng không hơn -> dừng, chốt mô hình hiện có.

Ví dụ:
    python blend_test.py --ckpt_a V9G.pth --ckpt_b V11.pth --out_dir ./blend
"""
import os
import sys
import argparse

_p = argparse.ArgumentParser()
_p.add_argument('--ckpt_a', required=True, help='Mô hình nền (vd v9g)')
_p.add_argument('--ckpt_b', required=True, help='Mô hình vùng mạnh (vd v11)')
_p.add_argument('--name_a', default='v9g')
_p.add_argument('--name_b', default='v11')
_p.add_argument('--out_dir', default='./blend')
_p.add_argument('--smooth', default=3.0, type=float, help='σ làm mượt bản đồ w (pixel)')
_p.add_argument('--oracle_soft', default=0.05, type=float, help='Độ rộng chuyển tiếp của w oracle quanh ngưỡng vùng mạnh')
_p.add_argument('--num_workers', default=2, type=int)
ARGS, _rest = _p.parse_known_args()

# eval_compare đọc tham số dòng lệnh khi import -> chỉ đưa các tham số của nó
sys.argv = [sys.argv[0], '--out_dir', ARGS.out_dir, '--save_images', '0', '--save_maps', '0',
            '--num_workers', str(ARGS.num_workers)] + _rest
import eval_compare as EC                                  # noqa: E402
import cv2                                                 # noqa: E402
import numpy as np                                         # noqa: E402
import torch                                               # noqa: E402
import torch.nn.functional as F                            # noqa: E402
from torch.utils.data import DataLoader                    # noqa: E402

MODES = ('A', 'B', 'avg', 'M', 'Mhard', 'S', 'MS', 'oracle')


def to_map(t, hw):
    """(1,1,h,w) tensor -> bản đồ numpy (H, W) ở kích thước ảnh."""
    if t is None:
        return None
    t = F.interpolate(t.float(), size=hw, mode='bilinear', align_corners=False)
    return t[0, 0].clamp(0, 1).cpu().numpy()


def smooth(w):
    return w if ARGS.smooth <= 0 else cv2.GaussianBlur(w.astype(np.float32), (0, 0), ARGS.smooth)


def run():
    os.makedirs(ARGS.out_dir, exist_ok=True)
    gtA, grA = EC.load_models(ARGS.ckpt_a)
    gtB, grB = EC.load_models(ARGS.ckpt_b)
    s_norm = float(getattr(gtB, 's_norm', torch.tensor(0.3))) if getattr(gtB, 'use_strength', False) else None
    print(f'A = {ARGS.name_a} | B = {ARGS.name_b} | B có M̂: {getattr(grB, "use_rlh", False)} | '
          f'B có S: {s_norm is not None} (thang {s_norm})')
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
                outA, *_ = gtA(image, grA(image))
                RB = grB(image)
                outB, *_ = gtB(image, RB)
                M = to_map(getattr(grB, 'last_loc', None), (H, W))
                S = getattr(grB, 'last_S', None)
                S = to_map(S / s_norm, (H, W)) if (S is not None and s_norm) else None
            a = outA[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()          # cùng thứ tự kênh với tensor2im
            b = outB[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()

            strong, band, weak = EC.region_masks(img_in, img_gt)
            b0, b1, b2 = EC.bin_masks(img_in, img_gt)
            diff = np.abs(img_in.astype(np.float32) - img_gt.astype(np.float32)).mean(2) / 255.0
            diff = cv2.GaussianBlur(diff, (0, 0), 3)
            ws = {'A': 0.0, 'B': 1.0, 'avg': 0.5,
                  'M': smooth(M) if M is not None else None,
                  'Mhard': smooth((M > 0.5).astype(np.float32)) if M is not None else None,
                  'S': smooth(S) if S is not None else None,
                  'MS': smooth(M * S) if (M is not None and S is not None) else None,
                  'oracle': np.clip((diff - EC.args.strong_thr) / ARGS.oracle_soft + 0.5, 0, 1)}
            line = []
            for mode in MODES:
                w = ws[mode]
                if w is None:
                    continue
                w3 = w if np.isscalar(w) else w[..., None]
                out = w3 * b + (1.0 - w3) * a
                out_img = EC.index.tensor2im(torch.from_numpy(out).permute(2, 0, 1)[None].float())
                _, psnr, ssim = EC.index.quality_assess(out_img, img_gt)
                rows.append({'dataset': ds_name, 'image': name, 'mode': mode, 'psnr': psnr, 'ssim': ssim,
                             'psnr_strong': EC.masked_psnr(out_img, img_gt, strong),
                             'psnr_band': EC.masked_psnr(out_img, img_gt, band),
                             'psnr_weak': EC.masked_psnr(out_img, img_gt, weak),
                             'psnr_none': EC.masked_psnr(out_img, img_gt, b0),
                             'psnr_mid': EC.masked_psnr(out_img, img_gt, b1),
                             'psnr_heavy': EC.masked_psnr(out_img, img_gt, b2),
                             'w_mean': float(np.mean(w))})
                line.append(f'{mode} {psnr:.2f}')
            print(f'  {name}: ' + ' | '.join(line), flush=True)
    return rows


def summarize(rows):
    import pandas as pd
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(ARGS.out_dir, 'blend_per_image.csv'), index=False)
    mets = ['psnr', 'ssim', 'psnr_strong', 'psnr_heavy', 'psnr_band', 'psnr_weak', 'psnr_none']
    out = []
    tbl = d.groupby(['dataset', 'mode'])[mets + ['w_mean']].mean()
    allm = d.groupby('mode')[mets + ['w_mean']].mean()
    allm.index = pd.MultiIndex.from_product([['ALL'], allm.index])
    tbl = pd.concat([tbl, allm])
    out.append('===== TRUNG BÌNH =====\n' + tbl.round(4).to_string())
    piv = d.set_index(['dataset', 'image', 'mode'])
    for ref in ('A', 'B', 'avg'):
        lines = [f'\n===== SO VỚI {ref} ({ {"A": ARGS.name_a, "B": ARGS.name_b, "avg": "trung bình 0.5"}[ref] }) '
                 f'— Δ trung bình, * = Wilcoxon p < 0.05 =====']
        for mode in [m for m in MODES if m != ref and m in d['mode'].unique()]:
            for ds in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard', 'ALL']:
                parts = []
                for k in mets:
                    try:
                        x = piv.xs(mode, level='mode')[k]
                        y = piv.xs(ref, level='mode')[k]
                    except KeyError:
                        continue
                    z = (x - y).dropna()
                    if ds != 'ALL':
                        z = z[z.index.get_level_values(0) == ds]
                    if len(z) < 5:
                        continue
                    p = wilcoxon(z).pvalue if (wilcoxon and (z != 0).any()) else 1.0
                    parts.append(f'{k[5:] if k.startswith("psnr_") else k}: {z.mean():+.3f}{"*" if p < 0.05 else ""}')
                if parts:
                    zz = (piv.xs(mode, level='mode')['psnr'] - piv.xs(ref, level='mode')['psnr']).dropna()
                    if ds != 'ALL':
                        zz = zz[zz.index.get_level_values(0) == ds]
                    lines.append(f'{mode:<7}{ds:<13}' + ' | '.join(parts) + f' | tốt hơn {(zz > 0).mean():.0%}')
        out.append('\n'.join(lines))
    txt = '\n'.join(out)
    print('\n' + txt)
    with open(os.path.join(ARGS.out_dir, 'blend_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print(f'\nĐã lưu: {ARGS.out_dir}/blend_per_image.csv, blend_summary.txt')


if __name__ == '__main__':
    summarize(run())
