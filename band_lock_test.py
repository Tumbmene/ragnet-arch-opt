# -*- coding: utf-8 -*-
"""
band_lock_test.py - Kiểm tra giả thuyết "g ở dải LL làm tối ảnh" trên checkpoint có sẵn. KHÔNG train.

Mỗi ảnh: chạy G_R một lần, rồi chạy G_T nhiều lần, mỗi lần khóa một phần của BandSACM:
  normal : giữ nguyên
  A      : g_LL = 1                  (bỏ cổng nhân ở dải thấp)
  An     : g_LL / mean(g_LL)         (giữ hình dạng của g_LL, bỏ phần làm tối/sáng đều)
  B      : α_LL = 1                  (dải thấp trừ đúng 1·R như RAGNet, vẫn còn g)
  C      : α_LL = 1, g_LL = 1        (dải thấp y hệt RAGNet: F_I − F_R)
  D      : g = 1 ở MỌI dải           (tắt hẳn cổng g)
  I      : α = 1, g = 1 ở MỌI dải    (BandSACM không chỉnh biên độ nữa, chỉ còn dlogit)
Dải LL = LL2 ở khối 2 tầng (upy3, upy4) và LL1 ở khối 1 tầng (upy2). upy1 không chia dải -> không đổi.
--lock_levels chọn khối bị khóa (mặc định 2,3,4 = upy2, upy3, upy4).

Đầu ra (--out_dir):
  per_image_lock.csv    : PSNR/SSIM/gain/psnr_affine/vùng none-mid-heavy cho từng ảnh × chế độ
  gstats.csv            : α, g trung bình của dải LL theo khối, theo tập (chế độ normal)
  summary.txt           : bảng tổng hợp + Δ so với normal + Wilcoxon
"""
import os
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
from models.semantic_prior import detect_backbone
from models.gic import detect_gic
from models.rrm import detect_rrm
from models.rlh import detect_rlh, detect_loc, detect_rlh_lap, detect_rlh_out
from models.band_sacm import detect_v9, BandSACM
from models.rgain import detect_rgain
from models.trate import detect_trate      # [v9gT]
from models.strength import detect_strength, detect_strength_norm
from utils import index

p = argparse.ArgumentParser('Khóa g / α ở dải LL của BandSACM')
p.add_argument('--ckpt', required=True)
p.add_argument('--name', default='v9gn')
p.add_argument('--modes', default='normal,A,An,B,C,D')
p.add_argument('--lock_levels', default='2,3,4', help='Khối up bị khóa: 1..4 = upy1..upy4')
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--real20', default=''); p.add_argument('--wild', default='')
p.add_argument('--solid', default=''); p.add_argument('--postcard', default='')
p.add_argument('--nature', default='')
p.add_argument('--bins', default='0.01,0.3')
p.add_argument('--save_images', default=0, type=int, help='1 = lưu ảnh kết quả mỗi chế độ (chỉ Postcard)')
p.add_argument('--out_dir', default='./band_lock')
p.add_argument('--num_workers', default=2, type=int)
args = p.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(args.out_dir, exist_ok=True)


# ----------------------------------------------------------------------------- dữ liệu (giống eval_compare)
def find_dir(name, parent_hint=None):
    for root, dirs, _ in os.walk(args.search_root):
        base = os.path.basename(root.rstrip('/'))
        if base == name and (parent_hint is None or parent_hint in root) and 'blended' in dirs and 'transmission_layer' in dirs:
            return root
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


TESTSETS = [
    ('real20', args.real20 or find_dir('real20'), True),
    ('sir_wild', args.wild or find_dir('withgt', 'WildSceneDataset') or find_dir('WildSceneDataset'), False),
    ('sir_solid', args.solid or find_dir('SolidObjectDataset'), False),
    ('sir_postcard', args.postcard or find_dir('PostcardDataset'), False),
    ('nature20', args.nature or find_dir('nature20'), False),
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


# ----------------------------------------------------------------------------- model (giống eval_compare.load_models)
def load(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if 'GT_state' not in ck and 'state_dict_T' in ck:
        ck = {'GT_state': ck['state_dict_T'], 'GR_state': ck['state_dict_R'], 'epoch': ck.get('epoch', 'pretrain')}
    S_T, S_R = ck['GT_state'], ck['GR_state']
    use_sacm = any('.sacm.' in k for k in S_T)
    version = 'v2' if any('head_mask' in k for k in S_T) else 'v1'
    bb_t, bb_r = detect_backbone(S_T), detect_backbone(S_R)
    use_gic, gic_use_r = detect_gic(S_T)
    st_r, st_t = detect_strength(S_R, S_T)
    if st_t and 's_norm' not in S_T:
        S_T['s_norm'] = torch.tensor(0.3)
    gt = GT_Model(encoder(), encoder(), use_sacm=use_sacm, sacm_version=version,
                  use_prior=bb_t is not None, prior_backbone=bb_t or 'maxvit', prior_pretrained=False,
                  use_gic=use_gic, gic_use_r=gic_use_r, use_loc=detect_loc(S_T),
                  **detect_v9(S_T), **detect_rgain(S_T), **detect_trate(S_T), use_strength=st_t,
                  strength_norm=detect_strength_norm(S_T), band_loc=detect_rlh_out(S_R) == 2).to(device)
    use_tb = any(k.startswith('tb') for k in S_R)
    tb_blocks = len({k.split('.')[2] for k in S_R if k.startswith('tb4.blocks.')}) if use_tb else 1
    gr = GR_Model(encoder(), use_tb=use_tb, tb_blocks=tb_blocks,
                  use_prior=bb_r is not None, prior_backbone=bb_r or 'maxvit', prior_pretrained=False,
                  use_rrm=detect_rrm(S_R), use_rlh=detect_rlh(S_R), use_strength=st_r,
                  rlh_lap=detect_rlh_lap(S_R), rlh_out=detect_rlh_out(S_R)).to(device)
    gt.bind_gr(gr)
    gt.load_state_dict(S_T, strict=True); gr.load_state_dict(S_R, strict=True)
    gt.eval(); gr.eval()
    print(f'Loaded {path}  epoch={ck.get("epoch", "?")}  band_cfg={detect_v9(S_T)}')
    return gt, gr


# ----------------------------------------------------------------------------- khóa dải LL
LOCK = {'mode': 'normal'}
GSTAT = defaultdict(list)          # (khối, 'a'|'g') -> danh sách giá trị trung bình dải LL (chế độ normal)
_orig_ag, _orig_fwd = BandSACM._ag, BandSACM.forward


def _ag_locked(self, t, m, ts=None, s=None):
    alpha, g = _orig_ag(self, t, m, ts, s)
    k = self._ag_calls
    self._ag_calls += 1
    is_low = (k == 0)                              # forward gọi _ag theo thứ tự: LL, dải giữa/cao, H1
    mode = LOCK['mode']
    if mode == 'normal':
        if is_low:
            GSTAT[(self._lvl, 'a')].append(alpha.mean().item())
            if g is not None:
                GSTAT[(self._lvl, 'g')].append(g.mean().item())
                GSTAT[(self._lvl, 'g_min')].append(g.amin(dim=(2, 3)).mean().item())
        return alpha, g
    if not self._locked:
        return alpha, g
    if (is_low and mode in ('B', 'C')) or mode == 'I':
        alpha = torch.ones_like(alpha)
    if g is not None:
        if (is_low and mode in ('A', 'C')) or mode in ('D', 'I'):
            g = torch.ones_like(g)
        elif is_low and mode == 'An':
            g = g / g.mean(dim=(2, 3), keepdim=True).clamp_min(1e-3)
    return alpha, g


def _fwd_counted(self, *a, **kw):
    self._ag_calls = 0
    return _orig_fwd(self, *a, **kw)


BandSACM._ag, BandSACM.forward = _ag_locked, _fwd_counted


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


# ----------------------------------------------------------------------------- chạy
def main():
    gt_m, gr_m = load(args.ckpt)
    lock_lv = {int(x) for x in args.lock_levels.split(',') if x.strip()}
    n_band = 0
    for lv, blk in enumerate([gt_m.upy1, gt_m.upy2, gt_m.upy3, gt_m.upy4], 1):
        sc = getattr(blk, 'sacm', None)
        if isinstance(sc, BandSACM):
            sc._lvl, sc._locked = lv, lv in lock_lv
            n_band += 1
            print(f'  upy{lv}: BandSACM levels={sc.levels} gate={sc.gate} khóa={sc._locked}')
    assert n_band, 'Checkpoint không có BandSACM (không phải v9*)'
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    rows, gst_rows = [], []
    for ds, path, resize in TESTSETS:
        if not path or not os.path.isdir(path):
            print(f'[BỎ QUA] {ds}')
            continue
        print(f'\n=== {ds}: {path}')
        GSTAT.clear()
        img_dir = os.path.join(args.out_dir, 'images', ds)
        if args.save_images and ds == 'sir_postcard':
            os.makedirs(img_dir, exist_ok=True)
        for image, tgt, name in DataLoader(TestDataset(path, resize), batch_size=1, num_workers=args.num_workers):
            name = os.path.splitext(name[0])[0]
            image = image.to(device)
            img_in, img_gt = index.tensor2im(image), index.tensor2im(tgt)
            b0, b1, b2 = bin_masks(img_in, img_gt)
            with torch.no_grad():
                R = gr_m(image)                        # G_R một lần; G_T chạy lại theo từng chế độ
                for mode in modes:
                    LOCK['mode'] = mode
                    out, *_ = gt_m(image, R)
                    o = index.tensor2im(out)
                    _, ps, ss = index.quality_assess(o, img_gt)
                    gain, paff = intensity_stats(o, img_gt)
                    rows.append(dict(dataset=ds, image=name, model=args.name, mode=mode, psnr=ps, ssim=ss,
                                     gain=gain, psnr_affine=paff,
                                     psnr_none=masked_psnr(o, img_gt, b0), psnr_mid=masked_psnr(o, img_gt, b1),
                                     psnr_heavy=masked_psnr(o, img_gt, b2),
                                     frac_none=float(b0.mean()), frac_heavy=float(b2.mean())))
                    if args.save_images and ds == 'sir_postcard':
                        cv2.imwrite(os.path.join(img_dir, f'{name}_{mode}.png'), o)
            LOCK['mode'] = 'normal'
            if args.save_images and ds == 'sir_postcard':
                cv2.imwrite(os.path.join(img_dir, f'{name}_input.png'), img_in)
                cv2.imwrite(os.path.join(img_dir, f'{name}_gt.png'), img_gt)
            print(f'  {name}: ' + ' | '.join(f"{r['mode']} {r['psnr']:.2f}" for r in rows[-len(modes):]))
        for (lv, key), vals in sorted(GSTAT.items()):
            gst_rows.append(dict(dataset=ds, block=f'upy{lv}', stat=f'LL_{key}', mean=float(np.mean(vals))))
    with open(os.path.join(args.out_dir, 'per_image_lock.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(args.out_dir, 'gstats.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'block', 'stat', 'mean']); w.writeheader(); w.writerows(gst_rows)
    summarize(rows, gst_rows, modes)


def summarize(rows, gst_rows, modes):
    import pandas as pd
    from scipy.stats import wilcoxon
    df = pd.DataFrame(rows)
    lines = []
    P = lines.append
    sets = [s for s in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard', 'nature20'] if s in set(df.dataset)]
    groups = {s: df[df.dataset == s] for s in sets}
    groups['ALL474'] = df[df.dataset.isin(['real20', 'sir_wild', 'sir_solid', 'sir_postcard'])]
    groups['SIR2'] = df[df.dataset.isin(['sir_wild', 'sir_solid', 'sir_postcard'])]
    P('PSNR / SSIM theo chế độ')
    tab = {m: {g: f"{d[d['mode'] == m].psnr.mean():.3f}/{d[d['mode'] == m].ssim.mean():.4f}" for g, d in groups.items()} for m in modes}
    P(pd.DataFrame(tab).T.to_string())
    key = ['dataset', 'image']
    ref = df[df['mode'] == 'normal'].set_index(key)
    for g, d in groups.items():
        P(f'\n--- {g}: Δ so với normal (* = Wilcoxon p < 0.05)')
        P(f"{'mode':7s} {'ΔPSNR':>8s} {'tốt hơn':>8s} {'p':>8s} {'ΔSSIM':>8s} {'gain':>6s} {'Δaffine':>8s} {'Δnone':>7s} {'Δmid':>7s} {'Δheavy':>7s}")
        r0 = ref.loc[ref.index.intersection(d.set_index(key).index)]
        for m in modes:
            o = d[d['mode'] == m].set_index(key).loc[r0.index]
            dl = o.psnr.values - r0.psnr.values
            pv = wilcoxon(o.psnr.values, r0.psnr.values).pvalue if (m != 'normal' and not np.allclose(dl, 0) and len(dl) >= 5) else float('nan')
            P(f"{m:7s} {dl.mean():+8.3f} {(dl > 0).mean() * 100:7.1f}% {pv:8.3g} {(o.ssim - r0.ssim).mean():+8.4f} "
              f"{o.gain.mean():6.3f} {(o.psnr_affine - r0.psnr_affine).mean():+8.3f} "
              f"{np.nanmean(o.psnr_none - r0.psnr_none):+7.2f} {np.nanmean(o.psnr_mid - r0.psnr_mid):+7.2f} "
              f"{np.nanmean(o.psnr_heavy - r0.psnr_heavy):+7.2f}" + ('  *' if pv < 0.05 else ''))
    if gst_rows:
        P('\nα, g trung bình của dải LL (chế độ normal); g_min = trung bình của min theo không gian')
        P(pd.DataFrame(gst_rows).pivot_table(index=['block', 'stat'], columns='dataset', values='mean').round(4).to_string())
    txt = '\n'.join(lines)
    print('\n' + txt)
    open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8').write(txt)


if __name__ == '__main__':
    main()
