# -*- coding: utf-8 -*-
"""
fr0_test.py - Kiểm tra giả thuyết "nền F_R⁰ bị α, g nhân vào" trên checkpoint có sẵn. KHÔNG train.

Encoder VGG không có BN: E(ảnh đen) = F⁰ ≠ 0 (do bias + ReLU), gần như hằng theo không gian (= thành phần DC).
Với R̂ ≈ 0 ở vùng sạch, F_R ≈ F_R⁰. RAGNet trừ đúng 1·F_R⁰ (decoder đã học bù). BandSACM trừ g·(F_I − α·F_R),
nên phần nền bị đổi thành g·(F_I⁰ − α·F_R⁰) thay vì (F_I⁰ − F_R⁰): độ lệch này có mặt ở MỌI chỗ, kể cả vùng sạch.

Tách hiệu BandSACM so với RAGNet (D_RAG = F_I − F_R) ở mỗi dải thành 2 phần (đúng tuyệt đối, chỉ là cộng tuyến tính):
  D − D_RAG = [g·(F_I⁰ − α·F_R⁰) − (F_I⁰ − F_R⁰)]   +   [g·(F̃_I − α·F̃_R) − (F̃_I − F̃_R)]
              └──────── phần do NỀN (off) ────────┘       └──────── phần do NỘI DUNG (cont) ─────┘
  với F̃ = F − F⁰. Đo |off|, |cont|, |D_RAG| theo khối × dải × vùng (sạch / mạnh) ở chế độ normal.

Chế độ chạy (thay phép trừ trong BandSACM lúc suy luận; upy1 là SACM+ không chia dải -> giữ nguyên):
  normal : như checkpoint
  Za     : α chỉ nhân phần nội dung:     D = g·[(F_I − F_R⁰) − α·(F_R − F_R⁰)]
  Z      : α, g chỉ nhân phần nội dung:  D = g·(F̃_I − α·F̃_R) + (F_I⁰ − F_R⁰)
Za, Z đều = RAGNet khi α = g = 1. Decoder đã được train với nền bị nhân, nên Z lúc suy luận chỉ là phép chẩn đoán:
  nếu Z làm vùng sạch tốt lên -> giả thuyết đúng và có lợi; nếu tệ đi thì chưa kết luận (decoder đã thích nghi),
  khi đó dựa vào tỉ lệ |off| / |cont| ở vùng sạch.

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
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

from models.GT import GT_Model
from models.GR import GR_Model
from models.encoder_build import encoder
from models.semantic_prior import detect_backbone
from models.gic import detect_gic
from models.rrm import detect_rrm
from models.rlh import detect_rlh, detect_loc, detect_rlh_lap, detect_rlh_out
from models.band_sacm import detect_v9, BandSACM, haar_dwt
from models.rgain import detect_rgain
from models.trate import detect_trate      # [v9gT]
from models.strength import detect_strength, detect_strength_norm
from utils import index

p = argparse.ArgumentParser('Kiểm tra nền F_R⁰')
p.add_argument('--ckpt', required=True)
p.add_argument('--name', default='v9gn')
p.add_argument('--modes', default='normal,Za,Z')
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--real20', default=''); p.add_argument('--wild', default='')
p.add_argument('--solid', default=''); p.add_argument('--postcard', default='')
p.add_argument('--nature', default='')
p.add_argument('--bins', default='0.01,0.1')
p.add_argument('--out_dir', default='./fr0_test')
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



# ----------------------------------------------------------------------------- thay phép trừ trong BandSACM
CTX = {'mode': 'normal', 'clean': None, 'strong': None}
STAT = defaultdict(list)      # (khối, dải, vùng, đại lượng) -> danh sách trung bình theo ảnh
_orig_fwd = BandSACM.forward


def _bands(x, levels):
    L1 = haar_dwt(x)
    if levels == 2:
        L2 = haar_dwt(L1[0])
        return [L2[0], L2[1], L2[2], L2[3], L1[1], L1[2], L1[3]]
    return [L1[0], L1[1], L1[2], L1[3]]


def _band_name(k, levels):
    if k == 0:
        return 'LL'
    if levels == 2:
        return 'giữa' if k <= 3 else 'H1'
    return 'H'


def _fwd(self, f_i, f_r, f_dec, r, m=None, s=None, m_low=None):
    i0, r0 = self._off
    H, W = f_i.shape[-2:]
    k = 2 ** self.levels
    ph, pw = (-H) % k, (-W) % k
    if ph or pw:
        i0, r0 = [F.pad(t, (0, pw, 0, ph), mode='replicate') for t in (i0, r0)]
    self._ob = (_bands(i0, self.levels), _bands(r0, self.levels))
    self._k = 0
    return _orig_fwd(self, f_i, f_r, f_dec, r, m, s, m_low)


def _region_mean(x, reg):
    """x (1, C, h, w) -> trung bình |x| trên vùng reg (1, 1, H, W ở kích thước ảnh) sau khi co về (h, w)."""
    if reg is None:
        return float('nan')
    w = F.interpolate(reg, size=x.shape[-2:], mode='area')
    sel = (w > 0.99) if CTX['which'] == 'clean' else (w > 0.5)
    if not sel.any():
        return float('nan')
    return x.abs().mean(1, keepdim=True)[sel].mean().item()


def _make_sub(orig_sub):
    def _sub(i_b, r_b, alpha, g, z=None):
        mod = CTX['mod']
        k = mod._k
        mod._k += 1
        i0b, r0b = mod._ob[0][k], mod._ob[1][k]
        gg = 1.0 if g is None else g
        a = alpha if z is None else z * alpha
        if CTX['mode'] == 'normal':
            base = i_b - r_b
            off = gg * (i0b - a * r0b) - (i0b - r0b)
            cont = gg * ((i_b - i0b) - a * (r_b - r0b)) - ((i_b - i0b) - (r_b - r0b))
            band = _band_name(k, mod.levels)
            for reg in ('clean', 'strong'):
                CTX['which'] = reg
                R = CTX[reg]
                for q, t in (('off', off), ('cont', cont), ('base', base), ('r0', r0b), ('r_noi_dung', r_b - r0b)):
                    STAT[(mod._lvl, band, reg, q)].append(_region_mean(t, R))
            return orig_sub(i_b, r_b, alpha, g, z)
        if CTX['mode'] == 'Za':
            d = (i_b - r0b) - a * (r_b - r0b)
            return d if g is None else g * d
        if CTX['mode'] == 'Z':
            return gg * ((i_b - i0b) - a * (r_b - r0b)) + (i0b - r0b)
        raise ValueError(CTX['mode'])
    return _sub


_orig_sub = BandSACM._sub
_patched_sub = _make_sub(_orig_sub)


def _fwd_ctx(self, *a, **kw):
    CTX['mod'] = self
    return _fwd(self, *a, **kw)


BandSACM.forward = _fwd_ctx
BandSACM._sub = staticmethod(_patched_sub)

_F0 = {}


def offsets(gt_m, shape):
    """F⁰ = E(ảnh đen) của Encoder_I và Encoder_R, cùng kích thước ảnh (cache theo kích thước)."""
    if shape not in _F0:
        z = torch.zeros(1, 3, *shape, device=device)
        with torch.no_grad():
            _F0[shape] = (gt_m.Encoder_I(z), gt_m.Encoder_R(z))
    return _F0[shape]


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
    blocks = {}
    for lv, blk in enumerate([gt_m.upy1, gt_m.upy2, gt_m.upy3, gt_m.upy4], 1):
        sc = getattr(blk, 'sacm', None)
        if isinstance(sc, BandSACM):
            assert not sc.use_s and not sc.clean_gate, 'Script này chưa hỗ trợ S / cổng sạch'
            sc._lvl = lv
            blocks[lv] = sc
            print(f'  upy{lv}: BandSACM levels={sc.levels} gate={sc.gate} dc={sc.band_dc} mgate={sc.mgate}')
    assert blocks, 'Checkpoint không có BandSACM'
    enc_idx = {1: 3, 2: 2, 3: 1, 4: 0}          # upy1 dùng x4, upy2 x3, upy3 x2, upy4 x1
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    rows, r0rows = [], []
    for ds, path, resize in TESTSETS:
        if not path or not os.path.isdir(path):
            print(f'[BỎ QUA] {ds}')
            continue
        print(f'\n=== {ds}: {path}')
        STAT.clear()
        for image, tgt, name in DataLoader(TestDataset(path, resize), batch_size=1, num_workers=args.num_workers):
            name = os.path.splitext(name[0])[0]
            image = image.to(device)
            img_in, img_gt = index.tensor2im(image), index.tensor2im(tgt)
            b0, b1, b2 = bin_masks(img_in, img_gt)
            shp = tuple(image.shape[-2:])
            if b0.shape == shp:
                CTX['clean'] = torch.from_numpy(b0.astype(np.float32))[None, None].to(device)
                CTX['strong'] = torch.from_numpy(b2.astype(np.float32))[None, None].to(device)
            else:
                CTX['clean'] = CTX['strong'] = None
            I0, R0 = offsets(gt_m, shp)
            for lv, sc in blocks.items():
                sc._off = (I0[enc_idx[lv]], R0[enc_idx[lv]])
            with torch.no_grad():
                R = gr_m(image)
                for mode in modes:
                    CTX['mode'] = mode
                    out, *_ = gt_m(image, R)
                    o = index.tensor2im(out)
                    _, ps, ss = index.quality_assess(o, img_gt)
                    gain, paff = intensity_stats(o, img_gt)
                    rows.append(dict(dataset=ds, image=name, model=args.name, mode=mode, psnr=ps, ssim=ss,
                                     gain=gain, psnr_affine=paff,
                                     psnr_none=masked_psnr(o, img_gt, b0), psnr_mid=masked_psnr(o, img_gt, b1),
                                     psnr_heavy=masked_psnr(o, img_gt, b2),
                                     frac_none=float(b0.mean()), frac_heavy=float(b2.mean())))
            CTX['mode'] = 'normal'
            print(f'  {name}: ' + ' | '.join(f"{r['mode']} {r['psnr']:.2f}" for r in rows[-len(modes):]))
        for (lv, band, reg, q), vals in sorted(STAT.items()):
            r0rows.append(dict(dataset=ds, block=f'upy{lv}', band=band, region=reg, qty=q, mean=float(np.nanmean(vals))))
    with open(os.path.join(args.out_dir, 'per_image_fr0.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(args.out_dir, 'offset_stats.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'block', 'band', 'region', 'qty', 'mean']); w.writeheader(); w.writerows(r0rows)
    summarize(rows, r0rows, modes)


def summarize(rows, r0rows, modes):
    import pandas as pd
    from scipy.stats import wilcoxon
    df = pd.DataFrame(rows)
    lines = []
    P = lines.append
    groups = {s: df[df.dataset == s] for s in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard'] if s in set(df.dataset)}
    groups['ALL474'] = df[df.dataset.isin(['real20', 'sir_wild', 'sir_solid', 'sir_postcard'])]
    key = ['dataset', 'image']
    ref = df[df['mode'] == 'normal'].set_index(key)
    P('A. Thay phép trừ lúc suy luận: Δ so với normal (* = Wilcoxon p < 0.05; none = vùng sạch, heavy = vùng mạnh ≥ 0.1)')
    for g, d in groups.items():
        P(f'\n--- {g}')
        P(f"{'mode':7s} {'PSNR':>7s} {'ΔPSNR':>8s} {'tốt hơn':>8s} {'p':>8s} {'gain':>6s} {'Δaffine':>8s} {'Δnone':>7s} {'Δmid':>7s} {'Δheavy':>7s}")
        r0 = ref.loc[ref.index.intersection(d.set_index(key).index)]
        for m in modes:
            o = d[d['mode'] == m].set_index(key).loc[r0.index]
            dl = o.psnr.values - r0.psnr.values
            pv = wilcoxon(dl).pvalue if (m != 'normal' and not np.allclose(dl, 0) and len(dl) >= 5) else float('nan')
            P(f"{m:7s} {o.psnr.mean():7.3f} {dl.mean():+8.3f} {(dl > 0).mean() * 100:7.1f}% {pv:8.3g} {o.gain.mean():6.3f} "
              f"{(o.psnr_affine - r0.psnr_affine).mean():+8.3f} {np.nanmean(o.psnr_none - r0.psnr_none):+7.2f} "
              f"{np.nanmean(o.psnr_mid - r0.psnr_mid):+7.2f} {np.nanmean(o.psnr_heavy - r0.psnr_heavy):+7.2f}" + ('  *' if pv < 0.05 else ''))
    if r0rows:
        t = pd.DataFrame(r0rows)
        t = t[t.dataset.isin(['sir_postcard', 'sir_solid'])]
        pv = t.pivot_table(index=['dataset', 'block', 'band', 'region'], columns='qty', values='mean')
        pv['off/cont'] = pv['off'] / pv['cont']
        pv['off/base'] = pv['off'] / pv['base']
        pv['r0/nội_dung_R'] = pv['r0'] / pv['r_noi_dung']
        P('\nB. Tách hiệu BandSACM so với RAGNet (chế độ normal), trung bình |.| theo kênh:')
        P('   off  = phần do nền F⁰ bị α, g nhân;  cont = phần do nội dung;  base = |F_I − F_R| (RAGNet)')
        P('   r0   = |F_R⁰|;  r_noi_dung = |F_R − F_R⁰| (phản xạ thật trong feature)')
        P('   Giả thuyết ĐÚNG nếu ở vùng SẠCH: off/cont > 1 (nền chiếm phần lớn thay đổi), nhất là dải LL ở upy3.')
        P(pv[['base', 'off', 'cont', 'off/cont', 'off/base', 'r0', 'r_noi_dung', 'r0/nội_dung_R']].round(4).to_string())
    txt = '\n'.join(lines)
    print('\n' + txt)
    open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8').write(txt)


if __name__ == '__main__':
    main()
