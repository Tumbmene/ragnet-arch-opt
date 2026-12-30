# -*- coding: utf-8 -*-
"""
intensity_test.py - Mang co "mu cuong do" khong? KHONG train.

Gia thuyet: BatchNorm2d(track_running_stats=False) luon dung thong ke cua batch (ca luc eval). Luc danh gia
batch = 1 nen moi BN thanh Instance Norm: trung binh va do lech chuan theo kenh CUA CHINH ANH DO bi bo di.
Neu dung, mang khong biet anh vao sang hay toi -> dau ra gan nhu khong doi khi nhan anh vao voi k.

Phep do: cho anh k*I (k quanh 1), so T_hat voi k*T.
  doc = d log mean(T_hat) / d log k, khop tuyen tinh tren cac k, tinh theo TUNG ANH roi lay trung binh.
     doc ~ 1 -> mang theo dung do sang dau vao (KHONG mu cuong do) -> sua BN vo ich.
     doc ~ 0 -> mang mu cuong do -> gia thuyet BN dung.
  dPSNR(k) = PSNR(T_hat(k*I), k*T) - PSNR o k=1. Mang dung equivariant thi dPSNR = 0 o moi k.

Che do:
  normal : nhu checkpoint
  bnfix  : MOI BatchNorm dung lai thong ke da bat o lan chay k=1 (thay vi tinh lai theo anh da nhan k).
           Neu doc nhay tu ~0 len gan 1 khi doi normal -> bnfix thi CHINH BN la co che gay ra.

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
import torch.nn as nn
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

p = argparse.ArgumentParser('Mang co mu cuong do khong')
p.add_argument('--ckpt', required=True, help='Mot duong dan, hoac nhieu: ten=duongdan,ten2=duongdan2')
p.add_argument('--name', default='')
p.add_argument('--ks', default='0.8,0.9,1.0,1.1')
p.add_argument('--modes', default='normal,bnfix')
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--real20', default=''); p.add_argument('--wild', default='')
p.add_argument('--solid', default=''); p.add_argument('--postcard', default='')
p.add_argument('--nature', default='')
p.add_argument('--bins', default='0.01,0.3')
p.add_argument('--out_dir', default='./intensity')
p.add_argument('--max_per_set', default=0, type=int, help='>0 = chi lay N anh dau moi tap (chay nhanh)')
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



# ----------------------------------------------------------------------------- BatchNorm dung lai thong ke
BN = {'mode': 'normal'}          # normal | capture | replay
BN_CACHE = {}
PROBE = {'on': False, 'rec': {}}   # do do sang "song sot" qua tung tang
_bn_patched = set()


def _bn_forward(self, x):
    mode = BN['mode']
    key = id(self)
    if mode == 'replay' and key in BN_CACHE:
        mu, var = BN_CACHE[key]
    else:
        mu = x.mean(dim=(0, 2, 3), keepdim=True)
        var = x.var(dim=(0, 2, 3), unbiased=False, keepdim=True)
        if mode == 'capture':
            BN_CACHE[key] = (mu, var)
    y = (x - mu) / torch.sqrt(var + self.eps)
    if self.weight is not None:
        y = y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
    if PROBE['on']:
        nm = getattr(self, '_pname', 'bn')
        PROBE['rec'][nm + ' (vao)'] = x.abs().mean().item()
        PROBE['rec'][nm + ' (ra)'] = y.abs().mean().item()
    return y


def patch_bn(models):
    """models: [(tag, module)]. Thay forward cua moi BatchNorm2d KHONG co running stats."""
    import types
    n = 0
    for tag, m in models:
        for name, mod in m.named_modules():
            if isinstance(mod, nn.BatchNorm2d) and mod.running_mean is None:
                mod._pname = f'{tag}.{name}'
                if id(mod) not in _bn_patched:
                    mod.forward = types.MethodType(_bn_forward, mod)
                    _bn_patched.add(id(mod))
                    n += 1
    return n


def hook_encoders(gt_m, gr_m):
    """Ghi mean|.| cua 5 dau ra encoder (VGG, KHONG co BN) -> moc so sanh: o day do sang con nguyen."""
    def mk(tag):
        def h(mod, inp, out):
            if PROBE['on']:
                PROBE['rec'][f'{tag}.vao'] = inp[0].abs().mean().item()
                for i, t in enumerate(out, 1):
                    PROBE['rec'][f'{tag}.x{i}'] = t.abs().mean().item()
        return h
    gt_m.Encoder_I.register_forward_hook(mk('ENC_I'))
    gt_m.Encoder_R.register_forward_hook(mk('ENC_R'))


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



# ----------------------------------------------------------------------------- chay
def main():
    specs = []
    for part in args.ckpt.split(','):
        part = part.strip()
        if not part:
            continue
        nm, pth = part.split('=', 1) if '=' in part else ((args.name or 'model'), part)
        specs.append((nm.strip(), pth.strip()))
    ks = [float(x) for x in args.ks.split(',')]
    assert 1.0 in ks, '--ks phai chua 1.0 (moc so sanh)'
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    rows, prb = [], []
    for nm, pth in specs:
        gt_m, gr_m = load(pth)
        nbn = patch_bn([('GT', gt_m), ('GR', gr_m)])
        hook_encoders(gt_m, gr_m)
        print(f'  [{nm}] da thay {nbn} lop BatchNorm khong co running stats')
        for ds, path, resize in TESTSETS:
            if not path or not os.path.isdir(path):
                continue
            print(f'\n=== [{nm}] {ds}')
            for _i, (image, tgt, name) in enumerate(DataLoader(TestDataset(path, resize), batch_size=1, num_workers=args.num_workers)):
                if args.max_per_set and _i >= args.max_per_set:
                    break
                name = os.path.splitext(name[0])[0]
                image, tgt = image.to(device), tgt.to(device)
                for mode in modes:
                    BN_CACHE.clear()
                    with torch.no_grad():
                        for k in sorted(ks, key=lambda v: abs(v - 1.0)):   # k=1 chay TRUOC de bat thong ke
                            ik, tk = torch.clamp(image * k, 0, 1), torch.clamp(tgt * k, 0, 1)
                            BN['mode'] = ('capture' if k == 1.0 else 'replay') if mode == 'bnfix' else 'normal'
                            PROBE['on'], PROBE['rec'] = True, {}
                            R = gr_m(ik)
                            out, *_ = gt_m(ik, R)
                            PROBE['on'] = False
                            prb.append(dict(model=nm, dataset=ds, image=name, mode=mode, k=k,
                                            **{'ANH_VAO': float(ik.abs().mean()), 'T_HAT': float(out.abs().mean())},
                                            **PROBE['rec']))
                            o, g = index.tensor2im(out), index.tensor2im(tk)
                            _, ps, ss = index.quality_assess(o, g)
                            rows.append(dict(model=nm, dataset=ds, image=name, mode=mode, k=k, psnr=ps, ssim=ss,
                                             mean_out=float(out.mean()), mean_in=float(ik.mean()),
                                             mean_gt=float(tk.mean()), clip_in=float((image * k > 1).float().mean())))
                    BN['mode'] = 'normal'
                sel = [r for r in rows[-len(modes) * len(ks):] if r['mode'] == modes[0]]
                print(f"  {name}: " + ' | '.join(f"k{r['k']:g} {r['psnr']:.2f}" for r in sorted(sel, key=lambda r: r['k'])))
        del gt_m, gr_m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    with open(os.path.join(args.out_dir, 'per_image_int.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    import pandas as _pd
    _pd.DataFrame(prb).to_csv(os.path.join(args.out_dir, 'probe.csv'), index=False)
    summarize(rows, prb, ks, modes)


def summarize(rows, prb, ks, modes):
    import pandas as pd
    df = pd.DataFrame(rows)
    lines = []
    P = lines.append
    lk = np.log(np.array(sorted(ks)))
    lk_c = lk - lk.mean()
    denom = float((lk_c ** 2).sum())

    def slope(sub):
        out = []
        for _, g in sub.groupby(['model', 'dataset', 'image', 'mode']):
            g = g.sort_values('k')
            if len(g) != len(ks):
                continue
            y = np.log(np.clip(g.mean_out.values, 1e-6, None))
            out.append(float((lk_c * (y - y.mean())).sum() / denom))
        return float(np.mean(out)) if out else float('nan')

    P('A. DOC  d log mean(T_hat) / d log k   (1.0 = theo dung do sang dau vao; 0.0 = mu cuong do)')
    sets = [s for s in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard'] if s in set(df.dataset)]
    P(f"{'model':9s} {'mode':7s} " + ' '.join(f'{s[:9]:>9s}' for s in sets) + f" {'TAT CA':>9s}")
    for nm in df.model.unique():
        for mode in modes:
            sub = df[(df.model == nm) & (df['mode'] == mode)]
            vals = [slope(sub[sub.dataset == s]) for s in sets] + [slope(sub)]
            P(f"{nm:9s} {mode:7s} " + ' '.join(f'{v:9.3f}' for v in vals))
    P('')
    P('B. dPSNR(k) so voi k = 1  (equivariant hoan hao thi = 0 o moi k)')
    for nm in df.model.unique():
        for mode in modes:
            sub = df[(df.model == nm) & (df['mode'] == mode)]
            base = sub[sub.k == 1.0].set_index(['dataset', 'image']).psnr
            P(f'\n--- {nm} / {mode}   (PSNR o k=1: {base.mean():.3f})')
            P(f"{'k':>6s} " + ' '.join(f'{s[:9]:>9s}' for s in sets) + f" {'TAT CA':>9s} {'clip_in%':>9s}")
            for k in sorted(ks):
                o = sub[sub.k == k].set_index(['dataset', 'image'])
                d = (o.psnr - base).dropna()
                cols = [d[[i for i in d.index if i[0] == s]].mean() for s in sets]
                P(f"{k:6.2f} " + ' '.join(f'{c:+9.3f}' for c in cols) + f" {d.mean():+9.3f} {o.clip_in.mean() * 100:9.2f}")
    P('')
    P('C. mean(T_hat) / mean(anh vao) theo k (ti le truyen trung binh; mang theo dung do sang thi gan nhu hang)')
    for nm in df.model.unique():
        for mode in modes:
            sub = df[(df.model == nm) & (df['mode'] == mode)]
            P(f"{nm:9s} {mode:7s} " + ' '.join(f'k{k:g}={(sub[sub.k == k].mean_out / sub[sub.k == k].mean_in).mean():.4f}' for k in sorted(ks)))
    P('')
    P('D. DO SANG SONG SOT QUA TUNG TANG: doc d log mean|activation| / d log k (che do normal)')
    P('   ANH_VAO phai = 1.000. Tang nao tut ve gan 0 la noi do sang tuyet doi bi mat.')
    pb = pd.DataFrame(prb)
    if len(pb):
        pb = pb[pb['mode'] == modes[0]]
        taps = [c for c in pb.columns if c not in ('model', 'dataset', 'image', 'mode', 'k')]
        for nm in pb.model.unique():
            sub = pb[pb.model == nm]
            P(f'\n--- {nm} / {modes[0]}')
            res = []
            for t in taps:
                vals = []
                for _, g in sub.groupby(['dataset', 'image']):
                    g = g.sort_values('k')
                    if len(g) != len(ks) or g[t].isna().any() or (g[t] <= 0).any():
                        continue
                    y = np.log(g[t].values)
                    vals.append(float((lk_c * (y - y.mean())).sum() / denom))
                if vals:
                    res.append((t, float(np.mean(vals))))
            order = ['ANH_VAO'] + [t for t, _ in res if t.startswith('ENC')] + \
                    [t for t, _ in res if t.startswith(('GR.', 'GT.'))] + ['T_HAT']
            seen = set()
            for t in order:
                for tt, v in res:
                    if tt == t and tt not in seen:
                        seen.add(tt)
                        P(f'   {tt:46s} {v:7.3f}')
    P('')
    P('CACH DOC')
    P('  doc (bang A) gan 0  -> mang mu cuong do. Neu bnfix lam doc tang ro -> BatchNorm chinh la co che.')
    P('                         => dang lam v13 (chuan hoa giu cuong do).')
    P('  doc gan 1           -> mang KHONG mu cuong do. Sai cuong do den tu cho khac (mo ho noi tai I = T + R,')
    P('                         hoac lech sang trong du lieu train). => KHONG nen sua BN.')
    P('  bnfix ~ normal      -> BN khong phai co che, du doc bang bao nhieu.')
    P('  Bo qua cac k co clip_in% lon (tren ~2%), vi luc do anh vao da bi cat ngon.')
    P('  Bang D chi ra CHINH XAC tang nao lam mat do sang. Day la bang quan trong nhat.')
    P('  Luu y: bnfix la doi chung YEU. Encoder co bias + ReLU va partial-conv co chia mask_avg,')
    P('    nen giu nguyen thong ke BN van KHONG the cho equivariance hoan hao. bnfix tang doc = BN co phan,')
    P('    bnfix khong doi = chua ket luan duoc ve BN; luc do hay doc bang D.')
    txt = '\n'.join(lines)
    print('\n' + txt)
    open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8').write(txt)


if __name__ == '__main__':
    main()
