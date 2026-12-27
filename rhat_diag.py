# -*- coding: utf-8 -*-
"""
rhat_diag.py - R_hat sai o dau? KHONG train.

Moc that: R* = clamp(I - T, 0, 1).

PHAN A - tach loi cua R_hat (chi can chay G_R):
  E0 = ||R_hat - R*||^2
  s  = he so TOT NHAT theo tung kenh (bien do toan cuc):  s = <R_hat,R*>/<R_hat,R_hat>
       s > 1 => R_hat qua NHO.   E_s = ||s*R_hat - R*||^2
  g  = he so TOT NHAT theo tung vung (binh phuong toi thieu cuc bo, Gauss sigma=15): E_g = ||g*R_hat - R*||^2
  => phan do BIEN DO toan cuc  = 1 - E_s/E0
     phan do BIEN DO theo vung = E_s/E0 - E_g/E0
     phan CON LAI (E_g/E0)     = sai VI TRI / CAU TRUC (he so nao cung khong sua duoc)
  Kem: NCC(R_hat, R*), nang luong theo vung sach / vung manh (bao dong gia vs bo sot).

PHAN B - oracle +X dB den tu dau? (thay R_hat dua vao G_T, M_hat giu nguyen cua mo hinh):
  normal        : R_hat
  zero          : R_hat = 0            (G_T phu thuoc R_hat den dau)
  oracle        : R*                   (muc tran)
  oracle_amp    : s * R_hat            (chi sua bien do toan cuc)
  oracle_gain   : g * R_hat            (chi sua bien do theo vung)
  oracle_low    : low(R*) + high(R_hat)   (chi sua phan tan so thap)
  oracle_high   : low(R_hat) + high(R*)   (chi sua phan tan so cao = canh/cau truc)
  oracle_strong : R* trong vung phan xa manh, R_hat o ngoai
  oracle_clean  : R* trong vung sach    (chi xoa bao dong gia)
Moi che do dung GT -> chi la phep chan doan, KHONG phai ket qua cong bo.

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
from models.band_sacm import detect_v9, BandSACM
from models.rgain import detect_rgain
from models.trate import detect_trate      # [v9gT]
from models.strength import detect_strength, detect_strength_norm
from utils import index

p = argparse.ArgumentParser('R_hat sai o dau')
p.add_argument('--ckpt', required=True, help='Mot duong dan, hoac nhieu: ten=duongdan,ten2=duongdan2')
p.add_argument('--name', default='')
p.add_argument('--modes', default='normal,zero,oracle,oracle_amp,oracle_gain,oracle_low,oracle_high,oracle_strong,oracle_clean')
p.add_argument('--max_per_set', default=0, type=int)
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--real20', default=''); p.add_argument('--wild', default='')
p.add_argument('--solid', default=''); p.add_argument('--postcard', default='')
p.add_argument('--nature', default='')
p.add_argument('--bins', default='0.01,0.1')
p.add_argument('--out_dir', default='./rhat_diag')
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
                  rlh_lap=detect_rlh_lap(S_R), rlh_out=detect_rlh_out(S_R), use_hfd=any(k.startswith('hfd.') for k in S_R)).to(device)
    gt.bind_gr(gr)
    gt.load_state_dict(S_T, strict=True); gr.load_state_dict(S_R, strict=True)
    gt.eval(); gr.eval()
    print(f'Loaded {path}  epoch={ck.get("epoch", "?")}  band_cfg={detect_v9(S_T)}')
    return gt, gr



# ----------------------------------------------------------------------------- cong cu
def gauss(x, sigma):
    """Lam mo Gauss tach truc, giu nguyen so kenh."""
    k = int(2 * round(3 * sigma) + 1)
    t = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    w = torch.exp(-t ** 2 / (2 * sigma ** 2)); w = w / w.sum()
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode='reflect'), w.view(1, 1, 1, k).expand(C, 1, 1, k), groups=C)
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode='reflect'), w.view(1, 1, k, 1).expand(C, 1, k, 1), groups=C)


def fit_scalar(rh, rs):
    """s theo tung kenh: argmin ||s*rh - rs||^2."""
    num = (rh * rs).sum(dim=(2, 3), keepdim=True)
    den = (rh * rh).sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    return (num / den).clamp(0.0, 10.0)


def fit_gain(rh, rs, sigma=15.0):
    """g(x) theo tung vung: binh phuong toi thieu cuc bo."""
    num = gauss(rh * rs, sigma)
    den = gauss(rh * rh, sigma).clamp_min(1e-6)
    return (num / den).clamp(0.0, 5.0)


def make_R(mode, rh, rs, m_strong, m_clean):
    if mode == 'normal':
        return rh
    if mode == 'zero':
        return torch.zeros_like(rh)
    if mode == 'oracle':
        return rs
    if mode == 'oracle_amp':
        return (fit_scalar(rh, rs) * rh).clamp(0, 1)
    if mode == 'oracle_gain':
        return (fit_gain(rh, rs) * rh).clamp(0, 1)
    if mode == 'oracle_low':
        return (gauss(rs, 4.0) + (rh - gauss(rh, 4.0))).clamp(0, 1)
    if mode == 'oracle_high':
        return (gauss(rh, 4.0) + (rs - gauss(rs, 4.0))).clamp(0, 1)
    if mode == 'oracle_strong':
        return rs * m_strong + rh * (1 - m_strong)
    if mode == 'oracle_clean':
        return rs * m_clean + rh * (1 - m_clean)
    raise ValueError(mode)


def rhat_stats(rh, rs, m_strong, m_clean):
    """PHAN A: tach loi cua R_hat."""
    e = lambda a, b: float(((a - b) ** 2).sum())
    E0 = e(rh, rs)
    s = fit_scalar(rh, rs)
    g = fit_gain(rh, rs)
    E_s, E_g = e(s * rh, rs), e(g * rh, rs)
    f = lambda x, msk: float((x * msk).sum() / msk.sum().clamp_min(1)) if msk.sum() > 0 else float('nan')
    rhm, rsm = rh.mean(1, keepdim=True), rs.mean(1, keepdim=True)
    a, b = rh - rh.mean(), rs - rs.mean()
    ncc = float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-8))
    return dict(
        s=float(s.mean()), E0=E0,
        p_zero=1 - float((rs ** 2).sum()) / max(E0, 1e-12),
        p_amp_global=1 - E_s / max(E0, 1e-12),
        p_amp_local=(E_s - E_g) / max(E0, 1e-12),
        p_struct=E_g / max(E0, 1e-12),
        ncc=ncc,
        energy_ratio=float(rh.abs().sum() / rs.abs().sum().clamp_min(1e-8)),
        rhat_clean=f(rhm, m_clean), rstar_clean=f(rsm, m_clean),
        rhat_strong=f(rhm, m_strong), rstar_strong=f(rsm, m_strong))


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
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    rows, arows = [], []
    for nm, pth in specs:
        gt_m, gr_m = load(pth)
        for ds, path, resize in TESTSETS:
            if not path or not os.path.isdir(path):
                continue
            print(f'\n=== [{nm}] {ds}')
            for _i, (image, tgt, name) in enumerate(DataLoader(TestDataset(path, resize), batch_size=1, num_workers=args.num_workers)):
                if args.max_per_set and _i >= args.max_per_set:
                    break
                name = os.path.splitext(name[0])[0]
                image, tgt = image.to(device), tgt.to(device)
                img_in, img_gt = index.tensor2im(image), index.tensor2im(tgt)
                b0, b1, b2 = bin_masks(img_in, img_gt)          # sach / giua / manh
                m_clean = torch.from_numpy(b0.astype(np.float32))[None, None].to(device)
                m_strong = torch.from_numpy(b2.astype(np.float32))[None, None].to(device)
                rs = (image - tgt).clamp(0, 1)
                with torch.no_grad():
                    rh = gr_m(image)
                    arows.append(dict(model=nm, dataset=ds, image=name,
                                      **rhat_stats(rh, rs, m_strong, m_clean)))
                    for mode in modes:
                        Rm = make_R(mode, rh, rs, m_strong, m_clean)
                        out, *_ = gt_m(image, Rm)
                        o = index.tensor2im(out)
                        _, ps, ss = index.quality_assess(o, img_gt)
                        gain, paff = intensity_stats(o, img_gt)
                        rows.append(dict(model=nm, dataset=ds, image=name, mode=mode, psnr=ps, ssim=ss,
                                         gain=gain, psnr_affine=paff,
                                         psnr_none=masked_psnr(o, img_gt, b0), psnr_mid=masked_psnr(o, img_gt, b1),
                                         psnr_strong=masked_psnr(o, img_gt, b2)))
                print(f"  {name}: " + ' | '.join(f"{r['mode'][:9]} {r['psnr']:.2f}" for r in rows[-len(modes):]))
        del gt_m, gr_m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, 'per_image_oracle.csv'), index=False)
    pd.DataFrame(arows).to_csv(os.path.join(args.out_dir, 'rhat_stats.csv'), index=False)
    summarize(rows, arows, modes)


def summarize(rows, arows, modes):
    import pandas as pd
    from scipy.stats import wilcoxon
    df, ad = pd.DataFrame(rows), pd.DataFrame(arows)
    lines = []
    P = lines.append
    sets = [s for s in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard'] if s in set(df.dataset)]

    P('PHAN A. R_hat sai o dau (so voi R* = I - T)')
    P('  s            : he so bien do tot nhat. >1 = R_hat QUA NHO')
    P('  nang_luong   : |R_hat| / |R*|')
    P('  %bo_Rhat     : phan loi mat di neu CHI dat R_hat = 0 (moc tam thuong - phai so voi cot ben canh!)')
    P('  %bien_do_tc  : phan loi sua duoc bang MOT he so toan cuc')
    P('  %bien_do_vung: phan sua them duoc bang he so theo VUNG')
    P('  %cau_truc    : phan CON LAI = sai vi tri / hinh dang (he so nao cung chiu)')
    P('  NCC          : tuong quan khong gian giua R_hat va R*')
    P('  R_sach       : |R_hat| trung binh o vung SACH (bao dong gia; R* o do ~0)')
    P('  R_manh/R*_manh: ti le bat duoc o vung phan xa MANH (<1 = bo sot)')
    for nm in ad.model.unique():
        P(f'\n--- {nm}')
        P(f"{'tap':13s} {'s':>6s} {'nang_luong':>10s} {'%bo_Rhat':>9s} {'%bien_do_tc':>12s} {'%bien_do_vung':>14s} {'%cau_truc':>10s} {'NCC':>6s} {'R_sach':>8s} {'R_manh/R*':>10s}")
        for g in sets + ['TAT CA']:
            d = ad[ad.model == nm] if g == 'TAT CA' else ad[(ad.model == nm) & (ad.dataset == g)]
            if not len(d):
                continue
            P(f"{g:13s} {d.s.mean():6.3f} {d.energy_ratio.mean():10.3f} {d.p_zero.mean()*100:8.1f}% {d.p_amp_global.mean()*100:11.1f}% "
              f"{d.p_amp_local.mean()*100:13.1f}% {d.p_struct.mean()*100:9.1f}% {d.ncc.mean():6.3f} "
              f"{d.rhat_clean.mean():8.4f} {(d.rhat_strong/d.rstar_strong.clip(1e-6)).mean():10.3f}")

    P('')
    P('PHAN B. Thay R_hat dua vao G_T: dPSNR so voi normal (* = Wilcoxon p < 0.05)')
    key = ['dataset', 'image']
    for nm in df.model.unique():
        sub = df[df.model == nm]
        ref = sub[sub['mode'] == 'normal'].set_index(key)
        for g in sets + ['TAT CA']:
            d = sub if g == 'TAT CA' else sub[sub.dataset == g]
            if not len(d):
                continue
            r0 = ref.loc[ref.index.intersection(d.set_index(key).index)]
            P(f'\n--- {nm} / {g}   (PSNR normal = {r0.psnr.mean():.3f})')
            P(f"{'mode':14s} {'PSNR':>7s} {'dPSNR':>8s} {'tot hon':>8s} {'p':>9s} {'dnone':>7s} {'dmid':>7s} {'dstrong':>8s} {'gain':>6s}")
            for m in modes:
                o = d[d['mode'] == m].set_index(key).loc[r0.index]
                dl = o.psnr.values - r0.psnr.values
                pv = wilcoxon(dl).pvalue if (m != 'normal' and not np.allclose(dl, 0) and len(dl) >= 5) else float('nan')
                P(f"{m:14s} {o.psnr.mean():7.3f} {dl.mean():+8.3f} {(dl > 0).mean()*100:7.1f}% {pv:9.3g} "
                  f"{np.nanmean(o.psnr_none - r0.psnr_none):+7.2f} {np.nanmean(o.psnr_mid - r0.psnr_mid):+7.2f} "
                  f"{np.nanmean(o.psnr_strong - r0.psnr_strong):+8.2f} {o.gain.mean():6.3f}" + ('  *' if pv < 0.05 else ''))
    P('')
    P('CACH DOC')
    P('  PHAN A: %bien_do_tc chi co y nghia khi NO LON HON HAN %bo_Rhat. Neu hai cot gan bang nhau thi')
    P('          he so toan cuc khong "sua" gi ca, no chi dang DAP BOT R_hat -> R_hat it gia tri.')
    P('          %cau_truc lon  -> R_hat sai VI TRI/HINH DANG. Chinh bien do vo ich, phai sua G_R.')
    P('          %bien_do_* lon -> R_hat dung cho nhung sai do lon. Mot khoi hieu chinh bien do la du.')
    P('          s > 1 va R_manh/R* < 1 -> R_hat uoc luong THIEU phan xa.')
    P('          R_sach lon     -> R_hat bao dong gia o vung khong co phan xa.')
    P('  PHAN B: so dPSNR cua oracle_amp / oracle_gain / oracle_low / oracle_high voi oracle.')
    P('          Cai nao gan oracle nhat thi do la phan chiem phan lon cua muc tran.')
    P('          oracle_clean lon -> bao dong gia moi la van de; oracle_strong lon -> bo sot moi la van de.')
    P('          zero cho biet G_T phu thuoc R_hat den dau.')
    txt = '\n'.join(lines)
    print('\n' + txt)
    open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8').write(txt)


if __name__ == '__main__':
    main()
