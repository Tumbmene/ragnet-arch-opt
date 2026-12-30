"""Vung sach bi hong KIEU GI? Khong train, khong GPU - doc anh eval da luu.

syncal mat -1.26 dB o vung sach (p=8e-18). Hai kha nang:
  (a) mat KET CAU: mo hinh coi canh/chi tiet sac cua canh la phan xa va tay di  -> loi TAN SO CAO
  (b) VET LOANG: tru mot lop mo/nhat khong co that                              -> loi TAN SO THAP
Script so loi cua T_hat voi T trong vung sach, tach thanh phan thap / cao tan, cho 2 mo hinh.
"""
import argparse, glob, os
import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--img_root', default='', help='thu muc .../eval_xxx/images (trong = tu tim)')
p.add_argument('--a', default='fulln'); p.add_argument('--b', default='syncal')
p.add_argument('--sigma', default=2.0, type=float, help='Gauss tach thap/cao tan')
p.add_argument('--out_dir', default='./out/clean_damage')
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
LOG = []
def P(s=''):
    print(s, flush=True); LOG.append(s)

root = args.img_root
if not root:
    hits = []
    for dp, dirs, files in os.walk('/kaggle'):
        if os.path.basename(dp) == 'images' and any(d in dirs for d in ('sir_solid', 'sir_postcard')):
            probe = os.path.join(dp, 'sir_solid')
            if os.path.isdir(probe) and glob.glob(os.path.join(probe, f'*_{args.b}.png')) \
                    and glob.glob(os.path.join(probe, f'*_{args.a}.png')):
                hits.append(dp)
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer', 'maps')]
    assert hits, f'Khong thay thu muc images co ca *_{args.a}.png va *_{args.b}.png'
    root = hits[0]
P(f'images = {root}')

def rd(path):
    x = cv2.imread(path)
    return None if x is None else x.astype(np.float32).mean(2) / 255.0

def lp(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)

rows = []
for ds in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard', 'nature20']:
    d = os.path.join(root, ds)
    if not os.path.isdir(d):
        continue
    for gtp in sorted(glob.glob(os.path.join(d, '*_gt.png'))):
        nm = os.path.basename(gtp)[:-7]
        I, T = rd(os.path.join(d, nm + '_input.png')), rd(gtp)
        A, B = rd(os.path.join(d, f'{nm}_{args.a}.png')), rd(os.path.join(d, f'{nm}_{args.b}.png'))
        RA, RB = rd(os.path.join(d, f'{nm}_{args.a}_R.png')), rd(os.path.join(d, f'{nm}_{args.b}_R.png'))
        if any(x is None for x in (I, T, A, B)) or not (I.shape == T.shape == A.shape == B.shape):
            continue
        m = lp(np.abs(I - T), 3.0)
        clean, strong = m < 0.01, m > 0.1
        if clean.sum() < 200:
            continue
        hpT = T - lp(T, args.sigma)
        eT = float((hpT[clean] ** 2).mean()) + 1e-12
        r = dict(tap=ds, anh=nm, frac_clean=float(clean.mean()))
        for tag, X, R in ((args.a, A, RA), (args.b, B, RB)):
            E = X - T
            El = lp(E, args.sigma); Eh = E - El
            hpX = X - lp(X, args.sigma)
            r[f'lf_{tag}'] = float((El[clean] ** 2).mean())
            r[f'hf_{tag}'] = float((Eh[clean] ** 2).mean())
            r[f'giu_ket_cau_{tag}'] = float((hpX[clean] ** 2).mean()) / eT      # 1 = giu nguyen ket cau T
            r[f'tuong_quan_kc_{tag}'] = float(np.corrcoef(hpX[clean], hpT[clean])[0, 1])
            if R is not None and R.shape == T.shape:
                hpR = R - lp(R, args.sigma)
                r[f'R_bd_{tag}'] = float(R[clean].mean())
                r[f'R_hf_{tag}'] = float((hpR[clean] ** 2).mean())
                # R_hat o vung sach co giong ket cau canh khong?
                r[f'R_giong_canh_{tag}'] = float(np.corrcoef(hpR[clean], hpT[clean])[0, 1]) if hpR[clean].std() > 1e-6 else 0.0
        rows.append(r)

import pandas as pd
from scipy.stats import wilcoxon
D = pd.DataFrame(rows)
assert len(D), 'Khong doc duoc anh nao'
D.to_csv(os.path.join(args.out_dir, 'per_image.csv'), index=False)
a, b = args.a, args.b

def cmp(g, k, lab, fmt='{:.6f}'):
    x, y = g[f'{k}_{a}'].values, g[f'{k}_{b}'].values
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    if len(x) < 6:
        return
    try:
        pv = wilcoxon(x, y).pvalue
    except Exception:
        pv = float('nan')
    P(f'    {lab:34s} {a} {fmt.format(x.mean())}   {b} {fmt.format(y.mean())}   '
      f'{b}/{a} = {y.mean() / max(abs(x.mean()), 1e-12):6.3f}   p={pv:.1e}')

for ds in ['TAT CA', 'real20', 'sir_wild', 'sir_solid', 'sir_postcard', 'nature20']:
    g = D if ds == 'TAT CA' else D[D.tap == ds]
    if len(g) < 6:
        continue
    P(''); P(f'[{ds}]  n={len(g)}')
    P('  A. Loi cua T_hat trong VUNG SACH, tach thanh phan')
    cmp(g, 'lf', 'thap tan (vet loang, mau, do sang)')
    cmp(g, 'hf', 'cao tan  (ket cau, canh)')
    dl = (g[f'lf_{b}'] - g[f'lf_{a}']).mean(); dh = (g[f'hf_{b}'] - g[f'hf_{a}']).mean()
    tot = dl + dh
    if abs(tot) > 1e-12:
        P(f'    -> loi TANG THEM cua {b}: {100 * dh / tot:5.1f}% o cao tan, {100 * dl / tot:5.1f}% o thap tan')
    P('  B. Ket cau canh trong vung sach con giu duoc bao nhieu')
    cmp(g, 'giu_ket_cau', 'nang luong cao tan T_hat / T', '{:.4f}')
    cmp(g, 'tuong_quan_kc', 'tuong quan ket cau T_hat vs T', '{:.4f}')
    if f'R_hf_{b}' in g:
        P('  C. R_hat trong vung sach (noi KHONG co phan xa)')
        cmp(g, 'R_bd', 'bien do R_hat', '{:.4f}')
        cmp(g, 'R_hf', 'nang luong cao tan R_hat')
        cmp(g, 'R_giong_canh', 'R_hat giong ket cau canh (corr)', '{:.4f}')

P('')
P('CACH DOC')
P('  A: phan lon loi tang them o CAO tan  -> mo hinh tay mat ket cau that cua canh.')
P('     phan lon o THAP tan              -> mo hinh tru ra vet loang/lop mo khong co that.')
P('  B: giu_ket_cau < 1 va giam so voi fulln -> ket cau bi bao mon. corr giam -> chi tiet bi lam sai.')
P('  C: R_giong_canh tang -> G_R dang nhan nham ket cau canh la phan xa.')
P('  Ket hop: A cao tan + B giam + C tang  => LAM SAC phan xa tong hop la thu pham (sac ~ giong ket cau).')
P('           A thap tan, B khong doi      => GIAM CUONG DO la thu pham (mo hinh tru lop nhat lan rong).')
with open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(LOG) + '\n')
