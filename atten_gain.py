"""Ghep a_mu (atten.csv) voi gain tung anh (per_image CSV) va do tuong quan.

Khong can GPU. Tu do ten cot.
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd

AP = argparse.ArgumentParser()
AP.add_argument('--atten', required=True, help='atten.csv tu syn_spectrum')
AP.add_argument('--per_image', required=True, nargs='+',
                help='mot hay nhieu file per_image CSV (co cot gain)')
AP.add_argument('--out_dir', default='./out/atten_gain')
args = AP.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

LOG = []
def P(s=''):
    print(s); LOG.append(s)

def key(s):
    """Chuan hoa ten anh de ghep: bo duong dan, bo duoi, ha chu."""
    s = os.path.basename(str(s)).strip()
    return re.sub(r'\.(png|jpg|jpeg|bmp|tif|tiff)$', '', s, flags=re.I).lower()

def find_col(df, cands, contains=None):
    low = {c.lower(): c for c in df.columns}
    for c in cands:
        if c in low:
            return low[c]
    if contains:
        for lc, c in low.items():
            if contains in lc:
                return c
    return None

at = pd.read_csv(args.atten)
cn_a = find_col(at, ['anh', 'name', 'image', 'img', 'file', 'fname'], 'anh')
cv_a = find_col(at, ['a', 'a_mu', 'atten'], 'atten')
cs_a = find_col(at, ['tap', 'set', 'dataset'], 'tap')
assert cn_a and cv_a, f'atten.csv thieu cot ten/gia tri. Co: {list(at.columns)}'
at = at[[c for c in [cn_a, cv_a, cs_a] if c]].copy()
at.columns = ['anh', 'a'] + (['tap'] if cs_a else [])
at['k'] = at.anh.map(key)
at = at.groupby('k', as_index=False).agg(
    {**{'a': 'mean'}, **({'tap': 'first'} if cs_a else {})})
P(f'atten.csv : {len(at)} anh, cot ten={cn_a} gia tri={cv_a}')

res = []
for path in args.per_image:
    for p in sorted(glob.glob(path)):
        df = pd.read_csv(p)
        cn = find_col(df, ['anh', 'name', 'image', 'img', 'file', 'fname'], 'name')
        cg = find_col(df, ['gain', 'g', 'ratio'], 'gain')
        if not (cn and cg):
            P(f'  BO QUA {os.path.basename(p)} (khong thay cot ten/gain). Co: {list(df.columns)}')
            continue
        cm = find_col(df, ['bien_the', 'variant', 'model', 'ckpt', 'ten'], 'variant')
        sub = df[[cn, cg] + ([cm] if cm else [])].copy()
        sub.columns = ['anh', 'gain'] + (['bien_the'] if cm else [])
        if not cm:
            sub['bien_the'] = os.path.splitext(os.path.basename(p))[0]
        sub['k'] = sub.anh.map(key)
        res.append(sub)
        P(f'  {os.path.basename(p):40s} {len(sub):5d} dong, cot ten={cn} gain={cg}'
          + (f' bien_the={cm}' if cm else ''))
assert res, 'Khong doc duoc file per_image nao co cot gain'
pi = pd.concat(res, ignore_index=True)

m = pi.merge(at, on='k', how='inner', suffixes=('', '_at'))
P('')
P(f'Ghep duoc {len(m)} dong / {m.k.nunique()} anh / {m.bien_the.nunique()} bien the')
if m.k.nunique() < 0.5 * min(at.k.nunique(), pi.k.nunique()):
    P('CANH BAO: ghep duoc it hon mot nua. Kiem tra lai cach dat ten anh giua hai file.')
    P(f'  vi du khoa trong atten    : {sorted(at.k)[:4]}')
    P(f'  vi du khoa trong per_image: {sorted(pi.k.unique())[:4]}')
if not len(m):
    raise SystemExit(1)
m.to_csv(os.path.join(args.out_dir, 'merged.csv'), index=False)

def spear(x, y):
    if len(x) < 5:
        return float('nan'), float('nan')
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    r = float(np.corrcoef(rx, ry)[0, 1])
    n = len(x)
    t = r * np.sqrt(max(n - 2, 1) / max(1 - r * r, 1e-12))
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))
    return r, p

P('')
P('=' * 78)
P('A. TUONG QUAN a_mu  vs  gain   (gia thuyet: gain ~ a, nen tuong quan DUONG manh)')
P('=' * 78)
P(f"{'bien_the':22s} {'tap':14s} {'n':>5s} {'rho':>7s} {'p':>10s} {'he_so_goc':>10s} {'a':>7s} {'gain':>7s}")
rows = []
for bt, g1 in m.groupby('bien_the'):
    for tap in ['TAT CA'] + (sorted(g1.tap.dropna().unique().tolist()) if 'tap' in g1 else []):
        g = g1 if tap == 'TAT CA' else g1[g1.tap == tap]
        if len(g) < 5:
            continue
        r, p = spear(g.a.values, g.gain.values)
        sl = np.polyfit(g.a.values, g.gain.values, 1)[0] if g.a.std() > 1e-9 else float('nan')
        P(f'{bt[:22]:22s} {tap:14s} {len(g):5d} {r:7.3f} {p:10.2e} {sl:10.3f} '
          f'{g.a.mean():7.4f} {g.gain.mean():7.4f}')
        rows.append(dict(bien_the=bt, tap=tap, n=len(g), rho=r, p=p, he_so_goc=sl,
                         a=g.a.mean(), gain=g.gain.mean()))
pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, 'correlation.csv'), index=False)

P('')
P('=' * 78)
P('B. a_mu GIAI THICH BAO NHIEU PHAN PHUONG SAI CUA gain?')
P('=' * 78)
P(f"{'bien_the':22s} {'n':>5s} {'do_lech_gain':>13s} {'con_lai':>9s} {'giai_thich':>11s} {'lech_he_thong':>14s}")
for bt, g in m.groupby('bien_the'):
    if len(g) < 10:
        continue
    y, x = g.gain.values, g.a.values
    s0 = float(y.std())
    if x.std() > 1e-9:
        c = np.polyfit(x, y, 1)
        s1 = float((y - np.polyval(c, x)).std())
    else:
        s1 = s0
    P(f'{bt[:22]:22s} {len(g):5d} {s0:13.4f} {s1:9.4f} {1 - (s1 / max(s0, 1e-9)) ** 2:11.1%} '
      f'{abs(float(y.mean()) - 1):14.4f}')

P('')
P('=' * 78)
P('C. KIEM TRA TRUC TIEP: gain co bang a khong?')
P('=' * 78)
P('  Neu bo tong hop dat a=1 khi train, mo hinh hoc T_hat = I - R_hat,')
P('  tren anh that I - R = a*T nen gain phai ~ a. Sai lech du bao:')
P(f"{'bien_the':22s} {'tap':14s} {'n':>5s} {'gain-a':>9s} {'|gain-a|':>9s} {'|gain-1|':>9s} {'tot_hon':>8s}")
for bt, g1 in m.groupby('bien_the'):
    for tap in ['TAT CA'] + (sorted(g1.tap.dropna().unique().tolist()) if 'tap' in g1 else []):
        g = g1 if tap == 'TAT CA' else g1[g1.tap == tap]
        if len(g) < 5:
            continue
        d = g.gain.values - g.a.values
        e_a = float(np.abs(d).mean())
        e_1 = float(np.abs(g.gain.values - 1).mean())
        P(f'{bt[:22]:22s} {tap:14s} {len(g):5d} {float(d.mean()):9.4f} {e_a:9.4f} '
          f'{e_1:9.4f} {("a" if e_a < e_1 else "1"):>8s}')

P('')
P('CACH DOC')
P('  A. rho > 0.5 va p nho  -> a_mu giai thich gain. Nguyen nhan cua "sai cuong do" la')
P('                            glass_atten=0 trong bo tong hop. Sua o do, khong o kien truc.')
P('     rho < 0.2            -> hai diem khop truoc day la trung hop. Bo huong nay.')
P('     he_so_goc ~ 1        -> dung quan he gain = a. Nho hon nhieu -> con nguyen nhan khac.')
P('  B. giai_thich = phan phuong sai cua gain ma a_mu giai thich duoc.')
P('     Cao  -> sua bo tong hop vot duoc ca phan phuong sai, khong chi lech he thong.')
P('     Thap nhung rho cao -> chi vot duoc lech he thong (~1/3 nhu da uoc).')
P('  C. cot tot_hon = "a" nghia la du doan gain=a chinh xac hon du doan gain=1,')
P('     tuc la mo hinh that su dang xuat ra a*T chu khong phai T.')

with open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(LOG) + '\n')
print(f'\n-> {args.out_dir}/summary.txt | merged.csv | correlation.csv')
