"""Cai gi giai thich gain? Ghep theo (tap, anh) - KHONG chi theo ten anh, vi cac tap trung ten.

Khong can GPU. Xep hang moi bien do duoc theo muc giai thich 1 - gain.
"""
import argparse, glob, os, re
from math import erf, sqrt
import numpy as np
import pandas as pd

AP = argparse.ArgumentParser()
AP.add_argument('--per_image', required=True, nargs='+', help='CSV co cot gain')
AP.add_argument('--extra', nargs='*', default=[], help='CSV bien giai thich (atten.csv, rhat_stats.csv...)')
AP.add_argument('--out_dir', default='./out/gain_explain')
AP.add_argument('--top', type=int, default=12)
args = AP.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

LOG = []
def P(s=''):
    print(s); LOG.append(s)

SETS = ['real20', 'sir_wild', 'sir_solid', 'sir_postcard']
def norm_set(s):
    s = str(s).lower()
    for k, v in (('real', 'real20'), ('wild', 'sir_wild'), ('solid', 'sir_solid'),
                 ('postcard', 'sir_postcard'), ('nature', 'nature20')):
        if k in s:
            return v
    return s

def norm_img(s):
    s = os.path.basename(str(s)).strip()
    s = re.sub(r'\.(png|jpg|jpeg|bmp|tif|tiff)$', '', s, flags=re.I).lower()
    s = re.sub(r'[^0-9a-z]+', '_', s).strip('_')
    return re.sub(r'(?<![0-9])0+(?=[0-9])', '', s)      # 007 -> 7

def col(df, names, contains=None):
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    if contains:
        for lc, c in low.items():
            if contains in lc:
                return c
    return None

def expand(pats):
    out = []
    for p in pats:
        g = sorted(glob.glob(p))
        out += g if g else ([p] if os.path.exists(p) else [])
    seen, uniq = set(), []
    for p in out:
        rp = os.path.realpath(p)
        if rp not in seen:
            seen.add(rp); uniq.append(p)
    return uniq

def spear(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 8 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float('nan'), float('nan'), n
    r = float(np.corrcoef(pd.Series(x).rank().values, pd.Series(y).rank().values)[0, 1])
    t = r * np.sqrt(max(n - 2, 1) / max(1 - r * r, 1e-12))
    return r, 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2)))), n

def base_keys(df, src):
    cs = col(df, ['dataset', 'tap', 'set'])
    ci = col(df, ['image', 'anh', 'name', 'img', 'file', 'fname', 'filename', 'path'], 'name')
    if not (cs and ci):
        P(f'  BO QUA {src}: thieu cot tap/anh. Co: {list(df.columns)}')
        return None
    out = pd.DataFrame({'tap': df[cs].map(norm_set), 'img': df[ci].map(norm_img)})
    return out

# ---------------------------------------------------------------- gain (dang dai)
GR = []
for p in expand(args.per_image):
    try:
        df = pd.read_csv(p)
    except Exception as e:
        P(f'  BO QUA {p}: {e}'); continue
    kb = base_keys(df, os.path.basename(p))
    if kb is None:
        continue
    cm = col(df, ['model', 'bien_the', 'variant'])
    cmode = col(df, ['mode'])
    gcols = [c for c in df.columns if c.lower() == 'gain' or c.lower().startswith('gain_')]
    if not gcols:
        continue
    n0 = 0
    for gc in gcols:
        d = kb.copy()
        d['gain'] = pd.to_numeric(df[gc], errors='coerce')
        if gc.lower() == 'gain':
            v = df[cm].astype(str) if cm else pd.Series(os.path.splitext(os.path.basename(p))[0], index=df.index)
        else:
            v = pd.Series(gc[5:], index=df.index)
        if cmode is not None:
            md = df[cmode].astype(str)
            v = np.where(md.isin(['normal', 'nan', '', 'none', 'base']), v, v + '/' + md)
        d['bien_the'] = v
        GR.append(d); n0 += len(d)
    P(f'  gain <- {os.path.basename(p):44s} {n0:6d} dong  cot={gcols}')
assert GR, 'Khong co file gain nao'
G = pd.concat(GR, ignore_index=True).dropna(subset=['gain'])
nb = len(G)
G = G.drop_duplicates(subset=['bien_the', 'tap', 'img'], keep='first')
P(f'  -> {len(G)} dong sau khi bo trung lap ({nb - len(G)} dong trung giua cac file)')

# ---------------------------------------------------------------- bien giai thich
SKIP = ('psnr', 'ssim', 'gain', 'lpips')
SH, MS = None, []          # SH: chung moi bien the; MS: rieng theo model
import hashlib
_seen_hash = set()
for p in expand(args.extra):
    try:
        h = hashlib.md5(open(p, 'rb').read()).hexdigest()
    except Exception:
        h = p
    if h in _seen_hash:
        P(f'  bo qua {p} (trung noi dung voi file da doc)'); continue
    _seen_hash.add(h)
    try:
        df = pd.read_csv(p)
    except Exception as e:
        P(f'  BO QUA {p}: {e}'); continue
    kb = base_keys(df, os.path.basename(p))
    if kb is None:
        continue
    tag = os.path.splitext(os.path.basename(p))[0].replace('rhat_stats', 'rhat')[:8]
    cm = col(df, ['model', 'bien_the', 'variant'])
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
           and not any(s in c.lower() for s in SKIP)]
    if not num:
        continue
    d = pd.concat([kb, df[num].rename(columns={c: f'{tag}.{c}' for c in num})], axis=1)
    if cm:
        d['bien_the'] = df[cm].astype(str)
        d = d.groupby(['bien_the', 'tap', 'img'], as_index=False).mean(numeric_only=True)
        MS.append(d)
        P(f'  bien <- {os.path.basename(p):44s} {len(d):6d} dong, {len(num)} cot, RIENG theo model {sorted(d.bien_the.unique())}')
    else:
        d = d.groupby(['tap', 'img'], as_index=False).mean(numeric_only=True)
        if SH is not None:
            d = d[['tap', 'img'] + [c for c in d.columns if c not in SH.columns]]
            if d.shape[1] == 2:
                continue
        SH = d if SH is None else SH.merge(d, on=['tap', 'img'], how='outer')
        P(f'  bien <- {os.path.basename(p):44s} {len(d):6d} anh, {len(num)} cot, CHUNG')
        for s in SETS:
            P(f'           {s:14s} {int((d.tap == s).sum()):4d} anh')

M = G
if SH is not None:
    M = M.merge(SH, on=['tap', 'img'], how='left')
for d in MS:
    M = M.merge(d, on=['bien_the', 'tap', 'img'], how='left')
M['thieu_sang'] = 1.0 - M.gain

P('')
P('KIEM TRA GHEP (theo tap): so anh co gain / so anh co bien / so anh ghep duoc')
gk = G[['tap', 'img']].drop_duplicates()
fk = [SH[['tap', 'img']]] if SH is not None else []
fk += [d[['tap', 'img']] for d in MS]
fk = pd.concat(fk).drop_duplicates() if fk else gk.iloc[:0]
for s_ in SETS:
    a_ = set(gk[gk.tap == s_].img); b_ = set(fk[fk.tap == s_].img)
    P(f'  {s_:14s} gain {len(a_):4d} | bien {len(b_):4d} | khop {len(a_ & b_):4d}')
    if a_ and b_ and len(a_ & b_) < 0.9 * min(len(a_), len(b_)):
        P(f'     !! hut. vi du chi co ben gain: {sorted(a_ - b_)[:5]}')
        P(f'                 chi co ben bien: {sorted(b_ - a_)[:5]}')
extra_sets = sorted(set(gk.tap) - set(SETS))
if extra_sets:
    P(f'  nhan tap khac trong file gain: {extra_sets}')
PRED = [c for c in M.columns if c not in ('tap', 'img', 'gain', 'bien_the', 'thieu_sang')
        and pd.api.types.is_numeric_dtype(M[c])]
M.to_csv(os.path.join(args.out_dir, 'merged.csv'), index=False)

P('')
P(f"Ghep: {len(M)} dong / {M[['tap','img']].drop_duplicates().shape[0]} anh / {M.bien_the.nunique()} bien the")
for c in PRED:
    P(f'  {c:36s} co gia tri o {int(M[c].notna().sum()):5d} dong')

# ---------------------------------------------------------------- A
P('')
P('=' * 90)
P('A. XEP HANG BIEN GIAI THICH   (muc tieu: thieu_sang = 1 - gain, tung anh)')
P('=' * 90)
rows = []
for bt, g in M.groupby('bien_the'):
    out = []
    for c in PRED:
        r, p, n = spear(g[c].values.astype(float), g.thieu_sang.values.astype(float))
        if np.isfinite(r):
            out.append((abs(r), r, p, n, c))
    if not out:
        continue
    out.sort(reverse=True)
    P('')
    P(f'  [{bt}]  n={len(g)}  gain tb={g.gain.mean():.4f}  do_lech={g.gain.std():.4f}')
    P(f"  {'bien':36s} {'n':>5s} {'rho':>7s} {'p':>10s} {'R2':>7s}")
    for _, r, p, n, c in out[:args.top]:
        P(f'  {c[:36]:36s} {n:5d} {r:7.3f} {p:10.2e} {r*r:7.3f}')
        rows.append(dict(bien_the=bt, bien=c, n=n, rho=r, p=p))
pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, 'ranking.csv'), index=False)

# ---------------------------------------------------------------- A2: theo tap (tranh nham voi khac biet giua cac tap)
P('')
P('=' * 90)
P('A2. CUNG PHEP DO, TACH THEO TAP  (tuong quan TRONG mot tap moi la tuong quan that,')
P('    tuong quan gop ca 4 tap co the chi la vi cac tap khac nhau ca a lan gain)')
P('=' * 90)
for bt, g1 in M.groupby('bien_the'):
    for c in PRED:
        line = []
        for s in SETS:
            g = g1[g1.tap == s]
            r, p, n = spear(g[c].values.astype(float), g.thieu_sang.values.astype(float))
            line.append(f'{s[:8]} {r:6.3f}{"*" if np.isfinite(p) and p < 0.01 else " "}(n={n:3d})'
                        if np.isfinite(r) else f'{s[:8]}    -          ')
        P(f'  {bt[:16]:16s} {c[:22]:22s} ' + '  '.join(line))
P('  (* = p < 0.01)')

# ---------------------------------------------------------------- B
def r2_multi(g, cols):
    ok = np.isfinite(g.thieu_sang.values)
    X = []
    for c in cols:
        v = g[c].values.astype(float); ok &= np.isfinite(v); X.append(v)
    if ok.sum() < 10 + len(cols):
        return float('nan'), int(ok.sum())
    A = np.column_stack([np.ones(ok.sum())] + [v[ok] for v in X])
    y = g.thieu_sang.values[ok]
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    return 1 - float(((y - A @ b) ** 2).sum()) / max(float(((y - y.mean()) ** 2).sum()), 1e-12), int(ok.sum())

P('')
P('=' * 90)
P('B. HOI QUY NHIEU BIEN  (R2 cong don)')
P('=' * 90)
for bt, g in M.groupby('bien_the'):
    out = []
    for c in PRED:
        r = spear(g[c].values.astype(float), g.thieu_sang.values.astype(float))[0]
        if np.isfinite(r):
            out.append((abs(r), c))
    out = sorted(out, reverse=True)[:4]
    if len(out) < 2:
        continue
    P(f'  [{bt}]')
    for i in range(1, len(out) + 1):
        cols = [c for _, c in out[:i]]
        r2, n = r2_multi(g, cols)
        P(f'    R2 = {r2:6.3f} (n={n:4d})  ' + ', '.join(c[:26] for c in cols))

# ---------------------------------------------------------------- C
acol = next((c for c in PRED if re.sub(r'_[xy]$', '', c.split('.')[-1]) in ('a', 'a_mu')), None)
if acol:
    P('')
    P('=' * 90)
    P(f'C. gain = a hay gain = 1?   (bien a = {acol})')
    P('=' * 90)
    P(f"  {'bien_the':18s} {'tap':14s} {'n':>5s} {'gain tb':>8s} {'a tb':>7s} {'|gain-a|':>9s} {'|gain-1|':>9s} {'tot_hon':>8s}")
    for bt, g1 in M.groupby('bien_the'):
        for s in ['TAT CA'] + SETS:
            g = (g1 if s == 'TAT CA' else g1[g1.tap == s]).dropna(subset=[acol])
            if len(g) < 5:
                continue
            ea = float((g.gain - g[acol]).abs().mean()); e1 = float((g.gain - 1).abs().mean())
            P(f'  {bt[:18]:18s} {s:14s} {len(g):5d} {g.gain.mean():8.4f} {g[acol].mean():7.4f} '
              f'{ea:9.4f} {e1:9.4f} {("a" if ea < e1 else "1"):>8s}')

if acol:
    P('')
    P('=' * 90)
    P('D. TRONG TUNG TAP: gain thay doi bao nhieu khi a thay doi?  (hoi quy gain ~ a)')
    P('   he_so_goc = 1 -> mo hinh giu nguyen do sang cua I, khong bu theo tung anh.')
    P('   he_so_goc = 0 -> mo hinh bu hoan toan, gain khong phu thuoc a.')
    P('=' * 90)
    P(f"  {'bien_the':18s} {'tap':14s} {'n':>5s} {'he_so_goc':>10s} {'R2':>6s} {'std(a)':>7s} {'std(gain)':>9s} {'std con lai':>11s}")
    for bt, g1 in M.groupby('bien_the'):
        for s_ in SETS:
            g = g1[g1.tap == s_].dropna(subset=[acol])
            if len(g) < 10 or g[acol].std() < 1e-6:
                continue
            x, y = g[acol].values, g.gain.values
            b1, b0 = np.polyfit(x, y, 1)
            res_ = y - (b0 + b1 * x)
            r2 = 1 - res_.var() / max(y.var(), 1e-12)
            P(f'  {bt[:18]:18s} {s_:14s} {len(g):5d} {b1:10.3f} {r2:6.3f} {x.std():7.4f} {y.std():9.4f} {res_.std():11.4f}')

P('')
P('CACH DOC')
P('  A  : bien nao len dau. rho ~ 0 -> loai chac chan.')
P('  A2 : quan trong nhat. Neu rho chi lon khi gop 4 tap ma ve ~0 trong tung tap')
P('       -> tuong quan la do khac biet GIUA cac tap, khong phai co che trong tung anh.')
P('  B  : R2 tong < 0.3 -> phan lon thieu sang chua duoc giai thich.')
P('  C  : "1" -> mo hinh da bu suy giam kinh trung binh; "a" -> mo hinh xuat ra a*T.')

with open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(LOG) + '\n')
print(f'\n-> {args.out_dir}/summary.txt')
