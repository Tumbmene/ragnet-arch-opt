"""Phan xa that co BONG MA (ghosting) khong? Do truoc khi xay mo-dun ghost cue. CPU, khong train.

Bong ma: kinh hai mat -> phan xa R xuat hien 2 lan, lech nhau d pixel:  R = R0 + w*R0(x+d).
  Tu tuong quan cua R co DINH DUONG o +-d.
Lech vi tri giua hai lan chup I, T cung de lai vet trong I - T, nhung no la HIEU:  T(x+d) - T(x)
  -> tu tuong quan co dinh AM o +-d. Nen chi tinh dinh DUONG = bong ma, khong lan voi lech chup.
So voi chinh canh nen T: neu T cung co dinh lap lai (hoa van, chu in) thi do la ket cau, khong phai bong ma.
"""
import argparse, os, glob
import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--real20', default=''); p.add_argument('--wild', default='')
p.add_argument('--solid', default=''); p.add_argument('--postcard', default='')
p.add_argument('--nature20', default='')
p.add_argument('--extra', nargs='*', default=[], help='them tap: ten=duong_dan (vd train_real=/.../real)')
p.add_argument('--only_extra', action='store_true', help='chi do cac tap --extra')
p.add_argument('--rmin', default=3, type=int, help='do lech nho nhat xet (px)')
p.add_argument('--rmax', default=16, type=int, help='do lech lon nhat xet (px)')
p.add_argument('--hp_sigma', default=2.0, type=float, help='bo phan thap tan truoc khi tinh tu tuong quan')
p.add_argument('--max_side', default=512, type=int)
p.add_argument('--thr', default=0.025, type=float, help='nguong do noi bat cua dinh duong de tinh la co bong ma')
p.add_argument('--out_dir', default='./out/ghost')
args = p.parse_args()
os.makedirs(os.path.join(args.out_dir, 'vi_du'), exist_ok=True)
LOG = []
def P(s=''):
    print(s, flush=True); LOG.append(s)

SKIP = {'blended', 'transmission_layer', 'reflection_layer', '__pycache__'}
def find(pred):
    for dp, dirs, _ in os.walk(args.search_root):
        if 'blended' in dirs and 'transmission_layer' in dirs and pred(dp):
            return dp
        dirs[:] = [d for d in dirs if d not in SKIP]
    return ''
bn = lambda q: os.path.basename(q.rstrip('/')).lower()
par = lambda q: os.path.basename(os.path.dirname(q.rstrip('/'))).lower()
SETS = [
    ('real20', args.real20 or find(lambda q: bn(q).startswith('real20'))),
    ('sir_wild', args.wild or find(lambda q: 'wildscene' in q.lower())),
    ('sir_solid', args.solid or find(lambda q: bn(q) == 'solidobjectdataset')),
    ('sir_postcard', args.postcard or find(lambda q: bn(q) == 'postcarddataset')),
    ('nature20', args.nature20 or find(lambda q: bn(q) in ('nature', 'nature20') and par(q) == 'testsets')),
]

if args.only_extra:
    SETS = []
for e in args.extra:
    k, v = e.split('=', 1)
    SETS.append((k, v))

yy, xx = np.mgrid[-args.rmax:args.rmax + 1, -args.rmax:args.rmax + 1]
RR = np.sqrt(xx ** 2 + yy ** 2)
ANN = (RR >= args.rmin) & (RR <= args.rmax)

def autocorr(x):
    """He so tu tuong quan chuan hoa (=1 tai do lech 0), cat cua so +-rmax."""
    x = x - x.mean()
    h, w = x.shape
    F = np.fft.rfft2(x, s=(2 * h, 2 * w))
    ac = np.fft.irfft2(F * np.conj(F), s=(2 * h, 2 * w))
    ac = np.fft.fftshift(ac)
    cy, cx = h, w
    ac = ac / (ac[cy, cx] + 1e-12)
    return ac[cy - args.rmax:cy + args.rmax + 1, cx - args.rmax:cx + args.rmax + 1]

# Vong quanh moi do lech (ban kinh 2-3 px): dinh bong ma la mot CHAM co lap, con duong thang dai trong R
# (khung cua so, mep vung phan xa) tao ra mot DAI dai trong tu tuong quan -> hang xom doc dai cung cao.
_ky, _kx = np.mgrid[-3:4, -3:4]
_kr = np.sqrt(_kx ** 2 + _ky ** 2)
RING = ((_kr >= 2) & (_kr <= 3)).astype(np.uint8)

def ghost_score(x):
    """Do NOI BAT cua dinh duong: ac(d) - GIA TRI LON NHAT tren vong quanh d.
    Cham co lap -> vong thap hon han -> diem duong. Dai thang -> vong co diem cung cao -> diem ~0 hoac am."""
    ac = autocorr(x).astype(np.float32)
    prom = ac - cv2.dilate(ac, RING, borderType=cv2.BORDER_REFLECT)
    i = int(np.argmax(np.where(ANN, prom, -np.inf)))
    py, px = np.unravel_index(i, ac.shape)
    return float(prom[py, px]), int(px - args.rmax), int(py - args.rmax), ac

def prep(img):
    g = img.astype(np.float32).mean(2) / 255.0
    h, w = g.shape
    s = args.max_side / max(h, w)
    if s < 1:
        g = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return g

def hp(x):
    return x - cv2.GaussianBlur(x, (0, 0), args.hp_sigma)

rows = []
for ds, path in SETS:
    if not path:
        P(f'[BO QUA] {ds}'); continue
    bd, td = os.path.join(path, 'blended'), os.path.join(path, 'transmission_layer')
    n0 = len(rows)
    for nm in sorted(os.listdir(bd)):
        I, T = cv2.imread(os.path.join(bd, nm)), cv2.imread(os.path.join(td, nm))
        if I is None or T is None or I.shape != T.shape:
            continue
        gi, gt = prep(I), prep(T)
        R = np.clip(gi - gt, 0, 1)
        if R.mean() < 0.004:          # gan nhu khong co phan xa
            continue
        hR, hT = hp(R), hp(gt)
        # chi tinh tren vung CO phan xa: nhan voi mat na mem de phan xa cuc bo khong bi pha loang
        m = cv2.GaussianBlur((cv2.GaussianBlur(R, (0, 0), 3) > 0.02).astype(np.float32), (0, 0), 5)
        if m.mean() < 0.02:
            continue
        sR, dxR, dyR, acR = ghost_score(hR * m)
        sT, dxT, dyT, _ = ghost_score(hT * m)
        rows.append(dict(tap=ds, anh=nm, diem_R=sR, diem_T=sT, dx=dxR, dy=dyR,
                         lech=float(np.hypot(dxR, dyR)), phu=float(m.mean())))
        if sR > args.thr and sR > sT + 0.01:
            r = rows[-1]; r['_acR'] = acR; r['_R'] = R
    P(f'{ds:13s} {len(rows) - n0:4d} anh   {path}')

import pandas as pd
D = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith('_')} for r in rows])
assert len(D), 'Khong do duoc anh nao'
D.to_csv(os.path.join(args.out_dir, 'per_image.csv'), index=False)
D['co_bong_ma'] = (D.diem_R > args.thr) & (D.diem_R > D.diem_T + 0.01)

P('')
P('=' * 92)
P(f'BONG MA TRONG PHAN XA THAT   (dinh tu tuong quan DUONG o do lech {args.rmin}-{args.rmax} px)')
P(f'  diem = do noi bat cua dinh: cao hon vong quanh no bao nhieu (cham co lap, khong phai dai thang)')
P(f'  co_bong_ma = diem_R > {args.thr} VA diem_R > diem_T + 0.01  (noi bat hon canh nen o cung vung)')
P('=' * 92)
P(f"{'tap':14s} {'n':>4s} {'co_bong_ma':>11s} {'diem_R tv':>10s} {'diem_T tv':>10s} {'R>T':>6s} {'lech tv (px)':>13s}")
for ds in ['TAT CA'] + [k for k, _ in SETS]:
    g = D if ds == 'TAT CA' else D[D.tap == ds]
    if not len(g):
        continue
    gg = g[g.co_bong_ma]
    P(f"{ds:14s} {len(g):4d} {g.co_bong_ma.mean():10.0%} {g.diem_R.median():10.3f} {g.diem_T.median():10.3f} "
      f"{(g.diem_R > g.diem_T).mean():6.0%} {(gg.lech.median() if len(gg) else float('nan')):13.1f}")

P('')
P('Do nhay theo nguong (ti le anh co bong ma, dieu kien them diem_R > diem_T + 0.01):')
P(f"{'tap':14s} " + ' '.join(f'thr={t:<5}' for t in (0.015, 0.02, 0.025, 0.035, 0.05)))
for ds in ['TAT CA'] + [k for k, _ in SETS]:
    g = D if ds == 'TAT CA' else D[D.tap == ds]
    if len(g):
        P(f"{ds:14s} " + ' '.join(f'{((g.diem_R > t) & (g.diem_R > g.diem_T + 0.01)).mean():9.0%}' for t in (0.015, 0.02, 0.025, 0.035, 0.05)))
P('  (tren du lieu gia: bong ma rat ro cho diem 0.03-0.09, khong bong ma <= 0.021)')
P('')
P('Phan bo diem_R (tat ca):  ' + '  '.join(f'p{q}={D.diem_R.quantile(q / 100):.3f}' for q in (10, 25, 50, 75, 90)))
P('Phan bo diem_T (tat ca):  ' + '  '.join(f'p{q}={D.diem_T.quantile(q / 100):.3f}' for q in (10, 25, 50, 75, 90)))

# luu vi du de xem bang mat
ex = sorted([r for r in rows if '_acR' in r], key=lambda r: -r['diem_R'])[:8]
for k, r in enumerate(ex):
    R = r['_R']; R = (R / max(R.max(), 1e-6) * 255).astype(np.uint8)
    ac = r['_acR']; ac = ((ac - ac.min()) / (ac.max() - ac.min() + 1e-9) * 255).astype(np.uint8)
    ac = cv2.resize(ac, (R.shape[0], R.shape[0]), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(args.out_dir, 'vi_du', f"{k}_{r['tap']}_{os.path.splitext(r['anh'])[0]}.png"),
                np.concatenate([R, ac], 1))
P(f'\nDa luu {len(ex)} vi du (trai: phan xa I-T, phai: tu tuong quan) vao {args.out_dir}/vi_du')

P('')
P('CACH DOC')
P('  co_bong_ma >= ~30% tren postcard/solid  -> dau hieu co that va pho bien -> dang xay mo-dun ghost cue.')
P('  co_bong_ma < ~10%                        -> hiem, mo-dun khong co gi de bam -> bo huong nay.')
P('  R>T = ti le anh ma phan xa lap lai manh hon canh nen o cung vung. ~50% nghia la khong phan biet duoc.')
P('  Mo vai anh trong vi_du: tu tuong quan co 2 cham sang doi xung quanh tam = bong ma that.')
with open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(LOG) + '\n')
