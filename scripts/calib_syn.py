"""Hieu chinh bo tong hop phan xa cho khop thong ke phan xa THAT do duoc. CPU, khong train.

1. Do phan xa that R* = clamp(I - T) tren 4 tap test (cung cach syn_spectrum).
2. Nap san mot kho cap T/R syn (giong MyDataset), roi voi moi cau hinh trong luoi:
   tong hop -> do pho -> so voi that.
3. Xep hang cau hinh theo do lech, in ra chuoi --syn_cfg cho cau hinh tot nhat.

Khop: E_tot (nang luong), H3, H2 (dai giua), phu (do phu), p90 bien_do (duoi manh).
KHONG khop H1 (dai min nhat): tren anh that, H1 cua I - T bi nhiem nhieu cam bien va
lech vi tri giua hai lan chup I, T, nen khong phai dich dang tin.
"""
import argparse, itertools, os, random, time
import cv2
import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--syn_dir', default='')
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--real20', default=''); p.add_argument('--wild', default='')
p.add_argument('--solid', default=''); p.add_argument('--postcard', default='')
p.add_argument('--n_pairs', default=200, type=int, help='so cap T/R syn dung cho moi cau hinh')
p.add_argument('--crops_per_test', default=3, type=int)
p.add_argument('--quick', action='store_true', help='luoi nho de thu')
p.add_argument('--local_bg', default=0.0, type=float, help='PHAI bang --local_bg luc train (fulln dung 1.0)')
p.add_argument('--only_cfg', default=None, help='chi do mot cau hinh (vd chuoi --syn_cfg luc train), so voi ban goc')
p.add_argument('--only_lp', default=0.5, type=float, help='local_prob cho --only_cfg')
p.add_argument('--out_dir', default='./out/calib')
p.add_argument('--seed', default=0, type=int)
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
torch.set_num_threads(max(1, os.cpu_count() or 1))

from utils.utils import syn, is_image_file
from models.band_sacm import haar_dwt

S = 224
LOG = []
def P(s=''):
    print(s, flush=True); LOG.append(s)


def gauss(x, sigma):
    k = int(2 * round(3 * sigma) + 1)
    t = torch.arange(k, dtype=x.dtype) - k // 2
    w = torch.exp(-t ** 2 / (2 * sigma ** 2)); w = w / w.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode='reflect'), w.view(1, 1, 1, k))
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode='reflect'), w.view(1, 1, k, 1))


def spectrum(R):
    g = torch.from_numpy(R.mean(2).astype(np.float32))[None, None]
    mag = float(g.abs().mean())
    if mag < 0.004:
        return None
    l1 = haar_dwt(g); l2 = haar_dwt(l1[0]); l3 = haar_dwt(l2[0])
    e = lambda *t: float(sum((x ** 2).sum() for x in t))
    E = dict(LL3=e(l3[0]), H3=e(*l3[1:]), H2=e(*l2[1:]), H1=e(*l1[1:]))
    tot = sum(E.values()) + 1e-12
    out = {k: v / tot for k, v in E.items()}
    out.update(hf=float(((g - gauss(g, 4.0)) ** 2).sum() / ((g ** 2).sum() + 1e-12)),
               bien_do=mag, phu=float((g > 0.05).float().mean()), E_tot=float((g ** 2).mean()))
    return out


def crop224(img):
    h, w = img.shape[:2]
    if h < S or w < S:
        img = cv2.resize(img, (max(S, w), max(S, h)), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
    y, x = random.randint(0, h - S), random.randint(0, w - S)
    return img[y:y + S, x:x + S]


def walk_find(pred):
    for root, dirs, _ in os.walk(args.search_root):
        if pred(root, dirs):
            return root
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


def find_dir(name, hint=None):
    return walk_find(lambda r, d: os.path.basename(r.rstrip('/')) == name and (hint is None or hint in r)
                     and 'blended' in d and 'transmission_layer' in d)


def find_syn():
    return (args.syn_dir or
            walk_find(lambda r, d: 'transmission_layer' in d and 'reflection_layer' in d and 'synthetic' in r.lower()) or
            walk_find(lambda r, d: 'transmission_layer' in d and 'reflection_layer' in d))


def agg(rows):
    if not rows:
        return None
    k = rows[0].keys()
    m = {c: float(np.mean([r[c] for r in rows])) for c in k}
    bd = np.array([r['bien_do'] for r in rows]); et = np.array([r['E_tot'] for r in rows])
    m.update(p90_bd=float(np.percentile(bd, 90)), p50_E=float(np.median(et)), p90_E=float(np.percentile(et, 90)))
    return m


# ------------------------------------------------------------------ 1. dich that
t0 = time.time()
TESTSETS = [
    ('real20', args.real20 or find_dir('real20'), True),
    ('sir_wild', args.wild or find_dir('withgt', 'WildSceneDataset') or find_dir('WildSceneDataset'), False),
    ('sir_solid', args.solid or find_dir('SolidObjectDataset'), False),
    ('sir_postcard', args.postcard or find_dir('PostcardDataset'), False),
]
real = []
for ds, path, resize in TESTSETS:
    if not path or not os.path.isdir(path):
        P(f'[BO QUA] {ds}'); continue
    bd, td = os.path.join(path, 'blended'), os.path.join(path, 'transmission_layer')
    n0 = len(real)
    for nm in sorted(os.listdir(bd)):
        b, t = cv2.imread(os.path.join(bd, nm)), cv2.imread(os.path.join(td, nm))
        if b is None or t is None:
            continue
        if resize:
            h, w = t.shape[:2]
            sz = (300, round(300 / w * h)) if h >= w else (round(300 / h * w), 300)
            b = cv2.resize(np.float32(b), sz, interpolation=cv2.INTER_CUBIC)
            t = cv2.resize(np.float32(t), sz, interpolation=cv2.INTER_CUBIC)
        b, t = np.float32(b) / 255.0, np.float32(t) / 255.0
        for _ in range(args.crops_per_test):
            h, w = t.shape[:2]
            if h < S or w < S:
                continue
            y, x = random.randint(0, h - S), random.randint(0, w - S)
            s = spectrum(np.clip(b[y:y + S, x:x + S] - t[y:y + S, x:x + S], 0, 1))
            if s:
                real.append(s)
    P(f'THAT {ds:13s} {len(real) - n0:5d} mieng   {path}')
assert real, 'Khong do duoc phan xa that nao (kiem tra --search_root)'
TGT = agg(real)

# ------------------------------------------------------------------ 2. kho cap syn
d = find_syn()
assert d and os.path.isdir(d), 'Khong thay thu muc synthetic (dung --syn_dir)'
td, rd = os.path.join(d, 'transmission_layer'), os.path.join(d, 'reflection_layer')
names = sorted([f for f in os.listdir(td) if is_image_file(f) and os.path.isfile(os.path.join(rd, f))])
random.shuffle(names)
POOL = []
for nm in names:
    if len(POOL) >= args.n_pairs:
        break
    t = cv2.imread(os.path.join(td, nm)); r = cv2.imread(os.path.join(rd, nm))
    if t is None or r is None:
        continue
    new = int(np.random.randint(224, 448) / 2) * 2               # giong MyDataset
    oh, ow = t.shape[:2]
    size = (round(new / oh * ow), new) if ow >= oh else (new, round(new / ow * oh))
    t = cv2.resize(np.float32(t), size, interpolation=cv2.INTER_CUBIC)
    r = cv2.resize(np.float32(r), size, interpolation=cv2.INTER_CUBIC)
    POOL.append((crop224(t).copy(), crop224(r).copy()))
P(f'SYN  {d}: nap {len(POOL)} cap T/R ({time.time() - t0:.0f}s)')


def run_cfg(cfg, local_prob):
    rows, drop = [], 0
    kw = dict(local_prob=local_prob, glass_atten=False, local_bg=args.local_bg, **cfg)
    for i, (t, r) in enumerate(POOL):
        random.seed(1000 + i); np.random.seed(1000 + i)          # cung so ngau nhien cho moi cau hinh
        _, R, _ = syn(t.copy(), r.copy(), mode='mix_local', **kw)
        s = spectrum(np.asarray(R))
        if s:
            rows.append(s)
        else:
            drop += 1
    m = agg(rows)
    if m:
        m['bo'] = drop / max(len(POOL), 1)
    return m


def score(m):
    """Do lech log co trong so. 0 = khop hoan toan."""
    L = lambda k, w=1.0: w * abs(np.log(max(m[k], 1e-9) / max(TGT[k], 1e-9)))
    return L('E_tot') + L('H3') + L('H2') + L('phu', 0.5) + L('p90_bd', 0.5)


def cfg_str(cfg):
    return ';'.join(f"{k}={','.join(f'{x:g}' for x in v)}" for k, v in cfg.items())


# ------------------------------------------------------------------ 3. luoi
if args.only_cfg is not None:
    from utils.utils import parse_syn_cfg
    oc = parse_syn_cfg(args.only_cfg)
    GRID = dict(base_sigma=[(2, 5)], base_scale=[(1, 1)], local_s=[(0.25, 0.9)], local_sigma=[None], local_prob=[0.5])
    EXTRA = [(oc, args.only_lp)]
elif args.quick:
    GRID = dict(base_sigma=[(2, 5), (0.5, 3)], base_scale=[(1, 1), (0.15, 0.8)],
                local_s=[(0.25, 0.9)], local_sigma=[None], local_prob=[0.5])
else:
    GRID = dict(base_sigma=[(2, 5), (1, 4), (0.5, 3), (0, 2)],
                base_scale=[(1, 1), (0.3, 1.0), (0.15, 0.8), (0.08, 0.5)],
                local_s=[(0.25, 0.9), (0.1, 0.6)],
                local_sigma=[None, (0, 2)],
                local_prob=[0.5, 0.7])
EXTRA = globals().get('EXTRA', [])
keys = list(GRID)
combos = list(itertools.product(*[GRID[k] for k in keys]))
P(f'Luoi: {len(combos)} cau hinh x {len(POOL)} cap')

res = []
t1 = time.time()
for j, vals in enumerate(combos):
    c = dict(zip(keys, vals))
    lp = c.pop('local_prob')
    cfg = {k: v for k, v in c.items() if v is not None}
    m = run_cfg(cfg, lp)
    if not m:
        continue
    goc = (cfg.get('base_sigma') == (2, 5) and cfg.get('base_scale') == (1, 1)
           and cfg.get('local_s') == (0.25, 0.9) and 'local_sigma' not in cfg and lp == 0.5)
    res.append(dict(cfg=cfg, lp=lp, m=m, d=score(m), goc=goc))
    if (j + 1) % 16 == 0:
        P(f'  {j + 1}/{len(combos)}  ({time.time() - t1:.0f}s)')
for cfg, lp in EXTRA:
    m = run_cfg(cfg, lp)
    if m:
        res.append(dict(cfg=cfg, lp=lp, m=m, d=score(m), goc=False))
res.sort(key=lambda r: r['d'])
P(f'local_bg = {args.local_bg}  (phai khop voi luc train)')

# ------------------------------------------------------------------ 4. bao cao
COLS = ['E_tot', 'p90_E', 'H3', 'H2', 'H1', 'hf', 'phu', 'p90_bd']
def row(tag, m, d=None, extra=''):
    return (f'{tag:44s} ' + ' '.join(f'{m[c]:8.4f}' for c in COLS)
            + (f' {d:6.3f}' if d is not None else '       ') + extra)

P('')
P('=' * 130)
P('KET QUA HIEU CHINH   (do_lech = tong |log ti le| tren E_tot, H3, H2 + 0.5*(phu, p90_bd); 0 = khop)')
P('=' * 130)
P(f"{'cau hinh':44s} " + ' '.join(f'{c:>8s}' for c in COLS) + '  lech')
P(row('THAT (dich)', TGT))
base = next((r for r in res if r['goc']), None)
if base:
    P(row('HIEN TAI (ban goc)', base['m'], base['d'], f"  bo {base['m']['bo']:.0%}"))
P('-' * 130)
for r in res[:12]:
    tag = f"p={r['lp']} " + cfg_str(r['cfg'])
    P(row(tag[:44], r['m'], r['d'], f"  bo {r['m']['bo']:.0%}"))

best = res[0] if args.only_cfg is None else next(r for r in res if not r['goc'])
P('')
P('TI LE SO VOI THAT  (1.00 = khop)')
P(f"{'':22s} " + ' '.join(f'{c:>8s}' for c in COLS))
for tag, m in (('hien tai', base['m'] if base else None), ('tot nhat' if args.only_cfg is None else 'cau hinh train', best['m'])):
    if m:
        P(f'{tag:22s} ' + ' '.join(f'{m[c] / max(TGT[c], 1e-9):8.2f}' for c in COLS))

P('')
P('CAU HINH TOT NHAT - dan vao lenh train:')
P(f"  --local_prob {best['lp']} --syn_cfg \"{cfg_str(best['cfg'])}\"")
P('')
P('CACH DOC')
P('  - Cot H1 va hf KHONG duoc khop co chu y: H1 cua I - T tren anh that bi nhiem nhieu')
P('    va lech vi tri giua hai lan chup. Ti le H1 duoi 1 sau hieu chinh la binh thuong.')
P('  - "bo" = ti le mau syn qua yeu (bien do < 0.004) bi bo khoi phep do. Qua 30% nghia la')
P('    cau hinh lam nhieu mau gan nhu khong co phan xa -> G_R hoc "khong co gi de tach".')
P('  - Neu cau hinh tot nhat nam o bien luoi (vd base_scale nho nhat), luoi chua du rong.')

with open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(LOG) + '\n')
import json
json.dump([dict(cfg=cfg_str(r['cfg']), local_prob=r['lp'], lech=r['d'], **r['m']) for r in res],
          open(os.path.join(args.out_dir, 'all.json'), 'w'), indent=1)
print(f"\n-> {args.out_dir}/summary.txt | all.json   ({time.time() - t0:.0f}s)")
