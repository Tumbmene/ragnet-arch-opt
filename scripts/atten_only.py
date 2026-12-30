"""Chi uoc luong a (he so kinh lam toi T) cho tung anh test. CPU, khong can GPU, ~1 phut.

Vi R >= 0 nen I = a*T + R >= a*T, suy ra a <= min(I/T).
Uoc luong chac: a = phan vi 5% cua I/T tren cac diem co T du sang.
"""
import argparse, os
import cv2
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--real20', default=''); p.add_argument('--wild', default='')
p.add_argument('--solid', default=''); p.add_argument('--postcard', default='')
p.add_argument('--q', default=5.0, type=float, help='phan vi (%%) cua I/T')
p.add_argument('--out', default='./out/atten/atten.csv')
args = p.parse_args()
os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)


def find_dir(name, hint=None):
    for root, dirs, _ in os.walk(args.search_root):
        if os.path.basename(root.rstrip('/')) == name and (hint is None or hint in root) \
                and 'blended' in dirs and 'transmission_layer' in dirs:
            return root
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


TESTSETS = [
    ('real20', args.real20 or find_dir('real20'), True),
    ('sir_wild', args.wild or find_dir('withgt', 'WildSceneDataset') or find_dir('WildSceneDataset'), False),
    ('sir_solid', args.solid or find_dir('SolidObjectDataset'), False),
    ('sir_postcard', args.postcard or find_dir('PostcardDataset'), False),
]


def est_atten(I, T, q):
    out = []
    for c in range(3):
        t, i = T[..., c], I[..., c]
        m = t > 0.12
        if m.sum() < 500:
            continue
        out.append(float(np.percentile(i[m] / t[m], q)))
    return float(np.mean(out)) if out else float('nan')


rows = []
for ds, path, resize in TESTSETS:
    if not path or not os.path.isdir(path):
        print(f'[BO QUA] {ds}'); continue
    bd, td = os.path.join(path, 'blended'), os.path.join(path, 'transmission_layer')
    names = sorted(os.listdir(bd))
    print(f'{ds:14s} {len(names):4d} anh   {path}')
    for nm in names:
        b, t = cv2.imread(os.path.join(bd, nm)), cv2.imread(os.path.join(td, nm))
        if b is None or t is None:
            continue
        if resize:
            h, w = t.shape[:2]
            sz = (300, round(300 / w * h)) if h >= w else (round(300 / h * w), 300)
            b = cv2.resize(np.float32(b), sz, interpolation=cv2.INTER_CUBIC)
            t = cv2.resize(np.float32(t), sz, interpolation=cv2.INTER_CUBIC)
        b, t = np.float32(b) / 255.0, np.float32(t) / 255.0
        a = est_atten(b, t, args.q)
        if np.isfinite(a):
            rows.append(dict(tap=ds, anh=nm, a=a))

assert rows, 'Khong doc duoc anh test nao. Kiem tra --search_root.'
df = pd.DataFrame(rows)
df.to_csv(args.out, index=False)
print(f'\n{len(df)} anh -> {args.out}')
print(f"a toan cuc: tb {df.a.mean():.4f} | trung vi {df.a.median():.4f} | "
      f"25-75% {df.a.quantile(.25):.4f}-{df.a.quantile(.75):.4f}")
for ds in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard']:
    d = df[df.tap == ds]
    if len(d):
        print(f"  {ds:14s} n={len(d):4d}  a = {d.a.mean():.4f}  (1-a = {1 - d.a.mean():.4f})")
