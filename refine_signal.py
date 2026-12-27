"""Sau luot 1, co du thong tin de SUA R_hat khong?  (do truoc khi xay luot G_R thu hai). CPU, khong train.

Doc anh eval da luu: I (_input), T (_gt), T_hat (_<model>), R_hat (_<model>_R).
Phan xa that R* = clip(I - T).  Hai uoc luong phan xa co sau luot 1:
    R1 = R_hat (G_R tu doan tu I)
    R2 = clip(I - T_hat) (phan anh G_T da "cat bo" - G_T noi phan xa nam o dau)
Neu R2 sai KHAC cho voi R1 (bu tru nhau) thi tron hai cai se gan R* hon ca hai
=> khoi tinh chinh co tin hieu that de hoc. Neu R2 chi la ban sao cua R1 -> khong co gi moi.
Tach rieng vung manh / vung sach vi do la hai cho R_hat dang sai.
"""
import argparse, glob, os
import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--img_root', default='', help='.../eval_xxx/images (trong = tu tim)')
p.add_argument('--model', default='fulln')
p.add_argument('--out_dir', default='./out/refine_signal')
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
LOG = []
def P(s=''):
    print(s, flush=True); LOG.append(s)

root = args.img_root
if not root:
    for dp, dirs, files in os.walk('/kaggle'):
        if os.path.basename(dp) == 'images' and os.path.isdir(os.path.join(dp, 'sir_solid')) \
                and glob.glob(os.path.join(dp, 'sir_solid', f'*_{args.model}_R.png')):
            root = dp; break
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer', 'maps')]
assert root, f'Khong thay thu muc images co *_{args.model}_R.png'
P(f'images = {root}   model = {args.model}')

def rd(path):
    x = cv2.imread(path)
    return None if x is None else x.astype(np.float32) / 255.0

W = np.linspace(0, 1, 21)          # trong so tron: R = w*R1 + (1-w)*R2
rows = []
for ds in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard', 'nature20']:
    d = os.path.join(root, ds)
    if not os.path.isdir(d):
        continue
    for gtp in sorted(glob.glob(os.path.join(d, '*_gt.png'))):
        nm = os.path.basename(gtp)[:-7]
        I, T = rd(os.path.join(d, nm + '_input.png')), rd(gtp)
        Th, R1 = rd(os.path.join(d, f'{nm}_{args.model}.png')), rd(os.path.join(d, f'{nm}_{args.model}_R.png'))
        if any(x is None for x in (I, T, Th, R1)) or not (I.shape == T.shape == Th.shape == R1.shape):
            continue
        Rs = np.clip(I - T, 0, 1)
        R2 = np.clip(I - Th, 0, 1)
        m = cv2.GaussianBlur(np.abs(I - T).mean(2), (0, 0), 3.0)
        regions = {'tat_ca': np.ones_like(m, bool), 'sach': m < 0.01, 'manh': m > 0.1}
        r = dict(tap=ds, anh=nm)
        for rg, msk in regions.items():
            if msk.sum() < 100:
                continue
            mk = msk[..., None]
            e1 = float((((R1 - Rs) ** 2) * mk).sum() / (mk.sum() * 3))
            e2 = float((((R2 - Rs) ** 2) * mk).sum() / (mk.sum() * 3))
            eb = [float((((w * R1 + (1 - w) * R2 - Rs) ** 2) * mk).sum() / (mk.sum() * 3)) for w in W]
            r[f'e1_{rg}'], r[f'e2_{rg}'] = e1, e2
            r[f'eb_{rg}'], r[f'wb_{rg}'] = min(eb), float(W[int(np.argmin(eb))])
            r[f'eb05_{rg}'] = eb[10]                                   # tron 50/50, khong can biet dap an
            # hai sai so co bu tru nhau khong: tuong quan giua (R1-R*) va (R2-R*)
            a, b = (R1 - Rs)[msk].ravel(), (R2 - Rs)[msk].ravel()
            r[f'corr_{rg}'] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else np.nan
            r[f'bd_R1_{rg}'] = float(R1[msk].mean()); r[f'bd_R2_{rg}'] = float(R2[msk].mean()); r[f'bd_Rs_{rg}'] = float(Rs[msk].mean())
        rows.append(r)

import pandas as pd
D = pd.DataFrame(rows)
assert len(D), 'Khong doc duoc anh nao'
D.to_csv(os.path.join(args.out_dir, 'per_image.csv'), index=False)
psnr = lambda mse: 10 * np.log10(1.0 / max(mse, 1e-12))

P('')
P('=' * 100)
P('SAI SO UOC LUONG PHAN XA so voi R* = clip(I - T)   (PSNR cua R, cao = gan R* hon)')
P('  R1 = R_hat cua G_R | R2 = clip(I - T_hat) | 50/50 = tron deu (khong can dap an) | tot nhat = trong so tot nhat tung anh (tran)')
P('=' * 100)
for rg, lab in (('tat_ca', 'TOAN ANH'), ('manh', 'VUNG PHAN XA MANH'), ('sach', 'VUNG SACH')):
    if f'e1_{rg}' not in D:
        continue
    P(''); P(f'[{lab}]')
    P(f"  {'tap':14s} {'n':>4s} {'R1':>7s} {'R2':>7s} {'50/50':>7s} {'tot nhat':>9s} {'LOI MOI':>8s} {'w tot':>6s} {'corr sai so':>12s} {'bd R1':>7s} {'bd R2':>7s} {'bd R*':>7s}")
    for ds in ['TAT CA', 'real20', 'sir_wild', 'sir_solid', 'sir_postcard', 'nature20']:
        g = (D if ds == 'TAT CA' else D[D.tap == ds]).dropna(subset=[f'e1_{rg}'])
        if len(g) < 3:
            continue
        P(f"  {ds:14s} {len(g):4d} {psnr(g[f'e1_{rg}'].mean()):7.2f} {psnr(g[f'e2_{rg}'].mean()):7.2f} "
          f"{psnr(g[f'eb05_{rg}'].mean()):7.2f} {psnr(g[f'eb_{rg}'].mean()):9.2f} "
          f"{psnr(g[f'eb_{rg}'].mean()) - max(psnr(g[f'e1_{rg}'].mean()), psnr(g[f'e2_{rg}'].mean())):+8.2f} {g[f'wb_{rg}'].median():6.2f} "
          f"{g[f'corr_{rg}'].median():12.3f} {g[f'bd_R1_{rg}'].mean():7.4f} {g[f'bd_R2_{rg}'].mean():7.4f} {g[f'bd_Rs_{rg}'].mean():7.4f}")

g = D.dropna(subset=['e1_tat_ca'])
p1, p2, pb = psnr(g.e1_tat_ca.mean()), psnr(g.e2_tat_ca.mean()), psnr(g.eb_tat_ca.mean())
P('')
P(f'TOM TAT (toan anh): R1 {p1:.2f} | R2 {p2:.2f} | tron tot nhat {pb:.2f}  ->  LOI MOI = {pb - max(p1, p2):+.2f} dB so voi cai tot hon trong hai')
P('')
P('CACH DOC')
P('  Chu y: R2 = I - T_hat la chinh uoc luong phan xa ma G_T DA CO. Dua lai R2 cho G_T thi G_T gan nhu chi tai')
P('  tao T_hat cu -> khong loi gi. Thong tin MOI chi co khi tron R1 va R2 gan R* hon CA HAI.')
P('  => Cot quyet dinh la LOI MOI = (tron tot nhat) - max(R1, R2).')
P('  LOI MOI >= ~1 dB, nhat la o vung manh/sach  -> hai nhanh bu tru nhau that -> luot G_R thu hai co tin hieu.')
P('  LOI MOI ~ 0 (tron tot nhat = R2, w tot ~ 0)  -> G_T da biet het, G_R khong them gi -> luot 2 trung tinh. Bo.')
P('  LOI MOI ~ 0 (w tot ~ 1)                      -> G_T khong them gi cho G_R -> cung bo.')
P('  corr sai so gan 1 -> hai uoc luong sai cung cho. Thap/am -> sai khac cho, bu tru duoc.')
with open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(LOG) + '\n')
