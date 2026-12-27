# -*- coding: utf-8 -*-
"""
syn_spectrum.py - Du lieu SYN co thieu phan SAC NET khong? KHONG train.

Cau hoi: G_R chi hoc R_hat tu du lieu tong hop (nhanh real trong solver.py KHONG co R_loss).
Neu phan xa trong syn qua mem thi G_R khong bao gio duoc day canh sac -> high(R_hat) yeu.

So ba phan bo, tat ca tren CUNG kich thuoc 224x224 de so sanh dung o muc pixel:
  SYN_R    : R sinh ra boi chinh ham syn() voi dung tham so cua lan train
  TEST_R*  : clamp(I - T, 0, 1) tren anh test that (cat 224)
  TEST_Rhat: R_hat cua G_R tren anh test (chi khi co --ckpt)

Chi so cho moi mau (tinh tren do xam cua R, va CHI o vung co phan xa):
  LL3 / H3 / H2 / H1 : ti le nang luong theo dai Haar 3 tang (cong lai = 1)
  hf                 : ||R - gauss(R, 4)||^2 / ||R||^2  = ti le nang luong tan so cao
  bien_do            : |R| trung binh trong vung co phan xa
  phu                : ti le diem anh co R > 0.05
  E_tot              : nang luong trung binh moi diem anh (de uoc luong phan nhiem)

PHAN NHIEM: tren anh that I - T = R - (1-a)*T, ma (1-a)*T la KET CAU CANH (sac).
  Vi R >= 0 nen I >= a*T, suy ra a <= min(I/T). Uoc luong vung chac: a_mu = phan vi 5% cua I/T.
  Nang luong dai cao cua phan nhiem ~ (1-a)^2 * hf(T) * E(T).
  So no voi hf(R*) * E(R*) -> biet bao nhieu phan cua hf(TEST_R*) la do T ro vao.

Doc ket qua:
  Neu SYN_R co LL3 CAO hon va hf THAP hon TEST_R* -> syn qua mem -> G_R thieu du lieu de hoc canh.
  Neu TEST_Rhat giong SYN_R hon la giong TEST_R*   -> G_R dang tai hien dung phan bo cua syn.
"""
import os
import csv
import glob
import random
import argparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser('Pho tan so cua phan xa: syn vs test')
p.add_argument('--syn_dir', default='', help='Thu muc synthetic (co transmission_layer va reflection_layer)')
p.add_argument('--syn_mode', default='mix_local')
p.add_argument('--local_prob', default=0.5, type=float)
p.add_argument('--local_bg', default=0.0, type=float)
p.add_argument('--glass_atten', default=0, type=int)
p.add_argument('--n_syn', default=400, type=int)
p.add_argument('--crops_per_test', default=3, type=int)
p.add_argument('--ckpt', default='', help='Tuy chon: checkpoint de do them pho cua R_hat')
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--real20', default=''); p.add_argument('--wild', default='')
p.add_argument('--solid', default=''); p.add_argument('--postcard', default='')
p.add_argument('--seed', default=0, type=int)
p.add_argument('--out_dir', default='./syn_spectrum')
args = p.parse_args()
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
os.makedirs(args.out_dir, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from utils.utils import syn, is_image_file
from models.band_sacm import haar_dwt

S = 224


def find_dir(name, hint=None):
    for root, dirs, _ in os.walk(args.search_root):
        if os.path.basename(root.rstrip('/')) == name and (hint is None or hint in root) \
                and 'blended' in dirs and 'transmission_layer' in dirs:
            return root
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


def find_syn():
    if args.syn_dir:
        return args.syn_dir
    for root, dirs, _ in os.walk(args.search_root):
        if 'transmission_layer' in dirs and 'reflection_layer' in dirs and 'synthetic' in root.lower():
            return root
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
    for root, dirs, _ in os.walk(args.search_root):
        if 'transmission_layer' in dirs and 'reflection_layer' in dirs:
            return root
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


TESTSETS = [
    ('real20', args.real20 or find_dir('real20'), True),
    ('sir_wild', args.wild or find_dir('withgt', 'WildSceneDataset') or find_dir('WildSceneDataset'), False),
    ('sir_solid', args.solid or find_dir('SolidObjectDataset'), False),
    ('sir_postcard', args.postcard or find_dir('PostcardDataset'), False),
]


# ----------------------------------------------------------------------------- chi so
def gauss(x, sigma):
    k = int(2 * round(3 * sigma) + 1)
    t = torch.arange(k, dtype=x.dtype) - k // 2
    w = torch.exp(-t ** 2 / (2 * sigma ** 2)); w = w / w.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode='reflect'), w.view(1, 1, 1, k))
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode='reflect'), w.view(1, 1, k, 1))


def spectrum(R):
    """R: numpy HxWx3 trong [0,1]. Tra ve dict chi so, hoac None neu anh khong co phan xa dang ke."""
    g = torch.from_numpy(R.mean(2).astype(np.float32))[None, None]
    mag = float(g.abs().mean())
    cov = float((g > 0.05).float().mean())
    if mag < 0.004:                       # gan nhu khong co phan xa -> bo qua
        return None
    l1 = haar_dwt(g); l2 = haar_dwt(l1[0]); l3 = haar_dwt(l2[0])
    e = lambda *t: float(sum((x ** 2).sum() for x in t))
    E = dict(LL3=e(l3[0]), H3=e(*l3[1:]), H2=e(*l2[1:]), H1=e(*l1[1:]))
    tot = sum(E.values()) + 1e-12
    hf = float(((g - gauss(g, 4.0)) ** 2).sum() / ((g ** 2).sum() + 1e-12))
    out = {k: v / tot for k, v in E.items()}
    out.update(hf=hf, bien_do=mag, phu=cov, E_tot=float((g ** 2).mean()))
    return out


def est_atten(I, T):
    """a_mu = phan vi 5% cua I/T tren cac diem co T du sang. I, T: HxWx3 trong [0,1]."""
    out = []
    for c in range(3):
        t, i = T[..., c], I[..., c]
        m = t > 0.12
        if m.sum() < 500:
            continue
        out.append(float(np.percentile(i[m] / t[m], 5)))
    return float(np.mean(out)) if out else float('nan')


def crop224(img):
    h, w = img.shape[:2]
    if h < S or w < S:
        img = cv2.resize(img, (max(S, w), max(S, h)), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
    y, x = random.randint(0, h - S), random.randint(0, w - S)
    return img[y:y + S, x:x + S]


# ----------------------------------------------------------------------------- SYN
def run_syn(rows):
    d = find_syn()
    assert d and os.path.isdir(d), 'Khong thay thu muc synthetic (dung --syn_dir)'
    td, rd = os.path.join(d, 'transmission_layer'), os.path.join(d, 'reflection_layer')
    names = sorted([f for f in os.listdir(td) if is_image_file(f) and os.path.isfile(os.path.join(rd, f))])
    print(f'SYN: {d}  ({len(names)} cap anh)')
    assert names, 'Thu muc synthetic khong co cap T/R nao'
    kw = dict(local_prob=args.local_prob, glass_atten=bool(args.glass_atten), local_bg=args.local_bg)
    random.shuffle(names)
    n = 0
    for nm in names:
        if n >= args.n_syn:
            break
        t = cv2.imread(os.path.join(td, nm)); r = cv2.imread(os.path.join(rd, nm))
        if t is None or r is None:
            continue
        # giong MyDataset: resize canh ngan ve [224,448] roi cat 224
        new = int(np.random.randint(224, 448) / 2) * 2
        oh, ow = t.shape[:2]
        if ow >= oh:
            size = (round(new / oh * ow), new)
        else:
            size = (new, round(new / ow * oh))
        t = cv2.resize(np.float32(t), size, interpolation=cv2.INTER_CUBIC)
        r = cv2.resize(np.float32(r), size, interpolation=cv2.INTER_CUBIC)
        t, r = crop224(t), crop224(r)
        _, R, _ = syn(t, r, mode=args.syn_mode, **kw)
        s = spectrum(np.asarray(R))
        if s:
            rows.append(dict(nguon='SYN_R', tap='syn', **s)); n += 1
    print(f'  -> dung {n} mau syn')


# ----------------------------------------------------------------------------- TEST
def run_test(rows, att, gr_m=None):
    for ds, path, resize in TESTSETS:
        if not path or not os.path.isdir(path):
            print(f'[BO QUA] {ds}')
            continue
        bd, td = os.path.join(path, 'blended'), os.path.join(path, 'transmission_layer')
        names = sorted(os.listdir(bd))
        print(f'TEST {ds}: {path} ({len(names)} anh)')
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
            a = est_atten(b, t)
            if np.isfinite(a):
                att.append(dict(tap=ds, anh=nm, a=a))
            rh_full = None
            if gr_m is not None:
                with torch.no_grad():
                    x = torch.from_numpy(b[..., ::-1].copy()).permute(2, 0, 1)[None].to(device)
                    rh_full = gr_m(x)[0].permute(1, 2, 0).cpu().numpy()[..., ::-1].copy()
            for _ in range(args.crops_per_test):
                h, w = t.shape[:2]
                if h < S or w < S:
                    break
                y, x0 = random.randint(0, h - S), random.randint(0, w - S)
                bb, tt = b[y:y + S, x0:x0 + S], t[y:y + S, x0:x0 + S]
                s = spectrum(np.clip(bb - tt, 0, 1))
                if s:
                    rows.append(dict(nguon='TEST_R*', tap=ds, **s))
                st = spectrum(tt)
                if st:
                    rows.append(dict(nguon='TEST_T', tap=ds, **st))
                if rh_full is not None:
                    s2 = spectrum(np.clip(rh_full[y:y + S, x0:x0 + S], 0, 1))
                    if s2:
                        rows.append(dict(nguon='TEST_Rhat', tap=ds, **s2))


# ----------------------------------------------------------------------------- main
def main():
    gr_m = None
    if args.ckpt:
        from models.GR import GR_Model
        from models.encoder_build import encoder
        from models.semantic_prior import detect_backbone
        from models.rrm import detect_rrm
        from models.rlh import detect_rlh, detect_rlh_lap, detect_rlh_out
        from models.strength import detect_strength
        ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        if 'GR_state' not in ck and 'state_dict_R' in ck:
            ck = {'GR_state': ck['state_dict_R'], 'GT_state': ck['state_dict_T']}
        S_R, S_T = ck['GR_state'], ck['GT_state']
        use_tb = any(k.startswith('tb') for k in S_R)
        nb = len({k.split('.')[2] for k in S_R if k.startswith('tb4.blocks.')}) if use_tb else 1
        bb = detect_backbone(S_R)
        st_r, _ = detect_strength(S_R, S_T)
        gr_m = GR_Model(encoder(), use_tb=use_tb, tb_blocks=nb, use_prior=bb is not None,
                        prior_backbone=bb or 'maxvit', prior_pretrained=False, use_rrm=detect_rrm(S_R),
                        use_rlh=detect_rlh(S_R), use_strength=st_r, rlh_lap=detect_rlh_lap(S_R),
                        rlh_out=detect_rlh_out(S_R), use_hfd=any(k.startswith('hfd.') for k in S_R)).to(device)
        gr_m.load_state_dict(S_R, strict=True); gr_m.eval()
        print('Da nap G_R tu', args.ckpt)

    rows, att = [], []
    run_syn(rows)
    run_test(rows, att, gr_m)
    assert rows, 'Khong thu duoc mau nao'
    if att:
        import pandas as pd
        pd.DataFrame(att).to_csv(os.path.join(args.out_dir, 'atten.csv'), index=False)
    with open(os.path.join(args.out_dir, 'spectrum.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summarize(rows, att)


def summarize(rows, att):
    import pandas as pd
    df = pd.DataFrame(rows)
    lines = []
    P = lines.append
    cols = ['LL3', 'H3', 'H2', 'H1', 'hf', 'bien_do', 'phu', 'E_tot']
    P('PHO TAN SO CUA PHAN XA (tat ca tren mieng 224x224, do xam)')
    P('  LL3..H1 = ti le nang luong theo dai Haar (cong lai = 1). LL3 cao = MEM.')
    P('  hf      = ti le nang luong o tan so cao. hf cao = SAC.')
    P('')
    P('A. Trung binh theo nguon')
    P(f"{'nguon':11s} {'n':>5s} " + ' '.join(f'{c:>9s}' for c in cols))
    for nguon in ['SYN_R', 'TEST_R*', 'TEST_Rhat', 'TEST_T']:
        d = df[df.nguon == nguon]
        if not len(d):
            continue
        P(f"{nguon:11s} {len(d):5d} " + ' '.join(f'{d[c].mean():9.4f}' for c in cols))
    P('')
    P('B. TEST_R* chi tiet theo tap (de thay syn lech so voi tung tap)')
    P(f"{'tap':13s} {'n':>5s} " + ' '.join(f'{c:>9s}' for c in cols))
    for ds in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard']:
        d = df[(df.nguon == 'TEST_R*') & (df.tap == ds)]
        if len(d):
            P(f"{ds:13s} {len(d):5d} " + ' '.join(f'{d[c].mean():9.4f}' for c in cols))
    P('')
    P('C. Phan bo hf (ti le nang luong tan so cao) - xem co lech han khong')
    P(f"{'nguon':11s} " + ' '.join(f'{q:>9s}' for q in ['10%', '25%', 'trung vi', '75%', '90%']))
    for nguon in ['SYN_R', 'TEST_R*', 'TEST_Rhat']:
        d = df[df.nguon == nguon]
        if len(d):
            q = d.hf.quantile([.1, .25, .5, .75, .9]).values
            P(f"{nguon:11s} " + ' '.join(f'{v:9.4f}' for v in q))
    P('')
    P('D. Ti le so sanh')
    s = df[df.nguon == 'SYN_R']; t = df[df.nguon == 'TEST_R*']; h = df[df.nguon == 'TEST_Rhat']
    if len(s) and len(t):
        P(f"  hf(SYN) / hf(TEST_R*)      = {s.hf.mean() / max(t.hf.mean(), 1e-9):.3f}   (<1 = syn MEM hon anh that)")
        P(f"  LL3(SYN) - LL3(TEST_R*)    = {s.LL3.mean() - t.LL3.mean():+.4f}  (>0 = syn don nang luong vao dai thap)")
    if len(h) and len(t):
        P(f"  hf(Rhat) / hf(TEST_R*)     = {h.hf.mean() / max(t.hf.mean(), 1e-9):.3f}   (<1 = R_hat qua MEM so voi that)")
    if len(h) and len(s):
        P(f"  hf(Rhat) / hf(SYN)         = {h.hf.mean() / max(s.hf.mean(), 1e-9):.3f}   (~1 = R_hat tai hien dung syn)")
    P('')
    P('E. PHAN NHIEM: bao nhieu phan cua hf(TEST_R*) la ket cau cua T ro vao?')
    t = df[df.nguon == 'TEST_R*']; tt = df[df.nguon == 'TEST_T']
    if len(t) and len(tt):
        Eh_R = float((t.hf * t.E_tot).mean())
        Eh_T = float((tt.hf * tt.E_tot).mean())
        P(f"  nang luong dai cao cua R*  = {Eh_R:.6f}")
        P(f"  nang luong dai cao cua T   = {Eh_T:.6f}   (gap {Eh_T / max(Eh_R, 1e-12):.1f} lan)")
        if att:
            a = pd.DataFrame(att)
            P(f"  a_mu (he so kinh lam toi T), uoc tu phan vi 5% cua I/T:")
            P(f"    trung binh {a.a.mean():.4f} | trung vi {a.a.median():.4f} | "
              f"phan vi 25-75% {a.a.quantile(.25):.4f}-{a.a.quantile(.75):.4f}")
            for ds in ['real20', 'sir_wild', 'sir_solid', 'sir_postcard']:
                d = a[a.tap == ds]
                if len(d):
                    P(f"    {ds:13s} a = {d.a.mean():.4f}  (1-a = {1 - d.a.mean():.4f})")
        P('')
        P(f"  Phan nhiem uoc tinh = (1-a)^2 * E_cao(T) / E_cao(R*):")
        cands = sorted(set([round(1 - pd.DataFrame(att).a.mean(), 3)] if att else []) | {0.05, 0.10, 0.15})
        for d1a in cands:
            frac = d1a ** 2 * Eh_T / max(Eh_R, 1e-12)
            tag = '   <-- uoc tu du lieu' if att and abs(d1a - (1 - pd.DataFrame(att).a.mean())) < 1e-6 else ''
            P(f"    1-a = {d1a:.3f}  ->  {frac * 100:6.1f}% cua nang luong dai cao cua R*{tag}")
        P('')
        P('  Duoi ~20%  -> hf(TEST_R*) chu yeu la phan xa THAT. Ket luan "syn qua mem" dung vung.')
        P('  Tren ~50%  -> hf(TEST_R*) chu yeu la ket cau T ro vao. Phai danh gia lai ca huong tan so cao.')
        P('  Luu y: cong thuc gia dinh dai cao cua R va cua T khong tuong quan, nen day la uoc luong tho.')
    P('')
    P('CACH DOC')
    P('  hf(SYN)/hf(TEST_R*) < ~0.7  -> du lieu syn qua mem. G_R chua tung duoc day canh phan xa sac.')
    P('                                 => phai sua BO TONG HOP truoc, nhanh HF trong kien truc moi co tac dung.')
    P('  ti le ~1                    -> syn khong thieu dai cao. Loi nam o kien truc / cach hoc, khong o du lieu.')
    P('  hf(Rhat) gan hf(SYN) hon gan hf(TEST_R*) -> G_R dang tai hien dung phan bo ma no duoc day.')
    txt = '\n'.join(lines)
    print('\n' + txt)
    open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8').write(txt)


if __name__ == '__main__':
    main()
