# -*- coding: utf-8 -*-
"""
diag_label_src.py - Nhãn RLH trên ảnh thật Nature có bị nhiễu không? M̂ có bật nhầm ở vùng sạch không?

Phần 1 (CPU, không cần checkpoint): với mỗi nguồn ảnh thật (real-89, nature-200), đo cho từng ảnh
  - ratio  : median( lowpass(I) / lowpass(T) )  -> I sáng hơn T (>1) hay tối hơn (<1)
  - â      : độ truyền ước lượng (estimate_a, kẹp [0.8, 1]) như lúc train
  - shift  : độ lệch vị trí I so với T (pixel, phase correlation trên ảnh gradient)
  - cov_*  : phần trăm điểm ảnh có nhãn > 0.5, với các kiểu nhãn: cur (v9g / v9gn), s03, maxrf, union
  - cov_aff: nhãn cur nhưng thay â·T bằng khớp affine a·T + b từng kênh (bỏ lệch màu / độ sáng)
  Nếu cov_cur của Nature cao hơn hẳn real-89 và cov_aff giảm mạnh -> nhãn đang bắt lệch màu / sáng, không phải phản xạ.

Phần 2 (tùy chọn, cần --ckpts): M̂ = sigmoid(logit RLH) của từng checkpoint
  - trên ảnh train thật: mean M̂, IoU với nhãn cur
  - trên tập test (Postcard, Solid, Wild, Real20): mean M̂ và % điểm M̂ > 0.5 ở vùng SẠCH (|I − T| làm mượt < 0.01)
    và vùng phản xạ nặng (>= 0.3). So v9g với v9gn: M̂ của v9gn bật nhiều hơn ở vùng sạch -> khớp lỗi Postcard.

Chạy:
  python diag_label_src.py --src real=<.../real>,nature=<.../nature> [--ckpts v9g=<pth>,v9gn=<pth>] --out_dir ./diag_label
"""
import os
import csv
import argparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from models.rlh import loc_label, lowpass, loc_iou

p = argparse.ArgumentParser()
p.add_argument('--src', required=True, help='ten=thư mục (chứa blended/, transmission_layer/), cách nhau dấu phẩy')
p.add_argument('--ckpts', default='', help='ten=checkpoint, cách nhau dấu phẩy (bỏ trống = chỉ chạy phần 1)')
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--short', default=352, type=int, help='Resize cạnh ngắn (lúc train ảnh thật resize 224–480 rồi cắt 224)')
p.add_argument('--n_grid', default=12, type=int, help='Số ảnh Nature có nhãn phủ rộng nhất để lưu lưới')
p.add_argument('--out_dir', default='./diag_label')
args = p.parse_args()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(args.out_dir, exist_ok=True)
IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')


def read_pair(d, n, short=None):
    I = cv2.imread(os.path.join(d, 'blended', n)); T = cv2.imread(os.path.join(d, 'transmission_layer', n))
    if I is None or T is None:
        return None, None
    if I.shape != T.shape:
        I = cv2.resize(I, (T.shape[1], T.shape[0]), interpolation=cv2.INTER_CUBIC)
    if short:
        h, w = T.shape[:2]; s = short / min(h, w)
        sz = (int(round(w * s / 2) * 2), int(round(h * s / 2) * 2))
        I, T = cv2.resize(I, sz, interpolation=cv2.INTER_CUBIC), cv2.resize(T, sz, interpolation=cv2.INTER_CUBIC)
    return I, T


def to_t(x):
    return torch.from_numpy(np.ascontiguousarray(x)).float().div(255).permute(2, 0, 1)[None].to(dev)


def shift_px(I, T):
    def g(x):
        x = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return cv2.magnitude(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))
    win = cv2.createHanningWindow(I.shape[1::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(g(T), g(I), win)
    return float(np.hypot(dx, dy))


def affine_label(It, Tt, lo=0.02, hi=0.10):
    """Nhãn cur nhưng khớp I ≈ a·T + b từng kênh (bình phương nhỏ nhất) thay cho â·T."""
    Il, Tl = lowpass(It), lowpass(Tt)
    fit = torch.empty_like(Tt)
    for c in range(3):
        t, i = Tl[0, c].flatten(), Il[0, c].flatten()
        A = torch.stack([t, torch.ones_like(t)], 1)
        sol = torch.linalg.lstsq(A.cpu(), i.cpu()[:, None]).solution.to(dev)
        fit[0, c] = Tt[0, c] * sol[0, 0] + sol[1, 0]
    m = lowpass((It - fit).clamp(min=0)).amax(1, keepdim=True)
    return ((m - lo) / (hi - lo)).clamp(0, 1)


def cov(x):
    return float((x > 0.5).float().mean())


# ----------------------------------------------------------------------------- phần 1
srcs = [tuple(s.split('=', 1)) for s in args.src.split(',') if s.strip()]
rows = []
for name, d in srcs:
    names = sorted(f for f in os.listdir(os.path.join(d, 'transmission_layer')) if f.lower().endswith(IMG_EXT))
    print(f'== {name}: {len(names)} ảnh ({d})')
    for n in names:
        I, T = read_pair(d, n, args.short)
        if I is None:
            continue
        It, Tt = to_t(I), to_t(T)
        with torch.no_grad():
            ratio = float(torch.median(lowpass(It) / lowpass(Tt).clamp_min(0.05)))
            from models.rlh import estimate_a
            a_hat = float(estimate_a(It, Tt).mean())
            lab = {k: loc_label(It, Tt, None, mode=k) for k in ('cur', 's03', 'maxrf', 'union')}
            aff = affine_label(It, Tt)
        rows.append(dict(src=name, image=n, ratio=ratio, a_hat=a_hat, shift=shift_px(I, T),
                         **{f'cov_{k}': cov(v) for k, v in lab.items()}, cov_aff=cov(aff),
                         mean_cur=float(lab['cur'].mean())))
with open(os.path.join(args.out_dir, 'label_per_image.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

lines = []
P = lines.append
cols = ['ratio', 'a_hat', 'shift', 'cov_cur', 'cov_aff', 'cov_s03', 'cov_maxrf', 'cov_union']
P('PHẦN 1 - nhãn RLH theo nguồn ảnh thật (trung vị [trung bình]); cov = % điểm ảnh nhãn > 0.5')
P(f"{'src':8s} {'n':>4s} " + ' '.join(f'{c:>15s}' for c in cols))
for name, _ in srcs:
    R = [r for r in rows if r['src'] == name]
    P(f'{name:8s} {len(R):4d} ' + ' '.join(
        f"{np.median([r[c] for r in R]):7.3f} [{np.mean([r[c] for r in R]):5.3f}]" for c in cols))
    P(f"{'':13s} I sáng hơn T >3%: {np.mean([r['ratio'] > 1.03 for r in R]) * 100:4.0f}% ảnh | "
      f"lệch > 2px: {np.mean([r['shift'] > 2 for r in R]) * 100:4.0f}% ảnh | "
      f"nhãn cur phủ > 50% ảnh: {np.mean([r['cov_cur'] > 0.5 for r in R]) * 100:4.0f}% ảnh")

# lưới các ảnh Nature có nhãn phủ rộng nhất: I | T | nhãn cur | nhãn affine
grid_src = 'nature' if any(s[0] == 'nature' for s in srcs) else srcs[-1][0]
gd = dict(srcs)[grid_src]
top = sorted([r for r in rows if r['src'] == grid_src], key=lambda r: -r['cov_cur'])[:args.n_grid]
gdir = os.path.join(args.out_dir, f'grid_{grid_src}'); os.makedirs(gdir, exist_ok=True)
for r in top:
    I, T = read_pair(gd, r['image'], 256)
    It, Tt = to_t(I), to_t(T)
    with torch.no_grad():
        l1 = loc_label(It, Tt, None, mode='cur')[0, 0].cpu().numpy(); l2 = affine_label(It, Tt)[0, 0].cpu().numpy()
    hm = [cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_JET) for x in (l1, l2)]
    cv2.imwrite(os.path.join(gdir, f"{r['cov_cur']:.2f}_{os.path.splitext(r['image'])[0]}.jpg"), np.concatenate([I, T] + hm, 1))
P(f'\nĐã lưu lưới {len(top)} ảnh {grid_src} (I | T | nhãn cur | nhãn affine) vào {gdir}')


# ----------------------------------------------------------------------------- phần 2
def load_gr(path):
    from models.GR import GR_Model
    from models.encoder_build import encoder
    from models.semantic_prior import detect_backbone
    from models.rrm import detect_rrm
    from models.rlh import detect_rlh, detect_rlh_lap, detect_rlh_out
    from models.strength import detect_strength
    ck = torch.load(path, map_location='cpu', weights_only=False)
    S = ck['GR_state']
    assert detect_rlh(S), f'{path} không có RLH'
    bb = detect_backbone(S)
    st_r, _ = detect_strength(S, ck['GT_state'])
    use_tb = any(k.startswith('tb') for k in S)
    tb_blocks = len({k.split('.')[2] for k in S if k.startswith('tb4.blocks.')}) if use_tb else 1
    gr = GR_Model(encoder(), use_tb=use_tb, tb_blocks=tb_blocks, use_prior=bb is not None,
                  prior_backbone=bb or 'maxvit', prior_pretrained=False, use_rrm=detect_rrm(S), use_rlh=True,
                  use_strength=st_r, rlh_lap=detect_rlh_lap(S), rlh_out=detect_rlh_out(S)).to(dev)
    gr.load_state_dict(S, strict=True); gr.eval()
    return gr


def find_dir(nm, hint=None):
    for root, dirs, _ in os.walk(args.search_root):
        if os.path.basename(root.rstrip('/')) == nm and (hint is None or hint in root) and 'blended' in dirs:
            return root
        dirs[:] = [x for x in dirs if x not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


def m_hat(gr, It):
    gr(It)
    return torch.sigmoid(gr.last_loc_logit[:, :1])


if args.ckpts:
    tests = [('real20', find_dir('real20')), ('wild', find_dir('withgt', 'WildSceneDataset') or find_dir('WildSceneDataset')),
             ('solid', find_dir('SolidObjectDataset')), ('postcard', find_dir('PostcardDataset'))]
    P('\nPHẦN 2 - M̂ của từng checkpoint')
    P('  (a) ảnh train thật: mean M̂ | mean nhãn cur | IoU@0.5')
    P('  (b) tập test: M̂>0.5 ở vùng SẠCH (|I−T|<0.01) | mean M̂ vùng sạch | M̂>0.5 ở vùng NẶNG (>=0.3)')
    rows2 = []
    for tag, path in [tuple(s.split('=', 1)) for s in args.ckpts.split(',') if s.strip()]:
        gr = load_gr(path)
        P(f'\n[{tag}] {path}')
        with torch.no_grad():
            for name, d in srcs:
                ms, ls, ious = [], [], []
                for r in [r for r in rows if r['src'] == name]:
                    I, T = read_pair(d, r['image'], 256)
                    It, Tt = to_t(I), to_t(T)
                    mh = m_hat(gr, It); lb = loc_label(It, Tt, None, mode='cur')
                    ms.append(float(mh.mean())); ls.append(float(lb.mean())); ious.append(loc_iou(mh, lb))
                P(f'  (a) {name:8s} M̂ {np.mean(ms):.3f} | nhãn {np.mean(ls):.3f} | IoU {np.mean(ious):.3f}')
                rows2.append(dict(ckpt=tag, set=name, kind='train', m_mean=np.mean(ms), lab_mean=np.mean(ls), iou=np.mean(ious)))
            for name, d in tests:
                if not d:
                    continue
                fc, mc, fh = [], [], []
                for n in sorted(os.listdir(os.path.join(d, 'blended'))):
                    I, T = read_pair(d, n, 300 if name == 'real20' else None)
                    if I is None:
                        continue
                    mh = m_hat(gr, to_t(I))[0, 0].cpu().numpy()
                    mh = cv2.resize(mh, (I.shape[1], I.shape[0]))
                    df = cv2.GaussianBlur(np.abs(I.astype(np.float32) - T.astype(np.float32)).mean(2) / 255.0, (0, 0), 3)
                    cl, hv = df < 0.01, df >= 0.3
                    if cl.any():
                        fc.append(float((mh[cl] > 0.5).mean())); mc.append(float(mh[cl].mean()))
                    if hv.any():
                        fh.append(float((mh[hv] > 0.5).mean()))
                P(f'  (b) {name:8s} sạch: M̂>0.5 {np.mean(fc) * 100:5.1f}% | mean {np.mean(mc):.3f} | nặng: M̂>0.5 {np.mean(fh) * 100:5.1f}%')
                rows2.append(dict(ckpt=tag, set=name, kind='test', clean_on=np.mean(fc), clean_mean=np.mean(mc), heavy_on=np.mean(fh)))
        del gr
        torch.cuda.empty_cache()
    keys = sorted({k for r in rows2 for k in r})
    with open(os.path.join(args.out_dir, 'mhat_stats.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows2)

txt = '\n'.join(lines)
print('\n' + txt)
open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8').write(txt)
