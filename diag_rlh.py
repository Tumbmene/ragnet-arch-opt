"""
[RLH v2 - chẩn đoán, KHÔNG train]  Trả lời 2 câu hỏi trước khi chốt RLH v2:

 (1) Vùng heavy (lowpass|I−T| >= 0.3) là LÓA MỊN hay PHẢN XẠ CÓ CẤU TRÚC?
     -> thống kê trong/ngoài vùng heavy: độ sáng I, tỉ lệ điểm cháy sáng, độ mạnh gradient của I và của T
     -> lưới ảnh cho các ảnh then chốt (Input | T | T̂ | heavy | nhãn hiện tại | nhãn thang 0.3 | MaxRF | M̂ | sót trong T̂)

 (2) Nhãn nào trùng với CHỖ v9g ĐANG SAI?
     Nhãn (đều tính từ I và T thật):
        cur   : nhãn RLH hiện tại  clamp((m − 0.02)/0.08), m = max_c lowpass(relu(I − â·T))
        s03   : nhãn độ mạnh       clamp(m / 0.3)
        maxrf : MaxRF gradient     lowpass( 1[ |∇I| > |∇T| + δ ] )   (Zhu et al., CVPR 2024)
        Mhat  : M̂ mà RLH của checkpoint đang dự đoán (không dùng T) -> đo RLH hiện tại tốt tới đâu
     Đích:
        A heavy : lowpass|I − T| >= 0.3                      (vùng phép thử oracle cho thấy đáng lấp)
        B grad  : lowpass(relu(|∇T̂| − |∇T|)) > tau_g       (CẠNH PHẢN XẠ CÒN SÓT trong T̂)
        B err   : lowpass|T̂ − T| > tau_e                    (chỗ T̂ sai nhiều)
     Lưu ý: đích A định nghĩa bằng cường độ -> nhãn cur/s03 thắng ở A gần như "theo định nghĩa".
            Đích B mới là phép thử độc lập.
     Thước đo: AP (gộp điểm ảnh) + R-precision trung bình theo ảnh (chọn đúng k điểm có nhãn cao nhất,
               k = số điểm đích của ảnh đó -> bắt được bao nhiêu % đích).

Dùng:
  python diag_rlh.py --ckpt <epoch_006.pth của v9g> --out_dir ./diag_rlh [--sets real20,sir_wild]
"""
import os, sys, argparse, csv, json
import numpy as np
import cv2

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--out_dir', default='./diag_rlh')
ap.add_argument('--sets', default='real20,sir_wild')
ap.add_argument('--search_root', default='/kaggle/input')
ap.add_argument('--heavy', default=0.3, type=float)
ap.add_argument('--delta', default=0.02, type=float, help='MaxRF: |∇I| > |∇T| + delta')
ap.add_argument('--tau_g', default=0.03, type=float)
ap.add_argument('--tau_e', default=0.08, type=float)
ap.add_argument('--px', default=20000, type=int, help='số điểm ảnh lấy mẫu mỗi ảnh cho AP')
ap.add_argument('--key', default='sir_wild:049,sir_wild:014,sir_wild:015,sir_wild:025,sir_wild:042,'
                                'sir_wild:001,sir_wild:046,real20:87,real20:110,real20:46')
ap.add_argument('--grid_top', default=6, type=int, help='vẽ thêm N ảnh có vùng heavy lớn nhất')
ap.add_argument('--bands', default=1, type=int, help='1 = thêm phân tích THEO DẢI Haar (LL1, H1, LL2, H2)')
ap.add_argument('--tau_ll', default=0.04, type=float, help='đích dải LL: |LL(T̂) − LL(T)| > tau_ll')
ap.add_argument('--tau_h', default=0.02, type=float, help='đích dải H : năng lượng |H(T̂) − H(T)| > tau_h')
args = ap.parse_args()
os.makedirs(os.path.join(args.out_dir, 'grids'), exist_ok=True)

# eval_compare đọc tham số dòng lệnh lúc import -> đặt sys.argv trước
_argv = sys.argv
sys.argv = ['eval_compare.py', '--search_root', args.search_root, '--save_images', '0', '--save_maps', '0']
import torch
import eval_compare as ec
from models.rlh import loc_label, lowpass, estimate_a
sys.argv = _argv

from sklearn.metrics import average_precision_score

dev = ec.device
gt_m, gr_m = ec.load_models(args.ckpt)
assert getattr(gr_m, 'use_rlh', False), 'Checkpoint không có RLH (cần v8 trở lên, ví dụ v9g)'


# ----------------------------------------------------------------------------- tiện ích (numpy, ảnh HxW)
def gblur(x, s=3.0):
    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)


def gradmag(img3):
    """img3: HxWx3 float [0,1] -> độ lớn Sobel trên ảnh xám."""
    g = img3.mean(2).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return np.sqrt(gx * gx + gy * gy)


def to_np(t):
    return t[0].detach().float().cpu().numpy().transpose(1, 2, 0)


def rprec(score, target):
    k = int(target.sum())
    if k == 0:
        return np.nan
    idx = np.argpartition(-score.ravel(), k - 1)[:k]
    return float(target.ravel()[idx].mean())


def norm01(x):
    return np.clip(x, 0, 1)


def color(x, cmap=cv2.COLORMAP_JET):
    return cv2.applyColorMap((norm01(x) * 255).astype(np.uint8), cmap)


def lab(im, t):
    im = np.ascontiguousarray(im.copy())
    cv2.putText(im, t, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3)
    cv2.putText(im, t, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return im


def haar(x):
    """Haar 1 mức kiểu TRUNG BÌNH (cùng thang với điểm ảnh): x HxW(xC) -> LL, H (= năng lượng 3 hướng)."""
    h, w = (x.shape[0] // 2) * 2, (x.shape[1] // 2) * 2
    x = x[:h, :w]
    a, b, c, d = x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]
    LL = (a + b + c + d) / 4
    LH, HL, HH = (a - b + c - d) / 4, (a + b - c - d) / 4, (a - b - c + d) / 4
    return LL, np.sqrt(LH ** 2 + HL ** 2 + HH ** 2)


def down2(m):
    h, w = (m.shape[0] // 2) * 2, (m.shape[1] // 2) * 2
    m = m[:h, :w]
    return (m[0::2, 0::2] + m[0::2, 1::2] + m[1::2, 0::2] + m[1::2, 1::2]) / 4


BANDS = ['LL1', 'H1', 'LL2', 'H2']
BLABELS = ['s03', 'maxrf', 'band_mrf', 'Mhat']
bpool = {(l, b): ([], []) for l in BLABELS for b in BANDS}
brp = {(l, b): [] for l in BLABELS for b in BANDS}

LABELS = ['cur', 's03', 'maxrf', 'Mhat']
TARGETS = ['A_heavy', 'B_grad', 'B_err']
pool = {(l, t): ([], []) for l in LABELS for t in TARGETS}
rp = {(l, t): [] for l in LABELS for t in TARGETS}
rows = []
keys = {tuple(k.split(':')) for k in args.key.split(',') if ':' in k}
store = {}
rng = np.random.RandomState(0)

want = [s.strip() for s in args.sets.split(',') if s.strip()]
for ds_name, ds_path, resize in ec.TESTSETS:
    if ds_name not in want:
        continue
    if not ds_path or not os.path.isdir(ds_path):
        print(f'[bỏ qua] {ds_name}: không thấy thư mục'); continue
    data = ec.TestDataset(ds_path, transform=resize)
    print(f'=== {ds_name}: {len(data)} ảnh  ({ds_path})')
    for i in range(len(data)):
        image, gt, name = data[i]
        stem = os.path.splitext(name)[0]
        I_t, T_t = image.unsqueeze(0).to(dev).float(), gt.unsqueeze(0).to(dev).float()
        with torch.no_grad():
            R = gr_m(I_t)
            out, *_ = gt_m(I_t, R)
            Mhat = gr_m.last_loc
            lab_cur = loc_label(I_t, T_t)                                   # nhãn RLH hiện tại
            Rr = (I_t - estimate_a(I_t, T_t) * T_t).clamp(min=0)
            m = lowpass(Rr, 3.0).amax(dim=1, keepdim=True)
            lab_s03 = (m / 0.3).clamp(0, 1)
        I, T, Th = to_np(I_t), to_np(T_t), to_np(out.clamp(0, 1))
        Mh = to_np(Mhat)[..., 0]
        if Mh.shape != I.shape[:2]:
            Mh = cv2.resize(Mh, (I.shape[1], I.shape[0]))
        Lc, Ls = to_np(lab_cur)[..., 0], to_np(lab_s03)[..., 0]
        gI, gT, gTh = gradmag(I), gradmag(T), gradmag(Th)
        Lm = gblur((gI > gT + args.delta).astype(np.float32))              # MaxRF (làm mượt -> mật độ)
        D = gblur(np.abs(I - T).mean(2))
        tgt = {
            'A_heavy': D >= args.heavy,
            'B_grad': gblur(np.maximum(gTh - gT, 0)) > args.tau_g,
            'B_err': gblur(np.abs(Th - T).mean(2)) > args.tau_e,
        }
        lab_maps = {'cur': Lc, 's03': Ls, 'maxrf': Lm, 'Mhat': Mh}

        # -- (2) trùng khớp nhãn - đích
        n = D.size
        sel = rng.choice(n, min(args.px, n), replace=False)
        for t, tm in tgt.items():
            y = tm.ravel()[sel]
            for l, sc in lab_maps.items():
                pool[(l, t)][0].append(y); pool[(l, t)][1].append(sc.ravel()[sel])
                if tm.mean() >= 0.005:
                    rp[(l, t)].append(rprec(sc, tm))

        # -- (1) vùng heavy: lóa mịn hay có cấu trúc?
        h = tgt['A_heavy']
        sat = I.max(2) > 0.95
        def mio(x, m):
            return float(x[m].mean()) if m.any() else float('nan')
        row = {'dataset': ds_name, 'image': stem, 'frac_heavy': float(h.mean()),
               'I_in': mio(I.mean(2), h), 'I_out': mio(I.mean(2), ~h),
               'sat_in': mio(sat.astype(np.float32), h), 'sat_out': mio(sat.astype(np.float32), ~h),
               'gI_in': mio(gI, h), 'gI_out': mio(gI, ~h), 'gT_in': mio(gT, h), 'gT_out': mio(gT, ~h),
               'maxrf_in': mio(Lm, h), 'cur_in': mio(Lc, h), 's03_in': mio(Ls, h), 'Mhat_in': mio(Mh, h),
               'Mhat_out': mio(Mh, ~h),
               'resid_grad_in': mio(tgt['B_grad'].astype(np.float32), h),
               'psnr_base': float(10 * np.log10(1.0 / max(((Th - T) ** 2).mean(), 1e-10)))}
        rows.append(row)
        store[(ds_name, stem)] = (I, T, Th, h, Lc, Ls, Lm, Mh, tgt['B_grad'])
        if args.bands:
            gI_, gT_, gTh_ = I.mean(2), T.mean(2), Th.mean(2)
            lmaps = {'s03': Ls, 'maxrf': Lm, 'Mhat': Mh}
            for lvl in (1, 2):
                LLI, HI = haar(gI_); LLT, HT = haar(gT_); LLTh, HTh = haar(gTh_)
                lmaps = {k: down2(v) for k, v in lmaps.items()}
                bm = gblur((HI > HT + args.delta).astype(np.float32), 1.5)     # MaxRF THEO DẢI H
                tg = {f'LL{lvl}': gblur(np.abs(LLTh - LLT), 1.5) > args.tau_ll,
                      f'H{lvl}': gblur(np.abs(HTh - HT), 1.5) > args.tau_h}
                for bname, tm in tg.items():
                    sc_all = dict(lmaps); sc_all['band_mrf'] = bm
                    nb = tm.size; selb = rng.choice(nb, min(args.px // 4, nb), replace=False)
                    for l in BLABELS:
                        sc = sc_all[l]
                        bpool[(l, bname)][0].append(tm.ravel()[selb]); bpool[(l, bname)][1].append(sc.ravel()[selb])
                        if tm.mean() >= 0.005:
                            brp[(l, bname)].append(rprec(sc, tm))
                gI_, gT_, gTh_ = LLI, LLT, LLTh                                 # xuống mức sau
    print(f'   xong {ds_name}')

# ----------------------------------------------------------------------------- bảng (2)
lines = []
P = lambda s: (print(s), lines.append(s))
P('\n(2) NHÃN NÀO TRÙNG VỚI CHỖ v9g ĐANG SAI?')
P('    AP gộp điểm ảnh (tỉ lệ dương = mức ngẫu nhiên) | R-prec = trung bình theo ảnh có >= 0.5% đích')
for t in TARGETS:
    y_all = np.concatenate(pool[(LABELS[0], t)][0])
    P(f'\n  Đích {t}  (tỉ lệ điểm dương = {y_all.mean()*100:.2f}%, số ảnh tính R-prec = {len(rp[(LABELS[0], t)])})')
    for l in LABELS:
        y = np.concatenate(pool[(l, t)][0]); s = np.concatenate(pool[(l, t)][1])
        apv = average_precision_score(y, s) if 0 < y.sum() < y.size else float('nan')
        r = np.nanmean(rp[(l, t)]) if rp[(l, t)] else float('nan')
        P(f'    {l:6s}  AP = {apv:.3f}  (gấp {apv / max(y.mean(), 1e-9):5.1f} lần ngẫu nhiên)   R-prec = {r:.3f}')

if args.bands:
    P('\n(3) THEO DẢI HAAR: nhãn nào khớp với LỖI CỦA T̂ Ở TỪNG DẢI?')
    P('    LL = tần số thấp (độ sáng, màn mờ) | H = tần số cao (cạnh, vân) ; band_mrf = MaxRF tính TRÊN chính dải H')
    for b in BANDS:
        y_all = np.concatenate(bpool[(BLABELS[0], b)][0]) if bpool[(BLABELS[0], b)][0] else np.zeros(1)
        P(f'\n  Dải {b}  (tỉ lệ điểm lỗi = {y_all.mean()*100:.2f}%, số ảnh R-prec = {len(brp[(BLABELS[0], b)])})')
        for l in BLABELS:
            y = np.concatenate(bpool[(l, b)][0]); sc = np.concatenate(bpool[(l, b)][1])
            apv = average_precision_score(y, sc) if 0 < y.sum() < y.size else float('nan')
            r = np.nanmean(brp[(l, b)]) if brp[(l, b)] else float('nan')
            P(f'    {l:9s} AP = {apv:.3f}  (gấp {apv / max(y.mean(), 1e-9):5.1f} lần ngẫu nhiên)   R-prec = {r:.3f}')
    P('  -> Nếu s03 thắng ở LL còn maxrf/band_mrf thắng ở H: nên cho mỗi dải của BandSACM một bản đồ vị trí riêng.')

# ----------------------------------------------------------------------------- bảng (1)
import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out_dir, 'per_image.csv'), index=False)
H = df[df.frac_heavy >= 0.005]
P(f'\n(1) VÙNG HEAVY LÀ LOẠI GÌ?  ({len(H)} ảnh có vùng heavy >= 0.5%)  - trung bình trong vùng heavy | ngoài')
for a, b, txt in [('I_in', 'I_out', 'độ sáng I'), ('sat_in', 'sat_out', 'tỉ lệ cháy sáng (I>0.95)'),
                  ('gI_in', 'gI_out', 'gradient I'), ('gT_in', 'gT_out', 'gradient T'),
                  ('Mhat_in', 'Mhat_out', 'M̂ của RLH')]:
    P(f'    {txt:26s}: {H[a].mean():.3f} | {H[b].mean():.3f}')
P(f'    MaxRF trong vùng heavy (mật độ)   : {H.maxrf_in.mean():.3f}   <- thấp = vùng heavy ít cạnh (lóa mịn)')
P(f'    nhãn cur / s03 trong vùng heavy   : {H.cur_in.mean():.3f} / {H.s03_in.mean():.3f}')
P(f'    cạnh phản xạ còn sót trong T̂ (heavy): {H.resid_grad_in.mean():.3f}')
P('\n  Từng ảnh có vùng heavy lớn:')
cols = ['dataset', 'image', 'frac_heavy', 'I_in', 'sat_in', 'gI_in', 'gT_in', 'maxrf_in', 'cur_in', 's03_in', 'Mhat_in', 'resid_grad_in']
P(H.sort_values('frac_heavy', ascending=False)[cols].head(15).to_string(index=False, float_format=lambda x: f'{x:.3f}'))
open(os.path.join(args.out_dir, 'summary.txt'), 'w', encoding='utf-8').write('\n'.join(lines))

# ----------------------------------------------------------------------------- lưới ảnh
top = df.sort_values('frac_heavy', ascending=False).head(args.grid_top)
todo = list(dict.fromkeys([k for k in keys if k in store] + [(r.dataset, r.image) for r in top.itertuples()]))
for k in todo:
    I, T, Th, h, Lc, Ls, Lm, Mh, Bg = store[k]
    u8 = lambda x: (norm01(x) * 255).astype(np.uint8)
    r1 = [lab(u8(I), 'input'), lab(u8(T), 'T'), lab(u8(Th), 'T_hat v9g'),
          lab(cv2.cvtColor(u8(h.astype(np.float32)), cv2.COLOR_GRAY2BGR), 'heavy (dich A)'),
          lab(cv2.cvtColor(u8(Bg.astype(np.float32)), cv2.COLOR_GRAY2BGR), 'canh sot (dich B)')]
    r2 = [lab(color(Lc), 'nhan cur'), lab(color(Ls), 'nhan s03'), lab(color(Lm * 3), 'MaxRF x3'),
          lab(color(Mh), 'M_hat RLH'), lab(u8(np.abs(Th - T) * 3), '|T_hat-T| x3')]
    g = np.concatenate([np.concatenate(r1, 1), np.concatenate(r2, 1)], 0)
    cv2.imwrite(os.path.join(args.out_dir, 'grids', f'{k[0]}_{k[1]}.jpg'), g, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(f'\nLưới ảnh: {len(todo)} -> {os.path.join(args.out_dir, "grids")}')
print('Đã lưu summary.txt, per_image.csv')
