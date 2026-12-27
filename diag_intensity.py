# -*- coding: utf-8 -*-
"""
diag_intensity.py - Kiểm tra LỆCH CƯỜNG ĐỘ TOÀN ẢNH trước khi thiết kế khối sửa (không train).

Ba câu hỏi:
  [1] Nguyên nhân có phải do BatchNorm không lưu thống kê (= Instance Norm khi test, batch 1)
      xoá mất mức sáng / độ tương phản tuyệt đối không?
      1a. Hồi quy giữa các ảnh: mean(T̂) theo mean(T), std(T̂) theo std(T). Độ dốc < 1 rõ -> "kéo về trung bình".
      1b. Độ nhạy: đưa vào k·I (k = 0.8, 1.25) và ảnh đổi tương phản quanh trung bình (c = 0.8, 1.25).
          Lý tưởng (I = T + R nhân k thì T cũng nhân k): độ co giãn của mean(T̂) theo k ≈ 1,
          của std(T̂) theo c ≈ 1. Gần 0 -> mạng bỏ qua mức sáng tuyệt đối của đầu vào.
  [2] Trần theo LOẠI sửa (oracle, dùng T thật): 1 hệ số toàn ảnh / hệ số theo kênh / affine theo kênh /
      bản đồ hệ số mượt tần số thấp. Biết phần nào của khoảng cách psnr_affine là sửa được bằng cách đơn giản.
  [3] Sửa được bao nhiêu KHI KHÔNG BIẾT T: hồi quy từ đặc trưng của I, R̂, T̂ -> log hệ số theo kênh
      (và affine), đánh giá kiểu bỏ ra cả một tập (train trên 3 tập, đo trên tập còn lại) và 5-fold.
      Đây mới là con số quyết định có nên làm khối sửa cường độ không.

Dùng (thư mục gốc repo, cạnh eval_compare.py):
  python diag_intensity.py --ckpt v9=<v9 có g epoch_006.pth> [--ckpt pretrain=<pretrain.pth>] --out_dir ./diag_int

Kết quả: intensity_per_image.csv, intensity_report.txt (cũng in ra màn hình).
PSNR tính đúng như eval_compare (index.quality_assess: PSNR từng kênh rồi lấy trung bình, ảnh uint8).
"""
import os
import sys
import csv
import argparse

import cv2
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument('--ckpt', action='append', default=[], help='tên=đường_dẫn (lặp lại được)')
p.add_argument('--out_dir', default='./diag_int')
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--sets', default='real20,sir_wild,sir_solid,sir_postcard')
p.add_argument('--sens_per_set', default=40, type=int, help='số ảnh mỗi tập cho phép thử độ nhạy [1b] (0 = bỏ)')
p.add_argument('--lf_frac', default=0.125, type=float, help='σ của bản đồ tần số thấp = lf_frac × cạnh ngắn')
p.add_argument('--ridge', default=1.0, type=float)
args = p.parse_args()

_argv = sys.argv
sys.argv = [_argv[0], '--search_root', args.search_root]
import eval_compare as EC                      # noqa: E402
sys.argv = _argv
from utils import index                        # noqa: E402

device = EC.device
LOG = []


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    LOG.append(s)


def psnr_u8(out_f, gt_u8):
    """out_f: float 0..255 (H,W,3) -> uint8 như tensor2im (cắt rồi làm tròn xuống) -> PSNR theo eval."""
    o = np.clip(out_f, 0, 255).astype(np.uint8)
    return float(index.quality_assess(o, gt_u8)[1])


def run(gt_m, gr_m, x):
    with torch.no_grad():
        R = gr_m(x)
        out, *_ = gt_m(x, R)
    return out, R


def to_np(t):
    return np.clip(t[0].permute(1, 2, 0).float().cpu().numpy(), 0, 1)


# ----------------------------------------------------------------------------- đặc trưng không dùng T
def feats(I, Rh, Th):
    """I, R̂, T̂: float 0..1 (H,W,3). Trả về vector đặc trưng (đều tính được lúc test)."""
    f = []
    names = []

    def add(n, v):
        names.append(n)
        f.append(float(v))

    for tag, X in (('I', I), ('R', Rh), ('T', Th)):
        m = X.mean((0, 1)); s = X.std((0, 1))
        for c in range(3):
            add(f'{tag}_m{c}', m[c]); add(f'{tag}_s{c}', s[c])
        L = X.mean(2)
        for q in (5, 50, 95):
            add(f'{tag}_p{q}', np.percentile(L, q))
        mx, mn = X.max(2), X.min(2)
        add(f'{tag}_sat', ((mx - mn) / (mx + 1e-3)).mean())
    D = np.clip(I - Rh, 0, 1)
    for c in range(3):
        add(f'D_m{c}', D[..., c].mean())
        add(f'TD_ratio{c}', Th[..., c].mean() / (D[..., c].mean() + 1e-3))
        add(f'TI_ratio{c}', Th[..., c].mean() / (I[..., c].mean() + 1e-3))
        add(f'TI_sratio{c}', Th[..., c].std() / (I[..., c].std() + 1e-3))
    add('I_sat_frac', (I.max(2) > 0.95).mean())
    add('I_dark_frac', (I.max(2) < 0.05).mean())
    add('dark_channel', cv2.erode(I.min(2), np.ones((15, 15), np.uint8)).mean())
    return np.array(f), names


# ----------------------------------------------------------------------------- oracle (dùng T)
def oracle_scale(Th, T, per_channel):
    """Hệ số s cực tiểu ||s·T̂ - T||² (toàn ảnh hoặc theo kênh)."""
    if per_channel:
        return (Th * T).sum((0, 1)) / np.maximum((Th * Th).sum((0, 1)), 1e-8)
    s = (Th * T).sum() / max((Th * Th).sum(), 1e-8)
    return np.array([s, s, s])


def oracle_affine(Th, T):
    a = np.empty(3); b = np.empty(3)
    for c in range(3):
        A = np.stack([Th[..., c].ravel(), np.ones(Th[..., c].size)], 1)
        (a[c], b[c]), *_ = np.linalg.lstsq(A, T[..., c].ravel(), rcond=None)
    return a, b


def oracle_lowfreq(Th, T, frac):
    sig = max(2.0, frac * min(Th.shape[:2]))
    g = cv2.GaussianBlur(T, (0, 0), sig) / np.maximum(cv2.GaussianBlur(Th, (0, 0), sig), 1e-3)
    return np.clip(g, 0.25, 4.0)


# ----------------------------------------------------------------------------- hồi quy ridge (numpy)
def ridge_fit(X, Y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    ym = Y.mean(0)
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ W + ym


def main():
    os.makedirs(args.out_dir, exist_ok=True)
    models = {}
    for item in args.ckpt:
        name, path = item.split('=', 1)
        models[name] = EC.load_models(path)
    assert models, 'Cần ít nhất một --ckpt tên=đường_dẫn'
    want = [s.strip() for s in args.sets.split(',') if s.strip()]

    store = {m: [] for m in models}       # (ds, name, T̂ float, T u8, feat, oracle log s theo kênh, a, b)
    rows = []
    sens = {m: [] for m in models}
    fnames = None
    for ds_name, ds_path, resize in EC.TESTSETS:
        if ds_name not in want:
            continue
        if not ds_path or not os.path.isdir(ds_path):
            say(f'[BỎ QUA] không thấy {ds_name}')
            continue
        ds = EC.TestDataset(ds_path, resize)
        say(f'=== {ds_name}: {len(ds)} ảnh')
        for i in range(len(ds)):
            image, tgt, name = ds[i]
            name = os.path.splitext(name)[0]
            x = image[None].to(device)
            gt_u8 = index.tensor2im(tgt[None])
            I = to_np(x)
            T = gt_u8.astype(np.float64) / 255.0
            for mname, (gt_m, gr_m) in models.items():
                out, R = run(gt_m, gr_m, x)
                Th = to_np(out).astype(np.float64)
                Rh = to_np(R).astype(np.float64)
                f, fnames = feats(I, Rh, Th)
                s1 = oracle_scale(Th, T, False)
                s3 = oracle_scale(Th, T, True)
                a, b = oracle_affine(Th, T)
                lf = oracle_lowfreq(Th, T, args.lf_frac)
                row = {'dataset': ds_name, 'image': name, 'model': mname,
                       'psnr': psnr_u8(Th * 255, gt_u8),
                       'psnr_s1': psnr_u8(Th * s1 * 255, gt_u8),
                       'psnr_s3': psnr_u8(Th * s3 * 255, gt_u8),
                       'psnr_aff': psnr_u8((Th * a + b) * 255, gt_u8),
                       'psnr_lf': psnr_u8(Th * lf * 255, gt_u8),
                       'mean_T': T.mean(), 'mean_Th': Th.mean(), 'mean_I': I.mean(),
                       'std_T': T.std(), 'std_Th': Th.std(), 'std_I': I.std(),
                       's1': s1[0], 's3_0': s3[0], 's3_1': s3[1], 's3_2': s3[2],
                       'a0': a[0], 'a1': a[1], 'a2': a[2], 'b0': b[0], 'b1': b[1], 'b2': b[2]}
                rows.append(row)
                store[mname].append((ds_name, name, (Th * 255).astype(np.float32), gt_u8, f,
                                     np.log(np.clip(s3, 0.2, 5.0)), a, b))
                # [1b] độ nhạy
                if args.sens_per_set and i < args.sens_per_set:
                    r = {'dataset': ds_name, 'mT': Th.mean(), 'sT': Th.std()}
                    m0 = x.mean(dim=(2, 3), keepdim=True)
                    for tag, xx in (('k0.8', x * 0.8), ('k1.25', torch.clamp(x * 1.25, 0, 1)),
                                    ('c0.8', torch.clamp(m0 + 0.8 * (x - m0), 0, 1)),
                                    ('c1.25', torch.clamp(m0 + 1.25 * (x - m0), 0, 1))):
                        o2, _ = run(gt_m, gr_m, xx)
                        O2 = to_np(o2)
                        r['mT_' + tag], r['sT_' + tag] = O2.mean(), O2.std()
                        r['mI_' + tag], r['sI_' + tag] = float(xx.mean()), float(xx.std())
                    r['mI'], r['sI'] = float(x.mean()), float(x.std())
                    sens[mname].append(r)
            if (i + 1) % 50 == 0:
                print(f'    {i + 1}/{len(ds)}')

    keys = list(rows[0].keys())
    with open(os.path.join(args.out_dir, 'intensity_per_image.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    sets = [s for s in want if any(r['dataset'] == s for r in rows)]
    for mname in models:
        R_ = [r for r in rows if r['model'] == mname]
        say(f'\n################ MODEL {mname} ({len(R_)} ảnh) ################')

        # ---------------- [1a]
        say('\n[1a] Kéo về trung bình? Hồi quy giữa các ảnh (độ dốc lý tưởng = 1)')
        say(f'{"tập":14s} {"dốc mean(T̂)~mean(T)":>22s} {"dốc std(T̂)~std(T)":>20s} {"corr mean":>10s} {"corr std":>9s}')
        for ds in sets + ['ALL']:
            S = [r for r in R_ if ds == 'ALL' or r['dataset'] == ds]
            mt = np.array([r['mean_T'] for r in S]); mh = np.array([r['mean_Th'] for r in S])
            st = np.array([r['std_T'] for r in S]); sh = np.array([r['std_Th'] for r in S])
            say(f'{ds:14s} {np.polyfit(mt, mh, 1)[0]:22.3f} {np.polyfit(st, sh, 1)[0]:20.3f} '
                f'{np.corrcoef(mt, mh)[0, 1]:10.3f} {np.corrcoef(st, sh)[0, 1]:9.3f}')

        # ---------------- [1b]
        if sens[mname]:
            say('\n[1b] Độ co giãn khi đổi đầu vào (lý tưởng ≈ 1; ≈ 0 = mạng bỏ qua mức tuyệt đối)')
            say(f'{"tập":14s} {"mean theo k":>12s} {"std theo k":>11s} {"std theo c":>11s}')
            for ds in sets + ['ALL']:
                S = [r for r in sens[mname] if ds == 'ALL' or r['dataset'] == ds]
                if not S:
                    continue

                def el(key, ikey, a_, b_):
                    v = [np.log(r[f'{key}_{b_}'] / r[f'{key}_{a_}']) / max(np.log(r[f'{ikey}_{b_}'] / r[f'{ikey}_{a_}']), 1e-6)
                         for r in S]
                    return float(np.median(v))
                say(f'{ds:14s} {el("mT", "mI", "k0.8", "k1.25"):12.3f} {el("sT", "sI", "k0.8", "k1.25"):11.3f} '
                    f'{el("sT", "sI", "c0.8", "c1.25"):11.3f}')
            say('   (mean/std theo k: đầu vào nhân k; std theo c: đổi tương phản quanh trung bình. '
                'Đầu vào bị cắt ở 1 nên tỉ lệ thực đo trên ảnh đã cắt.)')

        # ---------------- [2]
        say('\n[2] Trần theo loại sửa (ORACLE, dùng T thật): ΔPSNR so với gốc')
        say(f'{"tập":14s} {"n":>4s} {"PSNR":>7s} {"1 hệ số":>8s} {"3 hệ số":>8s} {"affine":>8s} {"tần số thấp":>11s}')
        for ds in sets + ['ALL']:
            S = [r for r in R_ if ds == 'ALL' or r['dataset'] == ds]
            b0 = np.mean([r['psnr'] for r in S])
            say(f'{ds:14s} {len(S):4d} {b0:7.3f} ' + ' '.join(
                f'{np.mean([r[k] - r["psnr"] for r in S]):+8.3f}' for k in ('psnr_s1', 'psnr_s3', 'psnr_aff')) +
                f' {np.mean([r["psnr_lf"] - r["psnr"] for r in S]):+11.3f}')
        s1 = np.array([r['s1'] for r in R_])
        say(f'   hệ số toàn ảnh s*: trung vị {np.median(s1):.3f}, p10 {np.percentile(s1, 10):.3f}, '
            f'p90 {np.percentile(s1, 90):.3f}, tỉ lệ cần làm sáng (>1.03) {np.mean(s1 > 1.03):.0%}, '
            f'làm tối (<0.97) {np.mean(s1 < 0.97):.0%}')

        # ---------------- [3]
        st_ = store[mname]
        X = np.stack([s[4] for s in st_]); Y = np.stack([s[5] for s in st_])
        YA = np.stack([np.concatenate([np.log(np.clip(s[6], 0.2, 5)), s[7]]) for s in st_])
        dsl = np.array([s[0] for s in st_])

        def apply_eval(idx, pred_s=None, pred_ab=None):
            out = []
            for j, k in enumerate(idx):
                Th, gu8 = st_[k][2], st_[k][3]
                if pred_ab is not None:
                    a = np.exp(pred_ab[j, :3]); b = pred_ab[j, 3:] * 255
                    out.append(psnr_u8(Th * a + b, gu8))
                else:
                    out.append(psnr_u8(Th * np.exp(pred_s[j]), gu8))
            return np.array(out)

        base = np.array([psnr_u8(s[2], s[3]) for s in st_])
        say('\n[3] Sửa KHÔNG dùng T (hồi quy ridge từ đặc trưng của I, R̂, T̂): ΔPSNR so với gốc')
        say('    LODO = train trên các tập khác, đo trên tập này;  5-fold = trộn tất cả, chia 5 phần')
        say(f'{"tập":14s} {"LODO 3 hệ số":>13s} {"LODO affine":>12s} {"hằng (trung vị)":>16s} {"ORACLE 3 hệ số":>15s}')
        allr = {'s': [], 'a': [], 'c': [], 'o': []}
        for ds in sets:
            te = np.where(dsl == ds)[0]; tr = np.where(dsl != ds)[0]
            if len(tr) < 20:
                continue
            ps = ridge_fit(X[tr], Y[tr], args.ridge)(X[te])
            pa = ridge_fit(X[tr], YA[tr], args.ridge)(X[te])
            pc = np.repeat(np.median(Y[tr], 0)[None], len(te), 0)
            ds_s = apply_eval(te, pred_s=ps) - base[te]
            ds_a = apply_eval(te, pred_ab=pa) - base[te]
            ds_c = apply_eval(te, pred_s=pc) - base[te]
            ds_o = apply_eval(te, pred_s=Y[te]) - base[te]
            for k_, v_ in zip('saco', (ds_s, ds_a, ds_c, ds_o)):
                allr[k_].append(v_)
            say(f'{ds:14s} {ds_s.mean():+13.3f} {ds_a.mean():+12.3f} {ds_c.mean():+16.3f} {ds_o.mean():+15.3f}'
                f'   (ảnh tốt lên: {np.mean(ds_s > 0):.0%})')
        if allr['s']:
            say(f'{"ALL (LODO)":14s} ' + ' '.join(f'{np.concatenate(allr[k]).mean():+{w_}.3f}' for k, w_ in
                                                (('s', 13), ('a', 12), ('c', 16), ('o', 15))))
        # 5-fold
        rng = np.random.RandomState(0)
        perm = rng.permutation(len(st_)); folds = np.array_split(perm, 5)
        d5s, d5a = np.zeros(len(st_)), np.zeros(len(st_))
        for fo in folds:
            tr = np.setdiff1d(perm, fo)
            d5s[fo] = apply_eval(fo, pred_s=ridge_fit(X[tr], Y[tr], args.ridge)(X[fo])) - base[fo]
            d5a[fo] = apply_eval(fo, pred_ab=ridge_fit(X[tr], YA[tr], args.ridge)(X[fo])) - base[fo]
        say(f'{"ALL (5-fold)":14s} {d5s.mean():+13.3f} {d5a.mean():+12.3f}')
        for ds in sets:
            mk = dsl == ds
            say(f'   5-fold {ds:13s} 3 hệ số {d5s[mk].mean():+.3f}   affine {d5a[mk].mean():+.3f}')
        # tương quan dự đoán vs oracle (log s, trung bình 3 kênh)
        pr = np.zeros_like(Y)
        for fo in folds:
            tr = np.setdiff1d(perm, fo)
            pr[fo] = ridge_fit(X[tr], Y[tr], args.ridge)(X[fo])
        say(f'   corr(log s dự đoán, log s* oracle) 5-fold: {np.corrcoef(pr.mean(1), Y.mean(1))[0, 1]:+.3f}; '
            f'R² = {1 - ((pr - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum():+.3f}')
        # đặc trưng tương quan mạnh nhất với log s*
        cc = [(fnames[j], np.corrcoef(X[:, j], Y.mean(1))[0, 1]) for j in range(X.shape[1]) if X[:, j].std() > 0]
        cc.sort(key=lambda t: -abs(t[1]))
        say('   đặc trưng tương quan mạnh nhất với log s*: ' + ', '.join(f'{n} {c:+.2f}' for n, c in cc[:8]))

    say('\nĐỌC KẾT QUẢ:')
    say(' [1a] dốc < ~0.7 và [1b] co giãn mean theo k < ~0.5  -> xác nhận BN/IN xoá mức sáng -> khối tiêm lại thống kê có cơ sở.')
    say(' [2]  nếu "3 hệ số" đã gần "affine" -> chỉ cần sửa độ sáng theo kênh; nếu "tần số thấp" >> affine -> lệch thay đổi theo vùng.')
    say(' [3]  LODO 3 hệ số > ~+0.3 dB -> đáng làm khối sửa cường độ; ≈ 0 hoặc âm -> lệch không đoán được từ ảnh, dừng hướng này.')
    with open(os.path.join(args.out_dir, 'intensity_report.txt'), 'w') as fh:
        fh.write('\n'.join(LOG) + '\n')
    print('\nĐã lưu', args.out_dir)


if __name__ == '__main__':
    main()
