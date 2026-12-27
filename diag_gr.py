# -*- coding: utf-8 -*-
"""
diag_gr.py - Chẩn đoán Stage 1 (G_R) của RAGNet. KHÔNG train, chỉ suy luận.

3 phép kiểm tra:
  (1) KÍNH LÀM TỐI T?   Ước lượng độ truyền qua â (từng ảnh, từng kênh) trên cặp ảnh thật:
        I = a·T + R, R >= 0  =>  a <= I/T ở mọi pixel.
        - a_p5   : phân vị 5% của I_lp / T_lp (biên dưới, bền với nhiễu)
        - a_rlow : trung vị I_lp / T_lp ở 30% pixel có R̂ thấp nhất (nơi gần như không có phản xạ)
        - neg    : tỉ lệ pixel có I − T < −0.02 (nếu a = 1 thì gần như không có)
      -> a rõ ràng < 1 (≈ 0.85–0.9) và neg lớn  => nhãn I − T bị kéo thấp, cần nhãn I − â·T.

  (2) R̂ THIẾU BIÊN ĐỘ Ở ĐÂU?  Tỉ lệ biên độ trong vùng mạnh:
        ratio = Σ lowpass(R̂) / Σ lowpass(nhãn)   (vùng mạnh = lowpass(nhãn) > --strong_thr)
      với các nhãn: gt_r (chỉ synthetic), I − T, I − â·T.
      -> synthetic ≈ 1 nhưng ảnh thật << 1  => lệch miền dữ liệu (không phải thiếu năng lực G_R).
      Kèm: cường độ trung bình của nhãn trong vùng mạnh và tỉ lệ vùng mạnh, để so độ "mạnh"
      của phản xạ synthetic (từng syn_mode) với phản xạ thật.

  (3) BN CÓ XOÁ CƯỜNG ĐỘ?  Đưa k·I vào G_R với k ∈ --scales, đo mean R̂ (toàn ảnh và vùng mạnh).
        resp(k) = mean R̂(k·I) / mean R̂(I)
      -> nếu R̂ tỉ lệ với ảnh vào thì resp(k) ≈ k; nếu resp(k) ≈ 1 với mọi k thì G_R
         KHÔNG nhạy với cường độ tuyệt đối (BN kiểu InstanceNorm xoá mất) => FiLM ở G_R đáng làm.
         Hệ số độ nhạy s = độ dốc log(resp) theo log(k): s ≈ 1 nhạy đủ, s ≈ 0 không nhạy.

Đặt cùng thư mục với train.py, chạy (Kaggle):
  python diag_gr.py --ckpt v2=./checkpoint/epoch_006.pth --ckpt pretrain=<pretrain.pth> --out_dir ./diag_gr
"""
import os
import csv
import glob
import random
import argparse
import warnings
from collections import defaultdict
warnings.filterwarnings('ignore', category=RuntimeWarning)

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

from models.GR import GR_Model
from models.encoder_build import encoder
try:                                                  # [v4] (bộ code cũ có thể chưa có)
    from models.semantic_prior import detect_backbone
except Exception:
    detect_backbone = lambda st: None
try:                                                  # [v6]
    from models.rrm import detect_rrm
except Exception:
    detect_rrm = lambda st: False
try:                                                  # [v8]
    from models.rlh import detect_rlh, loc_label, loc_iou
except Exception:
    detect_rlh = lambda st: False; loc_label = None
import inspect

parser = argparse.ArgumentParser('Chẩn đoán G_R (Stage 1)')
parser.add_argument('--ckpt', action='append', default=[], help='tên=đường_dẫn, lặp lại nhiều lần')
parser.add_argument('--search_root', default='/kaggle/input')
parser.add_argument('--real_dir', default='', help='Thư mục ảnh thật dùng để train (blended/, transmission_layer/)')
parser.add_argument('--syn_dir', default='', help='Thư mục synthetic (transmission_layer/, reflection_layer/)')
parser.add_argument('--syn_modes', default='original,phys', help='Các syn_mode cần đo (tạo bằng data.dataset.MyDataset)')
parser.add_argument('--n_syn', default=150, type=int, help='Số mẫu synthetic mỗi syn_mode')
parser.add_argument('--use_testsets', default=1, type=int, help='1 = đo thêm Real20 + SIR² (chỉ suy luận)')
parser.add_argument('--max_side', default=512, type=int, help='Thu nhỏ ảnh thật để cạnh ngắn <= giá trị này (tiết kiệm thời gian)')
parser.add_argument('--strong_thr', default=0.1, type=float, help='Ngưỡng vùng mạnh trên lowpass(nhãn), thang 0..1')
parser.add_argument('--sigma', default=3.0, type=float, help='Sigma Gaussian của lowpass')
parser.add_argument('--scales', default='0.5,0.75,1.0,1.25', help='Các hệ số k cho phép kiểm tra (3)')
parser.add_argument('--out_dir', default='./diag_gr')
parser.add_argument('--seed', default=0, type=int)
args = parser.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
to_tensor = transforms.ToTensor()
SCALES = sorted(set([float(s) for s in args.scales.split(',')] + [1.0]))


# ----------------------------------------------------------------------------- tìm dữ liệu
def find_dir(name, parent_hint=None, need=('blended', 'transmission_layer'), max_files=None):
    for root, dirs, _ in os.walk(args.search_root):
        base = os.path.basename(root.rstrip('/'))
        if base == name and (parent_hint is None or parent_hint in root) and all(n in dirs for n in need):
            if max_files is None or len(os.listdir(os.path.join(root, need[0]))) <= max_files:
                return root
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


def find_real_train():
    # giống notebook: thư mục real/blended có < 200 ảnh (88 cặp sạch)
    for p in glob.glob(os.path.join(args.search_root, '**', 'real', 'blended'), recursive=True):
        if len(os.listdir(p)) < 200:
            return os.path.dirname(p)
    return ''


REAL_DIR = args.real_dir or find_real_train()
SYN_DIR = args.syn_dir or find_dir('synthetic', need=('transmission_layer', 'reflection_layer'))
TESTSETS = []
if args.use_testsets:
    TESTSETS = [('real20', find_dir('real20'), True),
                ('sir_wild', find_dir('withgt', 'WildSceneDataset') or find_dir('WildSceneDataset'), False),
                ('sir_solid', find_dir('SolidObjectDataset'), False),
                ('sir_postcard', find_dir('PostcardDataset'), False)]
print('REAL_DIR =', REAL_DIR or '(không thấy)')
print('SYN_DIR  =', SYN_DIR or '(không thấy)')


# ----------------------------------------------------------------------------- model
def read_ckpt(p):
    ck = torch.load(p, map_location='cpu', weights_only=False)
    if 'GR_state' not in ck and 'state_dict_R' in ck:
        ck = {'GR_state': ck['state_dict_R']}
    return ck


def build_gr(p):
    st = read_ckpt(p)['GR_state']
    use_tb = any(k.startswith('tb') for k in st)
    tb_blocks = len({k.split('.')[2] for k in st if k.startswith('tb4.blocks.')}) if use_tb else 1
    bb = detect_backbone(st)
    kw = dict(use_tb=use_tb, tb_blocks=tb_blocks, use_prior=bb is not None, prior_backbone=bb or 'maxvit',
              prior_pretrained=False, use_rrm=detect_rrm(st), use_rlh=detect_rlh(st))
    ok = inspect.signature(GR_Model.__init__).parameters
    kw = {k: v for k, v in kw.items() if k in ok}      # chỉ truyền tham số mà GR_Model của bộ code này có
    gr = GR_Model(encoder(), **kw).to(device)
    gr.load_state_dict(st, strict=True)
    gr.eval()
    print(f'Loaded G_R from {p} (tb={use_tb}, prior={bb}, rrm={detect_rrm(st)})')
    return gr


# ----------------------------------------------------------------------------- tiện ích
def lowpass(x):
    """x: HxWxC float -> Gaussian blur từng kênh."""
    return cv2.GaussianBlur(x, (0, 0), args.sigma)


def resize_short(img, short):
    h, w = img.shape[:2]
    s = short / min(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def load_real_pair(path, name, real20_protocol=False):
    b = cv2.imread(os.path.join(path, 'blended', name))
    t = cv2.imread(os.path.join(path, 'transmission_layer', name))
    if b is None or t is None or b.shape != t.shape:
        return None, None
    b = np.float32(b) / 255.0
    t = np.float32(t) / 255.0
    if real20_protocol:                       # cạnh ngắn 300 px như test.py
        h, w = t.shape[:2]
        if h >= w:
            nw, nh = 300, round(300 / w * h)
        else:
            nh, nw = 300, round(300 / h * w)
        b = cv2.resize(b, (nw, nh), interpolation=cv2.INTER_CUBIC)
        t = cv2.resize(t, (nw, nh), interpolation=cv2.INTER_CUBIC)
    else:
        b, t = resize_short(b, args.max_side), resize_short(t, args.max_side)
    return np.clip(b, 0, 1), np.clip(t, 0, 1)


@torch.no_grad()
def run_gr(gr, img_np):
    x = to_tensor(img_np).unsqueeze(0).to(device)
    return gr(x)[0].permute(1, 2, 0).float().cpu().numpy()


def estimate_a(I, T, R_hat):
    """Độ truyền qua â theo kênh. Trả về (a_p5[3], a_rlow[3], neg_frac)."""
    Il, Tl = lowpass(I), lowpass(T)
    valid = Tl > 0.05
    ratio = np.where(valid, Il / np.maximum(Tl, 1e-6), np.nan)
    a_p5 = np.array([np.nanpercentile(ratio[..., c], 5) for c in range(3)])
    rg = lowpass(R_hat).mean(2)
    thr = np.nanpercentile(rg[valid.all(2)], 30) if valid.all(2).any() else np.inf
    low = (rg <= thr) & valid.all(2)
    a_rlow = np.array([np.nanmedian(ratio[..., c][low]) if low.any() else np.nan for c in range(3)])
    neg = float(((I - T).mean(2) < -0.02).mean())
    return a_p5, a_rlow, neg


def amp_stats(R_hat, label):
    """Tỉ lệ biên độ trong vùng mạnh + cường độ nhãn ở vùng mạnh + tỉ lệ vùng mạnh."""
    Rl, Ll = lowpass(R_hat), lowpass(np.clip(label, 0, 1))
    strong = Ll.mean(2) > args.strong_thr
    if strong.sum() < 50:
        return np.nan, np.nan, float(strong.mean()), np.nan
    ratio = float(Rl[strong].sum() / max(Ll[strong].sum(), 1e-6))
    weak = ~strong
    far_excess = float(Rl[weak].mean() - Ll[weak].mean()) if weak.any() else np.nan   # R̂ dư ở vùng yếu?
    return ratio, float(Ll[strong].mean()), float(strong.mean()), far_excess


@torch.no_grad()
def brightness_resp(gr, I, label):
    Ll = lowpass(np.clip(label, 0, 1)).mean(2)
    strong = Ll > args.strong_thr
    out = {}
    base_all = base_s = None
    for k in sorted(SCALES, key=lambda v: abs(v - 1.0)):          # chạy k = 1 trước
        R = run_gr(gr, np.clip(I * k, 0, 1))
        m_all = float(R.mean())
        m_s = float(R.mean(2)[strong].mean()) if strong.sum() >= 50 else np.nan
        if k == 1.0:
            base_all, base_s = m_all, m_s
        out[k] = (m_all, m_s)
    resp = {k: (v[0] / max(base_all, 1e-6), v[1] / max(base_s, 1e-6) if base_s else np.nan) for k, v in out.items()}
    ks = np.array([k for k in resp if k != 1.0])
    ra = np.array([resp[k][0] for k in ks])
    slope = float(np.polyfit(np.log(ks), np.log(np.maximum(ra, 1e-6)), 1)[0]) if len(ks) >= 1 else np.nan
    return resp, slope


def to_hwc(x):
    x = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    if x.ndim == 4:
        x = x[0]
    if x.shape[0] == 3 and x.shape[-1] != 3:
        x = x.transpose(1, 2, 0)
    x = x.astype(np.float32)
    return x / 255.0 if x.max() > 1.5 else x


# ----------------------------------------------------------------------------- chạy
models = {}
for item in args.ckpt:
    name, path = item.split('=', 1)
    models[name] = build_gr(path)
if not models:
    raise SystemExit('Cần ít nhất một --ckpt tên=đường_dẫn')

rows = []


def add_row(domain, img_name, mname, I, T, R_hat, gt_r=None, do_bright=True, gr=None):
    loc = getattr(gr, 'last_loc', None) if getattr(gr, 'use_rlh', False) else None   # [v8] M̂ của lần chạy gr(I) vừa rồi
    a_p5, a_rlow, neg = estimate_a(I, T, R_hat)
    a_use = np.clip(np.nan_to_num(a_p5, nan=1.0), 0.5, 1.0)
    r = {'domain': domain, 'image': img_name, 'model': mname,
         'a_p5_B': a_p5[0], 'a_p5_G': a_p5[1], 'a_p5_R': a_p5[2], 'a_p5': float(np.nanmean(a_p5)),
         'a_rlow': float(np.nanmean(a_rlow)), 'neg_frac': neg,
         'Rhat_mean': float(R_hat.mean())}
    for tag, lab in (('IminusT', I - T), ('IminusaT', I - a_use[None, None, :] * T)) + \
                    ((('gtR', gt_r),) if gt_r is not None else ()):
        ratio, lab_int, frac, excess = amp_stats(R_hat, lab)
        r[f'ratio_{tag}'] = ratio
        r[f'labint_{tag}'] = lab_int
        r[f'frac_{tag}'] = frac
        r[f'excess_{tag}'] = excess
    if loc_label is not None:                                   # [v8] nhãn vị trí + độ khớp của M̂
        tI = to_tensor(np.ascontiguousarray(I)).float().unsqueeze(0).to(device)
        tT = to_tensor(np.ascontiguousarray(T)).float().unsqueeze(0).to(device)
        tR = to_tensor(np.ascontiguousarray(gt_r)).float().unsqueeze(0).to(device) if gt_r is not None else None
        lbl = loc_label(tI, tT, tR)
        r['loc_label_frac'] = float((lbl > 0.5).float().mean())
        if loc is not None and loc.shape[-2:] == lbl.shape[-2:]:
            r['loc_iou'] = loc_iou(loc, lbl)
            r['loc_mean'] = float(loc.mean())
            r['loc_in_label'] = float(loc[lbl > 0.5].mean()) if (lbl > 0.5).any() else np.nan
            r['loc_out_label'] = float(loc[lbl <= 0.5].mean()) if (lbl <= 0.5).any() else np.nan
    if do_bright and gr is not None:
        lab = gt_r if gt_r is not None else I - a_use[None, None, :] * T
        resp, slope = brightness_resp(gr, I, lab)
        for k, (va, vs) in resp.items():
            if k != 1.0:
                r[f'resp_all_k{k:g}'] = va
                r[f'resp_strong_k{k:g}'] = vs
        r['bright_slope'] = slope
    rows.append(r)


# (a) ảnh thật dùng để train (88 cặp) - quan trọng nhất cho phép kiểm tra (1)
if REAL_DIR:
    names = sorted(os.listdir(os.path.join(REAL_DIR, 'blended')))
    print(f'=== real_train: {len(names)} ảnh')
    for nm in names:
        I, T = load_real_pair(REAL_DIR, nm)
        if I is None:
            continue
        for mname, gr in models.items():
            add_row('real_train', os.path.splitext(nm)[0], mname, I, T, run_gr(gr, I), gr=gr)

# (b) tập test (chỉ suy luận, không dùng để chọn mô hình)
for ds, path, r20 in TESTSETS:
    if not path:
        print(f'[BỎ QUA] không thấy {ds}')
        continue
    names = sorted(os.listdir(os.path.join(path, 'blended')))
    print(f'=== {ds}: {len(names)} ảnh')
    for nm in names:
        I, T = load_real_pair(path, nm, real20_protocol=r20)
        if I is None:
            continue
        for mname, gr in models.items():
            add_row(ds, os.path.splitext(nm)[0], mname, I, T, run_gr(gr, I), gr=gr)

# (c) synthetic theo từng syn_mode (tạo bằng đúng MyDataset của code train)
if SYN_DIR and args.n_syn > 0:
    try:
        from data.dataset import MyDataset
        t_dir, r_dir = os.path.join(SYN_DIR, 'transmission_layer'), os.path.join(SYN_DIR, 'reflection_layer')
        common = sorted(set(os.listdir(t_dir)) & set(os.listdir(r_dir)))
        pick_t = random.sample(common, min(args.n_syn, len(common)))
        pick_r = random.sample(common, min(args.n_syn, len(common)))
        T_list = [cv2.imread(os.path.join(t_dir, f)) for f in pick_t]
        R_list = [cv2.imread(os.path.join(r_dir, f)) for f in pick_r]
        for mode in [m.strip() for m in args.syn_modes.split(',') if m.strip()]:
            try:
                ds = MyDataset([None] * len(T_list), T_list, R_list, is_ref_syn=True, syn_mode=mode)
            except Exception as e:
                print(f'[BỎ QUA syn_mode={mode}] {e}')
                continue
            print(f'=== synthetic ({mode}): {len(ds)} mẫu')
            random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
            for i in range(len(ds)):
                item = ds[i]
                I, T, Rg = (to_hwc(item[j]) for j in range(3))
                for mname, gr in models.items():
                    add_row(f'syn_{mode}', str(i), mname, I, T, run_gr(gr, I), gt_r=Rg, gr=gr)
    except Exception as e:
        print('[BỎ QUA synthetic]', e)

# ----------------------------------------------------------------------------- lưu + tóm tắt
os.makedirs(args.out_dir, exist_ok=True)
keys = []
for r in rows:
    keys += [k for k in r if k not in keys]
with open(os.path.join(args.out_dir, 'diag_gr_per_image.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

g = defaultdict(list)
for r in rows:
    g[(r['domain'], r['model'])].append(r)
    if r['domain'].startswith('sir_'):
        g[('SIR2', r['model'])].append(r)


def m(rs, k):
    return float(np.nanmean([x.get(k, np.nan) for x in rs]))


order = lambda d: (0 if d.startswith('syn') else 1 if d == 'real_train' else 2, d)
print('\n' + '=' * 112)
print('(1) ĐỘ TRUYỀN QUA â  (≈1: không có hiệu ứng kính; ≈0.85-0.9: kính làm tối T)')
print(f"{'domain':<16}{'model':<10}{'n':>4}{'a_p5':>8}{'a_rlow':>8}{'neg_frac':>10}")
for (d, mo), rs in sorted(g.items(), key=lambda x: (order(x[0][0]), x[0][1])):
    print(f"{d:<16}{mo:<10}{len(rs):>4}{m(rs, 'a_p5'):>8.3f}{m(rs, 'a_rlow'):>8.3f}{m(rs, 'neg_frac'):>10.3f}")

print('\n(2) TỈ LỆ BIÊN ĐỘ R̂ / nhãn ở vùng mạnh (1 = đủ) | cường độ nhãn vùng mạnh | tỉ lệ vùng mạnh | R̂ dư ở vùng yếu')
print(f"{'domain':<16}{'model':<10}{'r(gtR)':>8}{'r(I-T)':>8}{'r(I-aT)':>9}{'lab(I-aT)':>11}{'lab(gtR)':>10}{'frac':>7}{'excess':>8}")
for (d, mo), rs in sorted(g.items(), key=lambda x: (order(x[0][0]), x[0][1])):
    print(f"{d:<16}{mo:<10}{m(rs, 'ratio_gtR'):>8.3f}{m(rs, 'ratio_IminusT'):>8.3f}{m(rs, 'ratio_IminusaT'):>9.3f}"
          f"{m(rs, 'labint_IminusaT'):>11.3f}{m(rs, 'labint_gtR'):>10.3f}{m(rs, 'frac_IminusaT'):>7.3f}"
          f"{m(rs, 'excess_IminusaT'):>8.3f}")

print('\n(3) ĐỘ NHẠY CƯỜNG ĐỘ: resp(k) = mean R̂(k·I) / mean R̂(I)  (tỉ lệ thuận: resp = k; bất biến: resp = 1)')
ks = [k for k in SCALES if k != 1.0]
print(f"{'domain':<16}{'model':<10}" + ''.join(f"{'k=' + format(k, 'g'):>10}" for k in ks)
      + ''.join(f"{'strong k=' + format(k, 'g'):>14}" for k in ks) + f"{'slope':>8}")
for (d, mo), rs in sorted(g.items(), key=lambda x: (order(x[0][0]), x[0][1])):
    print(f"{d:<16}{mo:<10}" + ''.join(f"{m(rs, f'resp_all_k{k:g}'):>10.3f}" for k in ks)
          + ''.join(f"{m(rs, f'resp_strong_k{k:g}'):>14.3f}" for k in ks) + f"{m(rs, 'bright_slope'):>8.3f}")

print(f"\nĐã lưu: {os.path.join(args.out_dir, 'diag_gr_per_image.csv')}")
print("""
CÁCH ĐỌC
(1) a_p5 trên real_train rõ ràng < 1 và neg_frac lớn (>0.1) -> kính làm tối T; nhãn R cho ảnh thật phải là I − â·T.
    syn_* là đối chứng: synthetic không có kính nên a >= 1 (thường > 1 vì phản xạ phủ cả ảnh).
(2) r(gtR) trên syn_* ≈ 1 nhưng r(I-aT) trên ảnh thật << 1 -> lệch miền dữ liệu.
    lab(...) của syn_original << của ảnh thật -> phản xạ synthetic yếu hơn thật; xem syn_phys có gần thật hơn không.
    excess > 0 -> R̂ dư ở vùng yếu (khớp ghi chú "vùng xa lại dư").
(3) slope ≈ 0 -> G_R gần như bất biến với cường độ ảnh vào (BN xoá mức sáng) -> FiLM ở G_R đáng làm.
    slope ≈ 1 -> G_R đã nhạy cường độ -> bỏ FiLM, tập trung vào nhãn + dữ liệu.
""")
