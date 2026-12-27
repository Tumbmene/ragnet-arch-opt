# -*- coding: utf-8 -*-
"""
train_rgain.py - [v10b, BƯỚC 1] Train RIÊNG RGain, G_R và G_T của v9 ĐÓNG BĂNG (đúng điều kiện oracle).

Câu hỏi: chỉ nhìn ảnh (không có T), RGain đoán được bao nhiêu phần của hệ số lý tưởng g*
(oracle: nhân R̂ đúng g* ở dải LL3 -> +2.07 dB với G_T của v9 giữ nguyên)?

Loss = Σ_b w_b · Huber(log s_b - log g*_b)   [nhãn g* tính từ T của ảnh train, cùng công thức oracle]
     + lam_t · L1(T̂, T)                       [T̂ = G_T(v9, đóng băng)(I, R̂')]
Lưu ý: G_T dùng BatchNorm(track_running_stats=False) -> chạy từng ảnh một (batch 1) như lúc test,
       gộp gradient qua --accum ảnh.

Kết thúc: lưu ./rgain_stage1/rgain_stage1.pth (định dạng checkpoint thường: GT_state có rgain.*, GR_state)
và (nếu --eval_test 1) chấm trên testsets: PSNR v9 | v9 + RGain học được | v9 + g* oracle,
cùng tương quan giữa log s học được và log g* (dải LL3) theo từng ảnh.

Dùng:
  python train_rgain.py --ckpt <v9 epoch_006.pth> --ref_syn_dir <syn> --ref_real_dir <real> --hours 1.5
"""
import os
import sys
import csv
import time
import math
import random
import argparse

import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True, help='checkpoint v9 (có g) epoch_006.pth')
p.add_argument('--ref_syn_dir', default='', help='để trống = tự tìm thư mục synthetic như train.py')
p.add_argument('--ref_real_dir', default='', help='để trống = tự tìm thư mục real như train.py')
p.add_argument('--out_dir', default='./rgain_stage1')
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--real_ratio', default=0.5, type=float)
p.add_argument('--steps', default=12000, type=int, help='số ảnh tối đa')
p.add_argument('--hours', default=1.5, type=float, help='giới hạn thời gian train (giờ)')
p.add_argument('--accum', default=4, type=int)
p.add_argument('--lr', default=3e-4, type=float)
p.add_argument('--lam_t', default=1.0, type=float)
p.add_argument('--band_w', default='1,0.5,0.25,0.25', help='trọng số nhãn cho LL3,H3,H2,H1')
p.add_argument('--ll_max', default=4.0, type=float)
p.add_argument('--ll_min', default=0.25, type=float)
p.add_argument('--syn_mode', default='mix_local')
p.add_argument('--local_prob', default=0.5, type=float)
p.add_argument('--local_bg', default=1.0, type=float)
p.add_argument('--log_every', default=200, type=int)
p.add_argument('--eval_test', default=1, type=int)
p.add_argument('--seed', default=0, type=int)
args = p.parse_args()

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
_argv = sys.argv
sys.argv = [_argv[0], '--search_root', args.search_root]
import eval_compare as EC                                      # noqa: E402
sys.argv = _argv
from models.GT import GT_Model                                 # noqa: E402
from models.GR import GR_Model                                 # noqa: E402
from models.encoder_build import encoder                       # noqa: E402
from models.band_sacm import detect_v9                         # noqa: E402
from models.rlh import detect_rlh, detect_loc                  # noqa: E402
from models.rgain import oracle_log_gain, BANDS                # noqa: E402
from data.dataset import MyDataset, FusionDataset              # noqa: E402
from solver import Solver                                      # noqa: E402
from utils import index                                        # noqa: E402

device = EC.device
BW = torch.tensor([float(x) for x in args.band_w.split(',')], device=device).view(1, 4, 1, 1)


def build():
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    sT, sR = ck['GT_state'], ck['GR_state']
    gt = GT_Model(encoder(), encoder(), use_sacm=True, sacm_version='v2', use_loc=detect_loc(sT),
                  use_rgain=True, rgain_ll_max=args.ll_max, rgain_ll_min=args.ll_min, **detect_v9(sT)).to(device)
    mk, uk = gt.load_state_dict(sT, strict=False)
    assert all(k.startswith('rgain.') for k in mk) and not uk, (mk[:5], uk[:5])
    gr = GR_Model(encoder(), use_rlh=detect_rlh(sR)).to(device)
    gr.load_state_dict(sR, strict=True)
    gt.bind_gr(gr)
    for m in (gt, gr):
        m.eval()
        for q in m.parameters():
            q.requires_grad_(False)
    for q in gt.rgain.parameters():
        q.requires_grad_(True)
    return gt, gr


def loader():
    from train import get_default_path
    syn_dir = args.ref_syn_dir or get_default_path('./synthetic', 'G:/_Antigravity_/_RAGNET_/synthetic')
    real_dir = args.ref_real_dir or get_default_path('./real', 'G:/_Antigravity_/_RAGNET_/real')
    print('syn :', syn_dir); print('real:', real_dir)
    s = Solver.__new__(Solver)          # chỉ mượn prepare_data, không khởi tạo VGG
    real = s.prepare_data([real_dir], is_ref_syn=False)
    syn = s.prepare_data([syn_dir], is_ref_syn=True)
    assert len(real[1]) and len(syn[1]), 'Không thấy dữ liệu train (synthetic / real)'
    d_real = MyDataset(*real, is_ref_syn=False)
    d_syn = MyDataset(*syn, is_ref_syn=True, syn_mode=args.syn_mode,
                      local_bg=args.local_bg, local_prob=args.local_prob, glass_atten=False)
    fus = FusionDataset([d_syn, d_real], [1 - args.real_ratio, args.real_ratio])
    return torch.utils.data.DataLoader(fus, batch_size=1, shuffle=True, num_workers=2, pin_memory=True)


def train(gt, gr):
    rg = gt.rgain
    opt = torch.optim.Adam(rg.parameters(), lr=args.lr)
    dl = loader()
    t0, step, done = time.time(), 0, False
    acc = {'lab': 0., 'T': 0., 'n': 0, 'corr': 0., 'nc': 0}
    acc_dom = {True: [], False: []}
    total = args.steps
    while not done:
        for b, t, r, is_syn in dl:
            b, t = b.to(device), t.to(device)
            with torch.no_grad():
                R = gr(b)
                lg = oracle_log_gain(b, R, t, rg)
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * min(step / total, 1.0)))
            for gq in opt.param_groups:
                gq['lr'] = lr
            out = gt(b, R)[0]
            ls = rg.last_logs
            l_lab = (F.smooth_l1_loss(ls, lg, reduction='none', beta=0.1) * BW).mean()
            l_t = F.l1_loss(out, t)
            ((l_lab + args.lam_t * l_t) / args.accum).backward()
            if (step + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(rg.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                a, c = ls[:, 0].flatten(), lg[:, 0].flatten()
                if a.std() > 1e-6 and c.std() > 1e-6:
                    acc['corr'] += torch.corrcoef(torch.stack([a, c]))[0, 1].item(); acc['nc'] += 1
                acc_dom[bool(is_syn)].append((ls[:, 0].median().item(), lg[:, 0].median().item()))
            acc['lab'] += l_lab.item(); acc['T'] += l_t.item(); acc['n'] += 1
            step += 1
            if step % args.log_every == 0:
                n = max(acc['n'], 1)
                dom = ' | '.join(f"{'syn' if k else 'real'}: s̃ {np.mean([x[0] for x in v]):+.2f} / g̃* {np.mean([x[1] for x in v]):+.2f}"
                                 for k, v in acc_dom.items() if v)
                print(f"[{step}] {time.time() - t0:6.0f}s lr {lr:.1e} | L_lab {acc['lab'] / n:.4f} | L1(T) {acc['T'] / n:.4f} "
                      f"| corr(log s, log g*) LL3 {acc['corr'] / max(acc['nc'], 1):+.3f} | log-trung vị LL3 {dom}", flush=True)
                acc = {'lab': 0., 'T': 0., 'n': 0, 'corr': 0., 'nc': 0}; acc_dom = {True: [], False: []}
            if step >= total or (time.time() - t0) / 3600 > args.hours:
                done = True
                break
    print(f'Đã train {step} ảnh trong {(time.time() - t0) / 60:.1f} phút')


@torch.no_grad()
def eval_test(gt, gr):
    rows = []
    rg = gt.rgain
    for ds_name, ds_path, resize in EC.TESTSETS:
        if not ds_path or not os.path.isdir(ds_path):
            continue
        ds = EC.TestDataset(ds_path, resize)
        for i in range(len(ds)):
            image, tgt, name = ds[i]
            image, tgt = image[None].to(device), tgt[None].to(device)
            img_gt = index.tensor2im(tgt)
            strong, band, weak = EC.region_masks(index.tensor2im(image), img_gt)
            R = gr(image)
            row = {'dataset': ds_name, 'image': os.path.splitext(name)[0]}
            gt.use_rgain = False
            o = index.tensor2im(gt(image, R)[0])
            row['psnr_v9'] = _psnr(o, img_gt)
            row['psnr_v9_strong'] = _psnr(o, img_gt, strong)
            gt.use_rgain = True
            o = index.tensor2im(gt(image, R)[0])
            ls = rg.last_logs
            row['psnr_rgain'] = _psnr(o, img_gt)
            row['psnr_rgain_strong'] = _psnr(o, img_gt, strong)
            lg = oracle_log_gain(image, R, tgt, rg)
            a, c = ls[:, 0].flatten(), lg[:, 0].flatten()
            row['corr_LL3'] = torch.corrcoef(torch.stack([a, c]))[0, 1].item() if a.std() > 1e-6 and c.std() > 1e-6 else np.nan
            row['logs_LL3'] = ls[:, 0].median().item(); row['logg_LL3'] = lg[:, 0].median().item()
            rows.append(row)
        print(f'   chấm xong {ds_name}')
    with open(os.path.join(args.out_dir, 'rgain_stage1_test.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('\n==== Kết quả trên testsets (G_T, G_R của v9 giữ nguyên)')
    print(f'{"tập":13s}{"n":>4s}{"v9":>8s}{"+RGain":>8s}{"Δ":>8s}{"thắng%":>8s}{"Δmạnh":>8s}{"corr LL3":>9s}{"s̃":>7s}{"g̃*":>7s}')
    for ds in sorted({r['dataset'] for r in rows}) + ['ALL']:
        rs = [r for r in rows if ds == 'ALL' or r['dataset'] == ds]
        d = np.array([r['psnr_rgain'] - r['psnr_v9'] for r in rs])
        dsg = np.nanmean([r['psnr_rgain_strong'] - r['psnr_v9_strong'] for r in rs])
        print(f'{ds:13s}{len(rs):4d}{np.mean([r["psnr_v9"] for r in rs]):8.3f}{np.mean([r["psnr_rgain"] for r in rs]):8.3f}'
              f'{d.mean():+8.3f}{100 * np.mean(d > 0):8.0f}{dsg:+8.3f}{np.nanmean([r["corr_LL3"] for r in rs]):+9.3f}'
              f'{np.exp(np.mean([r["logs_LL3"] for r in rs])):7.2f}{np.exp(np.mean([r["logg_LL3"] for r in rs])):7.2f}')
    print('(s̃, g̃* = trung vị hệ số LL3 học được / lý tưởng; oracle g* cho khoảng +2.07 dB trên 455 ảnh có vùng mạnh)')


def _psnr(o, t, m=None):
    d = (o.astype(np.float64) - t.astype(np.float64)) ** 2
    if m is not None:
        if m.sum() == 0:
            return np.nan
        d = d[m]
    mse = d.mean()
    return 100.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    os.makedirs(args.out_dir, exist_ok=True)
    gt, gr = build()
    print(f'>> RGain: {sum(q.numel() for q in gt.rgain.parameters()) / 1e3:.0f}K tham số | G_T, G_R đóng băng | '
          f'real_ratio {args.real_ratio} | lr {args.lr} | λ_T {args.lam_t} | w dải {args.band_w}')
    gt.rgain.train()
    train(gt, gr)
    gt.rgain.eval()
    path = os.path.join(args.out_dir, 'rgain_stage1.pth')
    torch.save({'GT_state': gt.state_dict(), 'GR_state': gr.state_dict(), 'epoch': 0}, path)
    print('Đã lưu', path)
    if args.eval_test:
        eval_test(gt, gr)


if __name__ == '__main__':
    main()
