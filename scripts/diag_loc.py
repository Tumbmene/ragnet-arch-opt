# -*- coding: utf-8 -*-
"""
diag_loc.py - [v8] Kiểm tra NHÃN VỊ TRÍ của RLH trước khi train (không cần GPU).

Với mỗi ảnh: ghép [I | T | nhãn M | (M̂ nếu có --ckpt)] thành 1 ảnh để xem bằng mắt,
và ghi CSV: tỉ lệ vùng nhãn (M > 0.5), â ước lượng, IoU(M̂, M) nếu có checkpoint v8.

Nhãn tốt khi: vùng trắng nằm đúng chỗ có phản xạ, nền sạch; không bị viền trắng dọc theo
mép vật thể (dấu hiệu I và T lệch nhau -> cần tăng --lo hoặc sigma).

  python diag_loc.py                                  # chỉ xem nhãn: ảnh thật train + 4 tập test + syn local
  python diag_loc.py --ckpt ./checkpoint/epoch_002.pth  # thêm M̂ của RLH và IoU
"""
import os, glob, csv, argparse, random
import cv2
import numpy as np
import torch

from models.rlh import loc_label, estimate_a, loc_iou, detect_rlh

p = argparse.ArgumentParser('Kiểm tra nhãn vị trí phản xạ (v8)')
p.add_argument('--search_root', default='/kaggle/input')
p.add_argument('--ckpt', default='', help='checkpoint v8 (có RLH) để so M̂ với nhãn')
p.add_argument('--lo', default=0.02, type=float)
p.add_argument('--hi', default=0.10, type=float)
p.add_argument('--sigma', default=3.0, type=float)
p.add_argument('--max_side', default=384, type=int)
p.add_argument('--n_per_set', default=12, type=int, help='số ảnh lưu hình mỗi tập (CSV vẫn tính hết)')
p.add_argument('--n_syn', default=20, type=int)
p.add_argument('--out_dir', default='./diag_loc')
args = p.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
random.seed(0); np.random.seed(0)


def find_dir(name, hint=None):
    for root, dirs, _ in os.walk(args.search_root):
        if os.path.basename(root) == name and (hint is None or hint in root) and 'blended' in dirs and 'transmission_layer' in dirs:
            return root
        dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


def find_real_train():
    for q in glob.glob(os.path.join(args.search_root, '**', 'real', 'blended'), recursive=True):
        if len(os.listdir(q)) < 200:
            return os.path.dirname(q)
    return ''


SETS = [('real_train', find_real_train()), ('real20', find_dir('real20')),
        ('sir_wild', find_dir('withgt', 'WildSceneDataset') or find_dir('WildSceneDataset')),
        ('sir_solid', find_dir('SolidObjectDataset')), ('sir_postcard', find_dir('PostcardDataset'))]

gr = None
if args.ckpt:
    from models.GR import GR_Model
    from models.encoder_build import encoder
    st = torch.load(args.ckpt, map_location='cpu', weights_only=False)['GR_state']
    assert detect_rlh(st), 'Checkpoint không có RLH'
    gr = GR_Model(encoder(), use_rlh=True).to(device)
    gr.load_state_dict(st, strict=False)
    gr.eval()


def resize(x):
    h, w = x.shape[:2]; s = args.max_side / max(h, w)
    return cv2.resize(x, (int(w * s) // 8 * 8, int(h * s) // 8 * 8), interpolation=cv2.INTER_AREA) if s < 1 else x[:h // 8 * 8, :w // 8 * 8]


def tt(x):
    return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float().to(device)


def heat(m):
    return cv2.applyColorMap((np.clip(m, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)


rows = []
os.makedirs(args.out_dir, exist_ok=True)


@torch.no_grad()
def process(ds, name, I, T, Rgt=None, save=False):
    tI, tT = tt(I), tt(T)
    lbl = loc_label(tI, tT, tt(Rgt) if Rgt is not None else None, sigma=args.sigma, lo=args.lo, hi=args.hi)
    a = estimate_a(tI, tT, args.sigma).flatten().cpu().numpy()
    r = {'set': ds, 'image': name, 'label_frac': float((lbl > 0.5).float().mean()),
         'label_mean': float(lbl.mean()), 'a_B': a[0], 'a_G': a[1], 'a_R': a[2]}
    tiles = [(I * 255).astype(np.uint8), (T * 255).astype(np.uint8), heat(lbl[0, 0].cpu().numpy())]
    if gr is not None:
        gr(tI)
        m = gr.last_loc
        r.update(loc_iou=loc_iou(m, lbl), loc_mean=float(m.mean()))
        tiles.append(heat(m[0, 0].cpu().numpy()))
    rows.append(r)
    if save:
        cv2.imwrite(os.path.join(args.out_dir, ds, f'{name}.jpg'), np.concatenate(tiles, 1))


for ds, path in SETS:
    if not path:
        print(f'[BỎ QUA] không thấy {ds}'); continue
    os.makedirs(os.path.join(args.out_dir, ds), exist_ok=True)
    names = sorted(os.listdir(os.path.join(path, 'blended')))
    save_set = set(random.sample(names, min(args.n_per_set, len(names))))
    print(f'=== {ds}: {len(names)} ảnh ({path})')
    for nm in names:
        I = cv2.imread(os.path.join(path, 'blended', nm)); T = cv2.imread(os.path.join(path, 'transmission_layer', nm))
        if I is None or T is None or I.shape != T.shape:
            continue
        I, T = resize(I).astype(np.float32) / 255, resize(T).astype(np.float32) / 255
        process(ds, os.path.splitext(nm)[0], I, T, save=nm in save_set)

# synthetic local (nhãn từ gt_r) để so cùng thang
syn_dir = ''
for root, dirs, _ in os.walk(args.search_root):
    if os.path.basename(root) == 'synthetic' and 'transmission_layer' in dirs and 'reflection_layer' in dirs:
        syn_dir = root; break
    dirs[:] = [d for d in dirs if d not in ('blended', 'transmission_layer', 'reflection_layer')]
if syn_dir and args.n_syn > 0:
    from utils.utils import syn
    os.makedirs(os.path.join(args.out_dir, 'syn_local'), exist_ok=True)
    fs = sorted(os.listdir(os.path.join(syn_dir, 'transmission_layer')))
    for i in range(args.n_syn):
        t = cv2.imread(os.path.join(syn_dir, 'transmission_layer', random.choice(fs)))
        r = cv2.imread(os.path.join(syn_dir, 'reflection_layer', random.choice(fs)))
        if t is None or r is None:
            continue
        t = cv2.resize(t, (320, 256)); r = cv2.resize(r, (320, 256))
        T, R, I = syn(t, r, mode='local')
        process('syn_local', str(i), I, T, Rgt=R, save=i < args.n_per_set)

with open(os.path.join(args.out_dir, 'diag_loc.csv'), 'w', newline='', encoding='utf-8') as f:
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

print('\n=== Tóm tắt (trung bình theo tập)')
for ds in dict.fromkeys(r['set'] for r in rows):
    rs = [r for r in rows if r['set'] == ds]
    line = f"{ds:13s} n={len(rs):3d} | vùng nhãn = {np.mean([r['label_frac'] for r in rs]):.3f}"
    line += f" | â = {np.mean([(r['a_B'] + r['a_G'] + r['a_R']) / 3 for r in rs]):.3f}"
    if 'loc_iou' in rs[0]:
        line += f" | IoU(M̂, M) = {np.mean([r['loc_iou'] for r in rs]):.3f}"
    print(line)
print(f"\nẢnh: {args.out_dir}/<tập>/*.jpg  (I | T | nhãn{' | M̂' if gr is not None else ''})   CSV: {args.out_dir}/diag_loc.csv")
