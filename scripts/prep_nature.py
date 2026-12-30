"""
[NATURE] Chuẩn bị bộ Nature (Li et al., CVPR 2020 - IBCLN): 200 cặp train + 20 cặp test.

Việc làm:
  1. Dò cấu trúc thư mục bạn tải lên (in cây thư mục + số ảnh).
  2. Tìm thư mục ảnh có phản xạ (blended) và ảnh truyền qua (transmission) cho train và test.
  3. Ghép cặp theo tên file, chép sang định dạng code đang dùng:
        OUT/nature_train/{blended, transmission_layer}/<tên>.png
        OUT/nature20/{blended, transmission_layer}/<tên>.png
  4. Kiểm tra TRÙNG LẶP bằng dHash: Nature-train với (real train 90, Real20, SIR Wild/Solid/Postcard, Nature-20).

Dùng:
  python prep_nature.py --src /kaggle/input/<nature> --out /kaggle/working \
         --real_train /kaggle/input/.../real --search_root /kaggle/input
Nếu dò tự động sai: thêm --b_name <thư mục ảnh phản xạ> --t_name <thư mục ảnh truyền qua>
                       (và --train_key / --test_key nếu tên tách train/test khác 'train'/'test').
"""
import os, re, sys, shutil, argparse
from collections import defaultdict
import numpy as np
import cv2

IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.PNG', '.JPG', '.JPEG')
B_KEYS = ['blended', 'mixture', 'mixed', 'input', 'reflection_image', 'syn', 'i', 'm', 'b']
T_KEYS = ['transmission_layer', 'transmission', 'gt', 'ground_truth', 'groundtruth', 'clean', 'label', 't']

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True, help='Thư mục gốc của bộ Nature đã tải lên')
ap.add_argument('--out', default='/kaggle/working')
ap.add_argument('--b_name', default='', help='Tên thư mục ảnh có phản xạ (nếu dò tự động sai)')
ap.add_argument('--t_name', default='', help='Tên thư mục ảnh truyền qua (nếu dò tự động sai)')
ap.add_argument('--train_key', default='train')
ap.add_argument('--test_key', default='test')
ap.add_argument('--real_train', default='', help='Thư mục real train 90 cặp (để kiểm tra trùng)')
ap.add_argument('--search_root', default='/kaggle/input', help='Nơi tìm các tập test để kiểm tra trùng')
ap.add_argument('--hash_thr', default=6, type=int, help='Khoảng cách Hamming dHash <= ngưỡng thì coi là trùng/gần trùng')
ap.add_argument('--exclude', default='', help='Tên (không đuôi) các cặp train cần bỏ vì trùng, cách nhau dấu phẩy')
ap.add_argument('--dry', default=0, type=int, help='1 = chỉ in cấu trúc, không chép')
args = ap.parse_args()


def imgs_in(d):
    try:
        return sorted(f for f in os.listdir(d) if f.endswith(IMG_EXT))
    except Exception:
        return []


# ----------------------------------------------------------------------------- 1. in cây thư mục
print('=' * 80)
print('CẤU TRÚC', args.src)
img_dirs = []
for root, dirs, files in os.walk(args.src):
    dirs.sort()
    n = len([f for f in files if f.endswith(IMG_EXT)])
    depth = root[len(args.src):].count(os.sep)
    if depth <= 4:
        print('  ' * depth + (os.path.basename(root) or root) + f'/  ({n} ảnh)')
    if n:
        img_dirs.append(root)
if args.dry:
    sys.exit(0)


# ----------------------------------------------------------------------------- 2. tìm thư mục B / T
def key_of(name, keys, forced):
    low = name.lower()
    if forced:
        return name == forced
    return any(low == k or low.startswith(k + '_') or low.endswith('_' + k) for k in keys) \
        or any(k in low for k in keys if len(k) > 2)


def split_of(path):
    rel = os.path.relpath(path, args.src).lower()
    parts = re.split(r'[\\/]', rel)
    if any(args.test_key in p for p in parts):
        return 'test'
    if any(args.train_key in p for p in parts):
        return 'train'
    return 'all'


found = defaultdict(dict)      # split -> {'b': dir, 't': dir}
for d in img_dirs:
    base = os.path.basename(d)
    is_b = key_of(base, B_KEYS, args.b_name)
    is_t = key_of(base, T_KEYS, args.t_name)
    if is_b == is_t:           # không rõ, hoặc khớp cả hai
        continue
    sp = split_of(d)
    k = 'b' if is_b else 't'
    if k in found[sp]:
        print(f'[CẢNH BÁO] {sp}/{k}: nhiều ứng viên: {found[sp][k]} | {d} -> giữ cái đầu')
        continue
    found[sp][k] = d

print('\nDÒ ĐƯỢC:')
for sp, v in found.items():
    print(f'  {sp:6s} blended = {v.get("b")}\n         transm. = {v.get("t")}')

if not all('b' in v and 't' in v for v in found.values()) or not found:
    sys.exit('\n[DỪNG] Không dò được đủ cặp thư mục. Xem cây ở trên rồi chạy lại với --b_name / --t_name.')


# ----------------------------------------------------------------------------- 3. ghép cặp và chép
def stem_key(f):
    s = os.path.splitext(f)[0].lower()
    s = re.sub(r'([_\-]?(m|t|b|i|r|gt|input|blended|transmission|label))$', '', s)
    return s


def pair(bdir, tdir, use_ex=True):
    B = {stem_key(f): f for f in imgs_in(bdir)}
    T = {stem_key(f): f for f in imgs_in(tdir)}
    keys = sorted(set(B) & set(T))
    miss = (set(B) ^ set(T))
    if miss:
        print(f'  [CẢNH BÁO] {len(miss)} ảnh không ghép được cặp, ví dụ: {sorted(miss)[:5]}')
    ex = {x.strip().lower() for x in args.exclude.split(',') if x.strip()} if use_ex else set()
    if ex:
        print(f'  bỏ theo --exclude: {sorted(ex & set(keys))}')
    return [(B[k], T[k], k) for k in keys if k not in ex]


def copy_set(pairs, bdir, tdir, dst):
    for sub in ('blended', 'transmission_layer'):
        os.makedirs(os.path.join(dst, sub), exist_ok=True)
    bad = 0
    for fb, ft, k in pairs:
        ib, it = cv2.imread(os.path.join(bdir, fb)), cv2.imread(os.path.join(tdir, ft))
        if ib is None or it is None:
            bad += 1; continue
        if ib.shape != it.shape:                     # lệch kích thước: đưa B về kích thước T
            ib = cv2.resize(ib, (it.shape[1], it.shape[0]), interpolation=cv2.INTER_CUBIC)
        name = re.sub(r'[^0-9a-zA-Z_\-]', '_', k) + '.png'
        cv2.imwrite(os.path.join(dst, 'blended', name), ib)
        cv2.imwrite(os.path.join(dst, 'transmission_layer', name), it)
    n = len(imgs_in(os.path.join(dst, 'transmission_layer')))
    print(f'  -> {dst}: {n} cặp' + (f' ({bad} lỗi đọc)' if bad else ''))
    return n


train_dst = os.path.join(args.out, 'nature_train')
test_dst = os.path.join(args.out, 'nature20')
for d in (train_dst, test_dst):
    shutil.rmtree(d, ignore_errors=True)

if 'train' in found and 'test' in found:
    print('\nCHÉP:')
    copy_set(pair(found['train']['b'], found['train']['t']), found['train']['b'], found['train']['t'], train_dst)
    copy_set(pair(found['test']['b'], found['test']['t'], use_ex=False), found['test']['b'], found['test']['t'], test_dst)
else:
    sp = next(iter(found))
    prs = pair(found[sp]['b'], found[sp]['t'], use_ex=False)
    print(f'\n[CẢNH BÁO] Không thấy tách train/test sẵn ({len(prs)} cặp). Tự chia ngẫu nhiên seed 0: 20 test, còn lại train.')
    print('           Kết quả Nature-20 khi đó KHÔNG so trực tiếp được với số trong các paper.')
    rng = np.random.RandomState(0); idx = rng.permutation(len(prs))
    te, tr = [prs[i] for i in idx[:20]], [prs[i] for i in idx[20:]]
    ex = {x.strip().lower() for x in args.exclude.split(',') if x.strip()}
    copy_set([p for p in tr if p[2] not in ex], found[sp]['b'], found[sp]['t'], train_dst)
    copy_set(te, found[sp]['b'], found[sp]['t'], test_dst)


# ----------------------------------------------------------------------------- 4. kiểm tra trùng lặp
def dhash(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    im = cv2.resize(im, (17, 16), interpolation=cv2.INTER_AREA)
    return (im[:, 1:] > im[:, :-1]).flatten()


def hashes(d):
    out = {}
    for sub in ('transmission_layer', 'blended'):
        p = os.path.join(d, sub)
        for f in imgs_in(p):
            h = dhash(os.path.join(p, f))
            if h is not None:
                out[f'{sub[0]}:{f}'] = h
    return out


def find_test(name, hint=None):
    for root, dirs, _ in os.walk(args.search_root):
        if os.path.basename(root) == name and (hint is None or hint in root) \
                and 'blended' in dirs and 'transmission_layer' in dirs:
            return root
        dirs[:] = [x for x in dirs if x not in ('blended', 'transmission_layer', 'reflection_layer')]
    return ''


others = {
    'nature20': test_dst,
    'real_train90': args.real_train,
    'real20': find_test('real20'),
    'sir_wild': find_test('withgt', 'WildSceneDataset') or find_test('WildSceneDataset'),
    'sir_solid': find_test('SolidObjectDataset'),
    'sir_postcard': find_test('PostcardDataset'),
}
print('\nKIỂM TRA TRÙNG (dHash 256 bit, ngưỡng Hamming <=', args.hash_thr, ')')
H_tr = hashes(train_dst)
names = list(H_tr); M = np.stack([H_tr[k] for k in names]) if names else None
total = 0
for tag, d in others.items():
    if not d or not os.path.isdir(d):
        print(f'  {tag:13s}: (không tìm thấy, bỏ qua)'); continue
    Ho = hashes(d); hits = []
    for k, h in Ho.items():
        dist = (M != h[None]).sum(1)
        j = int(dist.argmin())
        if dist[j] <= args.hash_thr:
            hits.append((int(dist[j]), names[j], k))
    total += len(hits)
    print(f'  {tag:13s}: {len(Ho):4d} ảnh -> {len(hits)} nghi trùng')
    for dd, a, b in sorted(hits)[:10]:
        print(f'      d={dd:3d}  nature_train {a}  <->  {tag} {b}')
print('\n' + ('KHÔNG có ảnh nghi trùng. Có thể dùng.' if total == 0 else
              f'CÓ {total} cặp nghi trùng: mở ảnh ra xem; nếu đúng là cùng cảnh thì chạy lại với --exclude <tên>, ví dụ --exclude 4,17.'))
print(f'\nDùng khi train: --ref_real_dir "<real 90>,{train_dst}"')
print(f'Dùng khi eval : --nature {test_dst}')
