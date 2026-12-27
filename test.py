import numpy as np
import torch
import os
import cv2
from models.GT import GT_Model
from models.GR import GR_Model
from models.encoder_build import encoder
from models.semantic_prior import detect_backbone   # [v4]
from models.gic import detect_gic                    # [v5]
from models.rrm import detect_rrm                    # [v6]
from models.rlh import detect_rlh, detect_loc, detect_rlh_lap, detect_rlh_out   # [v8], [RLH v2], [v9gB]
from models.band_sacm import detect_v9               # [v9]
from models.rgain import detect_rgain
from models.trate import detect_trate      # [v9gT]                # [v10]
from models.strength import detect_strength, detect_strength_norm   # [v11], [v11b]
from torch.utils.data.dataset import Dataset
import torchvision.transforms as transforms
from utils import index
import argparse
from collections import OrderedDict as odict

def str2bool(v):
    return v.lower() in ('y', 'yes', 't', 'true', '1')

def parse_args():
    parser = argparse.ArgumentParser('test')
    parser.add_argument('--ckpt_path', type=str, default='./checkpoint/pretrain.pth', help="checkpoint path")
    parser.add_argument('--testsets_dir', type=str, default='', help="path to testsets directory")
    parser.add_argument('--save_result_path', type=str2bool, default=False, help="if save result")
    parser.add_argument('--real20', type=str2bool, default=True, help="if real20 test")
    parser.add_argument('--sir_wild', type=str2bool, default=True, help="if sir_wild test")
    parser.add_argument('--sir_solid', type=str2bool, default=True, help="if sir_solid test")
    parser.add_argument('--sir_postcard', type=str2bool, default=True, help="if sir_postcard test")
    parser.add_argument('--real45', type=str2bool, default=True, help="if real45 test")
    parser.add_argument('--num_workers', type=int, default=0, help="num_workers")
    parser.add_argument('--gpu', type=str, default='0', help="CUDA GPU ID")
    return parser.parse_known_args()[0]

class DefaultConfig:
    ckpt_path = './checkpoint/pretrain.pth'
    testsets_dir = ''
    save_result_path = False
    real20 = True
    sir_wild = True
    sir_solid = True
    sir_postcard = True
    real45 = True
    num_workers = 0
    gpu = '0'

if __name__ == '__main__':
    args = parse_args()
else:
    args = DefaultConfig()

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

# Determine testsets root directory
if args.testsets_dir and os.path.exists(args.testsets_dir):
    base_testsets = args.testsets_dir
elif os.path.exists('./testsets'):
    base_testsets = './testsets'
elif os.path.exists('/kaggle/input'):
    base_testsets = './testsets'
    skip_dirs = {'transmission_layer', 'reflection_layer', 'blended', 'PostcardDataset', 'SolidObjectDataset', 'WildSceneDataset', 'real20', 'real45'}
    for root, dirs, _ in os.walk('/kaggle/input'):
        if 'testsets' in dirs:
            base_testsets = os.path.join(root, 'testsets')
            break
        dirs[:] = [d for d in dirs if d not in skip_dirs]
elif os.path.exists('G:/_Antigravity_/_RAGNET_/testsets'):
    base_testsets = 'G:/_Antigravity_/_RAGNET_/testsets'
else:
    base_testsets = './testsets'

# Dataset paths
path_real45 = os.path.join(base_testsets, 'real45')
path_real20 = os.path.join(base_testsets, 'real20')
# [v12]: mot so ban dataset dat ten khac ('real20_420'...). Tim thu muc bat dau bang 'real20'
#        co du blended/ + transmission_layer/, uu tien ten dung bang 'real20'.
if not os.path.isdir(os.path.join(path_real20, 'blended')):
    _c = [os.path.join(base_testsets, d) for d in sorted(os.listdir(base_testsets))
          if d.lower().startswith('real20')
          and os.path.isdir(os.path.join(base_testsets, d, 'blended'))
          and os.path.isdir(os.path.join(base_testsets, d, 'transmission_layer'))] \
        if os.path.isdir(base_testsets) else []
    if _c:
        path_real20 = sorted(_c, key=lambda q: (os.path.basename(q) != 'real20', q))[0]
        print(f"[v12] real20 -> {path_real20}")

# SIR^2 sub-datasets
sir_wild_dir = os.path.join(base_testsets, 'WildSceneDataset')
if os.path.exists(os.path.join(sir_wild_dir, 'withgt')):
    path_sir_wild = os.path.join(sir_wild_dir, 'withgt')
else:
    path_sir_wild = sir_wild_dir

path_sir_postcard = os.path.join(base_testsets, 'PostcardDataset')
path_sir_solid = os.path.join(base_testsets, 'SolidObjectDataset')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

encoder_I = encoder().to(device)
encoder_R = encoder().to(device)
gt_model = GT_Model(encoder_I, encoder_R).to(device)
gt_model.eval()

encoder_gr = encoder().to(device)
gr_model = GR_Model(encoder_gr).to(device)
gr_model.eval()

def creat_list(path, if_gt=True):
    gt_list = []
    image_list = []
                   
    if if_gt:
        blended_path = os.path.join(path, 'blended')
        trans_path = os.path.join(path, 'transmission_layer')
        if os.path.exists(blended_path):
            for _, _, fnames in sorted(os.walk(blended_path)):
                for fname in sorted(fnames):
                    if index.is_image_file(fname) if hasattr(index, 'is_image_file') else fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        image_list.append(os.path.join(blended_path, fname))
                        gt_list.append(os.path.join(trans_path, fname))
    else:
        if os.path.exists(path):
            for _, _, fnames in sorted(os.walk(path)):
                for fname in sorted(fnames):
                    if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        image_list.append(os.path.join(path, fname))
                
    return image_list, gt_list

class TestDataset(Dataset):
    def __init__(self, blended_list, trans_list, transform=False, if_GT=True):
        self.to_tensor = transforms.ToTensor()            
        self.blended_list = blended_list
        self.trans_list = trans_list
        self.transform = transform
        self.if_GT = if_GT

    def __getitem__(self, index_):
        blended = cv2.imread(self.blended_list[index_])
        trans = blended
        if self.if_GT and len(self.trans_list) > index_:
            trans = cv2.imread(self.trans_list[index_])
        if self.transform:
            if trans.shape[0] > trans.shape[1]:
                neww = 300
                newh = round((neww / trans.shape[1]) * trans.shape[0])
            else:
                newh = 300
                neww = round((newh / trans.shape[0]) * trans.shape[1])
            blended = cv2.resize(np.float32(blended), (neww, newh), cv2.INTER_CUBIC) / 255.0
            trans = cv2.resize(np.float32(trans), (neww, newh), cv2.INTER_CUBIC) / 255.0

        blended = self.to_tensor(blended)
        trans = self.to_tensor(trans)
        return blended, trans
    
    def __len__(self):
        return len(self.blended_list)

def test_diffdataset(test_loader, save_path=None, if_GT=True):
    ssim_sum = 0
    psnr_sum = 0
    count = 0
    
    for j, (image, gt) in enumerate(test_loader):
        image = image.to(device)
        gt = gt.to(device)
        with torch.no_grad():   
            pretrained_R = gr_model(image)
            output_t, *_ = gt_model(image, pretrained_R)

            output_t_im = index.tensor2im(output_t)
            gt_im = index.tensor2im(gt)
            pretrained_R_im = index.tensor2im(pretrained_R)
            
            if if_GT:
                res, psnr, ssim = index.quality_assess(output_t_im, gt_im)
                ssim_sum += ssim
                psnr_sum += psnr 
                count += 1
                
            if save_path:
                os.makedirs(save_path, exist_ok=True)
                image_im = index.tensor2im(image)
                cv2.imwrite(f"{save_path}/{j:04d}_pretr.png", pretrained_R_im, [int(cv2.IMWRITE_JPEG_QUALITY), 100])   
                cv2.imwrite(f"{save_path}/{j:04d}_b.png", image_im, [int(cv2.IMWRITE_JPEG_QUALITY), 100])  
                cv2.imwrite(f"{save_path}/{j:04d}_t.png", output_t_im, [int(cv2.IMWRITE_JPEG_QUALITY), 100])     
                if if_GT:
                    cv2.imwrite(f"{save_path}/{j:04d}_gt.png", gt_im, [int(cv2.IMWRITE_JPEG_QUALITY), 100])     
                
    if if_GT and count > 0:
        avg_ssim = ssim_sum / count
        avg_psnr = psnr_sum / count
        print(f"[{count:3d} images]  PSNR: {avg_psnr:.4f} dB  |  SSIM: {avg_ssim:.4f}")
        return count, ssim_sum, psnr_sum
    else:
        print(f"[{len(test_loader):3d} images]  (Evaluated without GT)")
        return len(test_loader), 0, 0

_model_cfg = None

def _ensure_model(state_T, state_R=None):
    # [FIX]: dựng GT_Model ĐÚNG cấu hình theo checkpoint (không SACM / SACM v1 / SACM v2).
    # Trước đây model luôn có SACM (mặc định) và nạp strict=False -> checkpoint không SACM
    # bị chạy kèm một khối SACM chưa train, làm lệch số liệu trong log.
    global gt_model, gr_model, _model_cfg
    use_sacm = any('.sacm.' in k for k in state_T)
    version = 'v2' if any('head_mask' in k for k in state_T) else 'v1'
    # [STAGE 1]: nhận G_R có Transformer hay không
    use_tb = state_R is not None and any(k.startswith('tb') for k in state_R)
    tb_blocks = len({k.split('.')[2] for k in state_R if k.startswith('tb4.blocks.')}) if use_tb else 1
    # [v4]: nhận nhánh tiên nghiệm (backbone + vị trí) từ khoá checkpoint; trọng số lấy từ checkpoint
    bb_t = detect_backbone(state_T)
    bb_r = detect_backbone(state_R) if state_R is not None else None
    use_gic, gic_use_r = detect_gic(state_T)            # [v5]
    use_rrm = detect_rrm(state_R)                       # [v6]
    use_rlh, use_loc = detect_rlh(state_R), detect_loc(state_T)   # [v8]
    v9cfg = {**detect_v9(state_T), **detect_rgain(state_T), **detect_trate(state_T)}   # [v9] + [v10]
    st_r, st_t = detect_strength(state_R, state_T)       # [v11]
    rlh_lap, rlh_out = detect_rlh_lap(state_R), detect_rlh_out(state_R)   # [RLH v2], [v9gB]
    use_hfd = state_R is not None and any(k.startswith('hfd.') for k in state_R)   # [HF]
    # [CODE CŨ GIỮ LẠI BẰNG #]: from models.semfuse import detect_sem, detect_dsc   # [v13]
    from models.semfuse import detect_sem, detect_dsc, detect_sem_vertical, detect_sem_deep   # [THÊM MỚI - v13b] [v13]
    sem_t, dsc_t = detect_sem(state_T), detect_dsc(state_T)
    sem_r = state_R is not None and detect_sem(state_R)
    dsc_r = state_R is not None and detect_dsc(state_R)
    # [CODE CŨ GIỮ LẠI BẰNG #]: cfg = (sem_t, dsc_t, sem_r, dsc_r, use_sacm, version, use_tb, tb_blocks, bb_t, bb_r, use_gic, gic_use_r, use_rrm, use_rlh, use_loc, tuple(sorted(v9cfg.items())), st_r, st_t,
    # [CODE CŨ GIỮ LẠI BẰNG #]:        detect_strength_norm(state_T), rlh_lap, rlh_out, use_hfd)
    cfg = (sem_t, detect_sem_vertical(state_T), detect_sem_deep(state_T), dsc_t, sem_r, dsc_r, use_sacm, version, use_tb, tb_blocks, bb_t, bb_r, use_gic, gic_use_r, use_rrm, use_rlh, use_loc, tuple(sorted(v9cfg.items())), st_r, st_t,   # [THÊM MỚI - v13b]
           detect_strength_norm(state_T), rlh_lap, rlh_out, use_hfd)
    if cfg != _model_cfg:
        gt_model = GT_Model(encoder().to(device), encoder().to(device),
                            use_sacm=use_sacm, sacm_version=version,
                            use_prior=bb_t is not None, prior_backbone=bb_t or 'maxvit',
                            prior_pretrained=False,
                            use_gic=use_gic, gic_use_r=gic_use_r, use_loc=use_loc, **v9cfg, use_strength=st_t,
                                 strength_norm=detect_strength_norm(state_T), band_loc=(rlh_out == 2),
                                 # [CODE CŨ GIỮ LẠI BẰNG #]: use_sem=sem_t, sem_pretrained=False, use_dsc=dsc_t).to(device)   # [v13]
                                 use_sem=sem_t, sem_pretrained=False, use_dsc=dsc_t, sem_vertical=detect_sem_vertical(state_T), sem_deep=detect_sem_deep(state_T)).to(device)   # [THÊM MỚI - v13b] [v13]
        gt_model.eval()
        gr_model = GR_Model(encoder().to(device), use_tb=use_tb, tb_blocks=tb_blocks,
                            use_prior=bb_r is not None, prior_backbone=bb_r or 'maxvit',
                            prior_pretrained=False, use_rrm=use_rrm, use_rlh=use_rlh, use_strength=st_r,
                            rlh_lap=rlh_lap, rlh_out=rlh_out, use_hfd=use_hfd,
                            # [CODE CŨ GIỮ LẠI BẰNG #]: use_sem=sem_r, sem_pretrained=False, use_dsc=dsc_r).to(device)   # [HF], [v13]
                            use_sem=sem_r, sem_pretrained=False, use_dsc=dsc_r, sem_vertical=detect_sem_vertical(state_R) if state_R is not None else True,   # [THÊM MỚI - v13b]
                            sem_deep=state_R is not None and detect_sem_deep(state_R)).to(device)   # [THÊM MỚI - v13b] [HF], [v13]
        gr_model.eval()
        gt_model.bind_gr(gr_model)                      # [v8]
        _model_cfg = cfg
        print(f">> [test] GT_Model: use_sacm={use_sacm}, version={version}, prior={bb_t}, gic={use_gic} | GR_Model: use_tb={use_tb}, prior={bb_r}, rrm={use_rrm}, hfd={use_hfd} | v13 sem G_R/G_T={sem_r}/{sem_t}, dsc={dsc_r}/{dsc_t}")

def test_state(state_T, state_R, quiet=False):
    # [CODE CŨ GIỮ LẠI BẰNG #]: gt_model.load_state_dict(state_T, strict=False)
    if any('.head_S' in k for k in state_T) and 's_norm' not in state_T:   # [v11b]: checkpoint v11 cũ -> thang 0.3
        state_T = dict(state_T); state_T['s_norm'] = torch.tensor(0.3)
    _ensure_model(state_T, state_R)
    gt_model.load_state_dict(state_T, strict=True)
    gr_model.load_state_dict(state_R, strict=True)

    datasets = odict([
        ('real20', True),
        ('sir_wild', True),
        ('sir_solid', True),
        ('sir_postcard', True),
        ('real45', False),
    ])

    psnr_all, ssim_all, num_all = 0, 0, 0
    results = {}
    for dataset, with_GT in datasets.items():
        if getattr(args, dataset, False):
            save_path = f'./result/{dataset}' if args.save_result_path else None
            loader = globals().get(f'test_loader_{dataset.replace("_", "")}')
            if loader is None or len(loader) == 0:
                continue
            if not quiet:
                print(f"--- Testing {dataset.upper()} ---", flush=True)
            num, ssim_sum, psnr_sum = test_diffdataset(loader, save_path, with_GT)
            
            if with_GT and num > 0:
                psnr_all += psnr_sum
                ssim_all += ssim_sum
                num_all += num
                results[dataset] = {'psnr': psnr_sum / num, 'ssim': ssim_sum / num, 'count': num}

    ssim_av = ssim_all / max(num_all, 1)
    psnr_av = psnr_all / max(num_all, 1)
    return psnr_av, ssim_av, results

# Setup test loaders
image_list_real20, gt_list_real20 = creat_list(path_real20)
test_dataset_real20 = TestDataset(image_list_real20, gt_list_real20, transform=True)
test_loader_real20 = torch.utils.data.DataLoader(dataset=test_dataset_real20, batch_size=1, shuffle=False, num_workers=args.num_workers)

image_list_sirwild, gt_list_sirwild = creat_list(path_sir_wild)
test_dataset_sirwild = TestDataset(image_list_sirwild, gt_list_sirwild)
test_loader_sirwild = torch.utils.data.DataLoader(dataset=test_dataset_sirwild, batch_size=1, shuffle=False, num_workers=args.num_workers)

image_list_sirpostcard, gt_list_sirpostcard = creat_list(path_sir_postcard)
test_dataset_sirpostcard = TestDataset(image_list_sirpostcard, gt_list_sirpostcard)
test_loader_sirpostcard = torch.utils.data.DataLoader(dataset=test_dataset_sirpostcard, batch_size=1, shuffle=False, num_workers=args.num_workers)

image_list_sirsolid, gt_list_sirsolid = creat_list(path_sir_solid)
test_dataset_sirsolid = TestDataset(image_list_sirsolid, gt_list_sirsolid)
test_loader_sirsolid = torch.utils.data.DataLoader(dataset=test_dataset_sirsolid, batch_size=1, shuffle=False, num_workers=args.num_workers)

image_list_real45, gt_list_real45 = creat_list(path_real45, if_gt=False)
test_dataset_real45 = TestDataset(image_list_real45, gt_list_real45, if_GT=False)
test_loader_real45 = torch.utils.data.DataLoader(dataset=test_dataset_real45, batch_size=1, shuffle=False, num_workers=args.num_workers)

if __name__ == '__main__':
    ckpt_path = args.ckpt_path
    
    # Auto-resolve checkpoint if default doesn't exist
    if not os.path.exists(ckpt_path):
        for candidate in [
            './checkpoint/pretrain.pth',
            './checkpoint/best_psnr.pth',
            './checkpoint/best_ssim.pth',
            './checkpoint/latest.pth',
            'G:/_Antigravity_/_RAGNET_/checkpoint/pretrain.pth'
        ]:
            if os.path.exists(candidate):
                ckpt_path = candidate
                break
                
    if not os.path.exists(ckpt_path):
        print(f"Error: Checkpoint '{ckpt_path}' not found!")
        print("Please place 'pretrain.pth' in ./checkpoint/ or specify via --ckpt_path")
        exit(1)

    print("=" * 60)
    print(f"RAGNet Original Model Evaluation")
    print(f"Checkpoint : {ckpt_path}")
    print(f"Testsets   : {base_testsets}")
    print("=" * 60)

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    
    # Handle state dictionary keys
    if 'GT_state' in checkpoint and 'GR_state' in checkpoint:
        gt_state = checkpoint['GT_state']
        gr_state = checkpoint['GR_state']
    elif 'state_dict_T' in checkpoint and 'state_dict_R' in checkpoint:
        gt_state = checkpoint['state_dict_T']
        gr_state = checkpoint['state_dict_R']
    else:
        print("Unknown checkpoint format. Keys:", checkpoint.keys())
        exit(1)

    psnr_av, ssim_av, results = test_state(gt_state, gr_state)
    print("=" * 60)
    print(f">> AVERAGE OVER ALL TESTSETS WITH GT:  PSNR = {psnr_av:.4f} dB  |  SSIM = {ssim_av:.4f}")
    print("=" * 60)
