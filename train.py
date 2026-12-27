import os
import argparse
from solver import Solver

def str2bool(v):
    return v.lower() in ('y', 'yes', 't', 'true', '1')

def get_default_path(local_path, fallback_path):
    if os.path.exists(local_path):
        return local_path
    basename = os.path.basename(local_path.rstrip('/\\'))
    # ==========================================================================
    # [CODE CŨ GIỮ LẠI BẰNG #]:
    # kaggle_input = '/kaggle/input'
    # if os.path.exists(kaggle_input):
    #     for root, dirs, _ in os.walk(kaggle_input):
    #         if basename in dirs:
    #             return os.path.join(root, basename)
    # ==========================================================================
    # [CẬP NHẬT TÁCH 3 DATASET]: Tìm cả thư mục (data/testsets) lẫn file (.pth)
    # và bỏ qua các thư mục con chứa 16k ảnh để dò đường dẫn tức thì (<0.1s).
    kaggle_input = '/kaggle/input'
    skip_dirs = {'transmission_layer', 'reflection_layer', 'blended', 'PostcardDataset', 'SolidObjectDataset', 'WildSceneDataset', 'real20', 'real45'}
    if os.path.exists(kaggle_input):
        for root, dirs, files in os.walk(kaggle_input):
            if basename in dirs:
                return os.path.join(root, basename)
            if basename in files:
                return os.path.join(root, basename)
            dirs[:] = [d for d in dirs if d not in skip_dirs]
    if os.path.exists(fallback_path):
        return fallback_path
    return local_path

parser = argparse.ArgumentParser('RAGNet Fine-Tuning & Training with 7.6k Dataset')

# DATA
parser.add_argument(
    '--ref_syn_dir',
    default=get_default_path('./synthetic', 'G:/_Antigravity_/_RAGNET_/synthetic'),
    help="Path to synthetic training dataset (containing transmission_layer, reflection_layer, blended)"
)

parser.add_argument(
    '--ref_real_dir',
    default=get_default_path('./real', 'G:/_Antigravity_/_RAGNET_/real'),
    help="Path to real training dataset (containing transmission_layer, blended)"
)

parser.add_argument(
    '--syn_mode',
    default='original',
    choices=['original', 'custom', 'spatial', 'phys', 'local', 'mix_local'],   # [v7]: + local, mix_local
    help="Reflection synthesis mode: 'original' (100%% RAGNet paper Gaussian blur) or 'custom' (multi-mode Ghost+Defocus+Glare)"
)

# BACKBONE & PRETRAINED MODEL (WARM-START)
parser.add_argument(
    '--vgg_feature_pretrained_ckpt',
    default=get_default_path('./checkpoint/vgg19-dcbb9e9d.pth', 'G:/_Antigravity_/_RAGNET_/checkpoint/vgg19-dcbb9e9d.pth'),
    help='Path to VGG-19 pretrained checkpoint'
)

# [CODE CŨ GIỮ LẠI BẰNG #]: default='./checkpoint/pretrain.pth'
parser.add_argument(
    '--pretrained_model',
    default=get_default_path('./checkpoint/pretrain.pth', 'G:/_Antigravity_/_RAGNET_/checkpoint/pretrain.pth'),
    help="Path to author's pretrain.pth for warm-start fine-tuning (leave empty '' to train from scratch)"
)

# LOSS CONFIGURATION
parser.add_argument(
    '--use_custom_losses',
    type=str2bool,
    default=True,
    help="Enable enhanced transmission losses (t_aware, t_grad, t_wavelet, t_multiscale)"
)

# CHECKPOINTS & LOGGING
parser.add_argument(
    '--save_model_freq',
    default=1,
    type=int,
    help="Frequency (in epochs) to evaluate testsets and save best checkpoints (default: 1)"
)

parser.add_argument(
    '--patience',
    default=4,
    type=int,
    help="Early stopping patience: number of evaluations without improvement before stopping (default: 4)"
)

parser.add_argument(
    '--max_hours',
    default=-1.0,
    type=float,
    help="Max runtime in hours before graceful stop to avoid Kaggle 12h timeout (-1: auto 11.0h on Kaggle / unlimited locally, 0: unlimited)"
)

parser.add_argument(
    '--print_freq',
    type=int,
    default=50,
    help='Print loss frequency (in steps)'
)

parser.add_argument(
    '--resume_file',
    default='',
    help="Path to checkpoint to resume training from (e.g. ./checkpoint/latest.pth)"
)

# TRAINING HYPERPARAMETERS
parser.add_argument(
    '--lr',
    default=2e-5,
    type=float,
    help="Learning rate for pretrained backbone (fine-tuning recommendation: 2e-5; from scratch: 1e-4)"
)

# [CODE CŨ GIỮ LẠI]: default=1e-4
parser.add_argument(
    '--sacm_lr',
    default=3e-5,
    type=float,
    help="Learning rate for newly added Dual-Head SACM blocks (default: 1e-4)"
)

# [OPT] Lịch học & ổn định huấn luyện
parser.add_argument('--freeze_epochs', default=1, type=int,
                    help='Số epoch đầu chỉ train SACM (phần pretrained đứng yên)')
parser.add_argument('--warmup_steps', default=1000, type=int,
                    help='Số bước warmup tuyến tính cho LR')
parser.add_argument('--lr_min_ratio', default=0.1, type=float,
                    help='Cosine decay về lr * lr_min_ratio ở cuối (2e-5 -> 2e-6)')
parser.add_argument('--clip_norm', default=1.0, type=float,
                    help='Gradient clipping max_norm (0 = tắt)')
parser.add_argument('--d_label_smooth', default=0.9, type=float,
                    help='One-sided label smoothing cho nhãn thật của Discriminator (1.0 = tắt)')

parser.add_argument('--use_sacm', type=str2bool, default=True,
                    help='Bật/tắt SACM (False = bản chỉ thêm loss)')
parser.add_argument('--sacm_version', default='v1', choices=['v1', 'v2'],
                    help='v1 = SACM gốc (nhân C^i) | v2 = SACM+ (cộng logit mask + F_dec + prior R_hat)')
parser.add_argument('--sacm_mask_lr', default=1e-4, type=float,
                    help='[v2] Learning rate riêng cho head_mask (3B dạng cộng logit)')
# [THÊM MỚI - ablation SACM]: đối chứng phép toán trong SACM (TH1 chuẩn: mul+add | TH2: mul+mul/mul2 | TH3: add+add)
parser.add_argument('--sacm_sub_mode', default='mul', choices=['mul', 'add'],
                    help='[ablation SACM] nhánh F_R: mul = F_I - alpha*F_R (chuẩn) | add = F_I - (F_R + beta)')
parser.add_argument('--sacm_mask_mode', default='add', choices=['add', 'mul', 'mul2'],
                    help='[ablation SACM] nhánh mask_e: add = sigmoid(logit+dlogit) (chuẩn) | mul = *sigmoid(dlogit+3) | mul2 = *2*sigmoid(dlogit)')
# [THÊM MỚI - band_rag]: Hướng B (mask theo dải, IDWT trước Partial Conv), Hướng A (mask + Partial Conv theo dải, IDWT trước BN->ReLU), Hướng C (mask khóa rò rỉ + PConv dải trung/cao)
# [CODE CŨ GIỮ LẠI BẰNG #]: parser.add_argument('--band_rag_mode', default='none', choices=['none', 'mask', 'mask_pconv'],
parser.add_argument('--band_rag_mode', default='none', choices=['none', 'mask', 'mask_pconv', 'mask_hpconv', 'mask_residual'],
                    help='[band_rag] none = BandSACM chuẩn | mask = Hướng B | mask_pconv = Hướng A | mask_hpconv = Hướng C | mask_residual = Hướng B + residual theo M̂ sau partial conv')
parser.add_argument('--band_rag_lr', default=1e-4, type=float,
                    help='[band_rag] Learning rate cho nhánh BandRAGBranch (mặt nạ / PConv theo dải)')
parser.add_argument('--taware_lam', default=1.0, type=float,
                    help='Trọng số vùng phản xạ mạnh trong t_aware (1.0 = như cũ)')
# [STAGE 1]: G_R lai CNN + Transformer
parser.add_argument('--use_tb', type=str2bool, default=False,
                    help='Bật khối Transformer (Restormer) ở tầng 1/8 và 1/16 của G_R')
parser.add_argument('--tb_lr', default=1e-4, type=float,
                    help='Learning rate riêng cho khối Transformer của G_R')
parser.add_argument('--tb_blocks', default=1, type=int,
                    help='Số khối Transformer ở mỗi tầng')
# [v4]: tiên nghiệm ngữ nghĩa từ backbone pretrain ImageNet (đóng băng)
parser.add_argument('--use_prior', type=str2bool, default=False,
                    help='Bật nhánh tiên nghiệm ngữ nghĩa (backbone pretrain ImageNet, đóng băng)')
parser.add_argument('--prior_where', default='gt', choices=['gt', 'gr', 'both'],
                    help='gt = decoder G_T (F_dec, nơi inpainting vùng mạnh) | gr = G_R | both')
parser.add_argument('--prior_backbone', default='maxvit', choices=['maxvit', 'convnext'],
                    help='maxvit = MaxViT-T (lai CNN+Transformer) | convnext = ConvNeXt-T')
parser.add_argument('--prior_lr', default=1e-4, type=float, help='Learning rate cho adapter của nhánh tiên nghiệm')
parser.add_argument('--prior_weights', default='',
                    help='Đường dẫn file trọng số backbone (khi Kaggle tắt Internet). Rỗng = timm tự tải')
# [v5]: GIC - hiệu chỉnh cường độ toàn cục ở đầu ra G_T
parser.add_argument('--use_gic', type=str2bool, default=False,
                    help='Bật GIC: T̂ = clamp(a·T̂ + b) với a, b học theo thống kê của I, R̂, T̂')
parser.add_argument('--gic_lr', default=1e-4, type=float, help='Learning rate cho GIC')
parser.add_argument('--gic_use_r', type=str2bool, default=True,
                    help='Dùng thống kê R̂ trong GIC (False = ablation chỉ I, T̂)')
parser.add_argument('--gic_a_range', default=0.2, type=float,
                    help='Biên độ a: a = 1 + range·tanh (0 = chỉ chỉnh độ sáng b)')
parser.add_argument('--gic_b_range', default=0.1, type=float, help='Biên độ b: b = range·tanh')
# [v6]: RRM-G - tinh chỉnh biên độ R̂ theo vùng, đặt giữa G_R và G_T
parser.add_argument('--use_rrm', type=str2bool, default=False,
                    help="Bật RRM-G: R̂' = clamp(g(x)·R̂ + b(x)); G_R luôn đóng băng khi bật")
parser.add_argument('--rrm_stage', default='A', choices=['A', 'B', 'full'],
                    help='A = chỉ train RRM (G_R, G_T đóng băng) | B = train RRM + G_T (G_R vẫn đóng băng) | '
                         'full = train giống hệt quy trình v2 từ pretrain.pth (freeze_epochs đầu chỉ train SACM + RRM, sau đó train toàn bộ)')
parser.add_argument('--rrm_freeze_gr', type=str2bool, default=True,
                    help='Giai đoạn B: True = G_R vẫn đóng băng | False = train chung G_R + RRM + G_T (như phase 2 của paper)')
parser.add_argument('--rrm_g_max', default=4.0, type=float, help='Phạm vi hệ số g ∈ [1/g_max, g_max]')
parser.add_argument('--rrm_b_range', default=0.05, type=float, help='Phạm vi offset b ∈ [-b, b] (0 = bỏ b)')
parser.add_argument('--rrm_loss_on', default='all', choices=['all', 'syn'],
                    help='Tính L_g, L_R trên mọi ảnh (all) hay chỉ ảnh tổng hợp (syn, nơi I − T chính xác)')
parser.add_argument('--check_steps', default=0, type=int,
                    help='>0: cứ N step chấm nhanh Real20 (phát hiện sớm khi mô hình hỏng)')
parser.add_argument('--rrm_lr', default=2e-4, type=float, help='Learning rate cho RRM')
parser.add_argument('--rrm_lam_g', default=0.5, type=float, help='Trọng số L_g (giám sát hệ số g theo g*)')
parser.add_argument('--rrm_lam_r', default=0.1, type=float, help="Trọng số L_R (L1 giữa pool(R̂') và pool(I − T))")
# [v7]: dữ liệu - phản xạ cục bộ + hiệu ứng kính
# [v9]: SACM theo dải tần + M̂ điều khiển trong/ngoài
parser.add_argument('--v9', type=str2bool, default=False, help='[v9] Bật SACM theo dải tần (cần --sacm_version v2)')
parser.add_argument('--band_cfg', default='3320', type=str, help='[v9] Số dải cho (upy4, upy3, upy2, upy1): 3 = Haar 2 tầng, 2 = 1 tầng, 0 = không chia')
parser.add_argument('--use_rgain', type=str2bool, default=False, help='[v10] hiệu chỉnh biên độ R̂ theo dải trước G_T')
parser.add_argument('--rgain_lr', default=1e-4, type=float, help='[v10] lr của RGain')
parser.add_argument('--rgain_lam', default=0.01, type=float, help='[v10] trọng số λ·mean|log s|')
parser.add_argument('--rgain_ll_max', default=4.0, type=float, help='[v10] trần hệ số dải LL3')
parser.add_argument('--rgain_ll_min', default=0.25, type=float, help='[v10] sàn hệ số dải LL3')
parser.add_argument('--strong_lam', default=0.0, type=float,
                    help='[v9s] Trọng số loss T trong VÙNG MẠNH (0 = tắt). L = λ·Σ S|T̂−T| / (C·max(ΣS, nmin·HW))')
parser.add_argument('--strong_lo', default=0.06, type=float, help='[v9s] S = 0 khi lowpass|I−T| <= lo')
parser.add_argument('--strong_hi', default=0.14, type=float, help='[v9s] S = 1 khi lowpass|I−T| >= hi (eval dùng ngưỡng 0.10)')
parser.add_argument('--strong_sigma', default=3.0, type=float, help='[v9s] σ Gaussian làm mượt |I−T| (giống eval)')
parser.add_argument('--strong_nmin', default=0.05, type=float,
                    help='[v9s] sàn mẫu số (tỉ lệ diện tích) -> vùng mạnh quá nhỏ không bị phóng đại trọng số')
parser.add_argument('--use_strength', type=str2bool, default=False,
                    help='[v11] Bản đồ độ đậm S (G_R: Strength head + FiLM z3, z2; G_T: S̃·A_S trong BandSACM). Cần --use_rlh True --v9 True')
parser.add_argument('--strength_lr', default=1e-4, type=float, help='[v11] lr của Strength head + FiLM')
parser.add_argument('--strength_lam', default=1.0, type=float, help='[v11] trọng số L_S = L1(S, S*)')
parser.add_argument('--strength_loss', default='l1', choices=['l1', 'balanced'],
                    help="[v11b] loss của S: 'l1' (v11) | 'balanced' = ½(L1 vùng S*>=0.05 + L1 vùng S*<0.05)")
parser.add_argument('--strength_norm', default=0.3, type=float, help='[v11b] thang S̃ = clamp(S / norm) trong BandSACM (v11: 0.3)')
parser.add_argument('--strength_init', default=0.05, type=float, help='[v11b] giá trị khởi tạo của S (v11: 0.05)')
parser.add_argument('--clean_gate', type=str2bool, default=False,
                    help='[v12] Cổng sạch trong BandSACM: F_diff = F_I − z·α·F_R, z = σ(c + a·S̃ + w·M̂) (khởi tạo z = 1 = v11b)')
parser.add_argument('--gate_lr', default=2e-3, type=float, help='[v12] lr của tham số cổng sạch')
parser.add_argument('--band_gate', type=str2bool, default=True, help='[v9] Bật g_b (mức tin theo dải)')
parser.add_argument('--mgate', type=str2bool, default=False,
                    help='[v9gM] α, g, dlogit chỉ lệch khỏi RAGNet theo tỉ lệ M̂ (vùng sạch = RAGNet)')
parser.add_argument('--use_trate', type=str2bool, default=False,
                    help='[v9gT] Prompt tỉ lệ truyền (I ≈ a·T + b theo kênh) điều chỉnh 4 khối decoder G_T')
parser.add_argument('--trate_lam', type=float, default=1.0, help='[v9gT] Hệ số loss nhãn tỉ lệ truyền')
parser.add_argument('--trate_lr', type=float, default=1e-4, help='[v9gT] lr nhóm trate')
parser.add_argument('--band_dc', type=str2bool, default=False,
                    help='[v9gD] Giữ DC dải LL của BandSACM = mean(F_I − F_R) (α, g chỉ phân bố lại theo vị trí)')
parser.add_argument('--local_bg', default=0.0, type=float, help='[v8.1] Xác suất mẫu local có thêm nền phản xạ yếu phủ cả ảnh')
parser.add_argument('--local_prob', default=0.5, type=float,
                    help="syn_mode=mix_local: tỉ lệ mẫu phản xạ cục bộ (phần còn lại theo cách gốc)")
parser.add_argument('--use_hfd', type=str2bool, default=False, help='[HF] nhanh chi tiet tan so cao trong G_R')
parser.add_argument('--hf_lam', default=0.0, type=float, help='[HF] trong so loss cao tan tren R_hat (nhanh syn); 0 = tat')
parser.add_argument('--hfd_sigma', default=2.0, type=float, help='[HF] sigma Gauss tach cao tan')
parser.add_argument('--hfd_lr', default=1e-4, type=float, help='[HF] lr cua nhanh cao tan')
# [v13]: B2 nhánh ngữ nghĩa ConvNeXt-T (đóng băng) song song VGG; B3 đường tắt sâu -> mịn trong decoder
parser.add_argument('--use_sem', type=str2bool, default=False, help='[v13 B2] ConvNeXt-T song song encoder (G_R hai chiều, G_T một chiều)')
parser.add_argument('--sem_lr', default=1e-4, type=float, help='[v13 B2] lr của bộ hợp nhất / adapter')
parser.add_argument('--sem_weights', default='', type=str, help='[v13 B2] file trọng số convnext_tiny.fb_in1k (khi Kaggle tắt Internet)')
parser.add_argument('--use_dsc', type=str2bool, default=False, help='[v13 B3] đường tắt sâu -> mịn trong decoder G_R và G_T')
# [THÊM MỚI - v13b]: thêm tùy chọn B2-deep, B2-noV, và train_only (2 giai đoạn)
parser.add_argument('--sem_deep', type=str2bool, default=False, help='[v13 B2-deep] dùng thêm stage3 ConvNeXt (1/32): -> x5 và vào pyramid nhánh dọc')
parser.add_argument('--sem_vertical', type=str2bool, default=True, help='[v13 B2-noV] False = bỏ nhánh dọc của B2 (chỉ giữ trao đổi ngang)')
parser.add_argument('--train_only', default='', type=str, help='[v13 A] chỉ train các nhóm tham số này (vd: dsc), mọi thứ khác đóng băng')
parser.add_argument('--dsc_zm', type=str2bool, default=False, help='[v13 B3z] đường tắt trung bình 0 (chỉ mang cấu trúc, không mang độ sáng)')
parser.add_argument('--dsc_mgate', type=str2bool, default=False, help='[v13 B3m] khoá đường tắt G_T theo M̂ (chỉ cộng ở vùng phản xạ)')
parser.add_argument('--dsc_lr', default=1e-4, type=float, help='[v13 B3] lr của đường tắt')
parser.add_argument('--syn_cfg', type=str, default='',
                    help='[v12] hieu chinh tong hop, vd "base_sigma=0.5,3;base_scale=0.15,0.8;local_s=0.1,0.6;local_sigma=0,3"')
parser.add_argument('--glass_atten', type=str2bool, default=False,
                    help='Áp I = a·T + R (a ∈ [0.88, 1.0]) cho phần tổng hợp theo cách gốc')
# [v8]: RLH - đầu định vị phản xạ trên G_R, M̂ vào SACM+ v2
parser.add_argument('--use_rlh', type=str2bool, default=False, help='Bật RLH (cần --sacm_version v2)')
parser.add_argument('--rlh_lr', default=1e-4, type=float, help='Learning rate cho RLH')
parser.add_argument('--rlh_lam', default=0.1, type=float, help='Trọng số L_loc')
parser.add_argument('--rlh_loss_on', default='all', choices=['all', 'syn', 'real'], help='L_loc tính trên mẫu nào')
parser.add_argument('--rlh_lo', default=0.02, type=float, help='Nhãn vị trí: lowpass(R) <= lo -> 0')
parser.add_argument('--rlh_hi', default=0.10, type=float, help='Nhãn vị trí: lowpass(R) >= hi -> 1')
parser.add_argument('--rlh_lap', type=str2bool, default=False, help='[RLH v2] nhánh Laplacian học được lấy thẳng từ ảnh vào I')
parser.add_argument('--rlh_label', default='cur', choices=['cur', 's03', 'maxrf', 'union', 'band2'],
                    help="[RLH v2] nhãn RLH: cur (v8) | s03 | maxrf | union = max(s03, maxrf) | band2 = [L̂ MaxRF dải H, Ŝ cường độ] định tuyến theo dải (v9gB)")
parser.add_argument('--rlh_norm', default=0.3, type=float, help='[RLH v2] thang chuẩn hóa cho s03 và mật độ MaxRF')
parser.add_argument('--maxrf_delta', default=0.02, type=float, help='[RLH v2] MaxRF: |∇I| > |∇T| + δ')
parser.add_argument('--real_ratio', default=0.3, type=float,
                    help='Tỉ lệ lấy mẫu ảnh thật trong FusionDataset (gốc 0.3)')
parser.add_argument('--seed', default=42, type=int, help='Random seed')

parser.add_argument(
    '--load_workers',
    default=4,
    type=int,
    help="Number of workers to load data"
)   

parser.add_argument(
    '--batch_size',
    default=1,
    type=int,
    help="Batch size (paper default: 1)"
)

parser.add_argument(
    '--samples_per_epoch',
    type=int,
    default=None,
    help='Override the number of fused training samples per epoch',
)

parser.add_argument(
    '--start_epoch',
    type=int,
    default=0,
    help="Start epoch of training"
)

parser.add_argument(
    '--num_epochs',
    type=int,
    default=15,
    help="Total epochs for fine-tuning (default: 15 epochs)"
)

parser.add_argument(
    '--gpu',
    default='0',
    help="CUDA GPU ID (default: 0)"
)

def main():
    args = parser.parse_args()
    if args.samples_per_epoch is not None and args.samples_per_epoch <= 0:
        parser.error('--samples_per_epoch must be positive')
    # [OPT]: cố định seed để hai lần chạy so sánh công bằng
    import random, numpy as np, torch
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    is_finetune = bool(args.pretrained_model and os.path.exists(args.pretrained_model))

    print("=" * 65)
    print("RAGNet FINE-TUNING PIPELINE (7.6k Dataset + Custom Losses)")
    print("=" * 65)
    print(f"Mode           : {'FINE-TUNING (Warm-start from pretrain.pth)' if is_finetune else 'TRAINING FROM SCRATCH'}")
    print(f"Pretrained ckpt: {args.pretrained_model if is_finetune else 'None'}")
    print(f"Synthetic data : {args.ref_syn_dir}")
    print(f"Real data      : {args.ref_real_dir}")
    print(f"Synthesis Mode : {args.syn_mode} ({'100% RAGNet Paper Original Gaussian Blur' if args.syn_mode == 'original' else ('Gốc + cường độ phản xạ theo vùng α(x) [v6]' if args.syn_mode == 'spatial' else ('Vật lý: tuyến tính + Fresnel + defocus + ghost [v6]' if args.syn_mode == 'phys' else 'Multi-mode Ghost+Defocus+Glare'))})")
    print(f"Enhanced Losses: {args.use_custom_losses} (t_aware + t_grad + t_wavelet + t_multiscale)")
    print(f"Batch size     : {args.batch_size}")
    print(f"Learning rate  : {args.lr} (Base) | {args.sacm_lr} (SACM Dual-Head)")
    print(f"Total epochs   : {args.num_epochs}")
    print(f"SACM version   : {args.sacm_version} | mask lr: {args.sacm_mask_lr} | t_aware lambda: {args.taware_lam}")
    print(f"G_R Transformer: {args.use_tb} | tb lr: {args.tb_lr} | blocks/tầng: {args.tb_blocks}")
    print(f"Semantic prior : {args.use_prior} | where: {args.prior_where} | backbone: {args.prior_backbone} | lr: {args.prior_lr}")
    print(f"GIC            : {args.use_gic} | lr: {args.gic_lr} | dùng R̂: {args.gic_use_r} | a±{args.gic_a_range} | b±{args.gic_b_range}")
    print(f"RRM-G (v6)     : {args.use_rrm} | stage: {args.rrm_stage} | lr: {args.rrm_lr} | λ_g: {args.rrm_lam_g} | λ_R: {args.rrm_lam_r}")
    print(f"v7 data        : syn_mode={args.syn_mode} | local_prob={args.local_prob} | glass_atten={args.glass_atten} | local_bg={args.local_bg}")
    print(f"v12 syn_cfg    : {args.syn_cfg or '(mac dinh - ban goc)'}")
    # [CODE CŨ GIỮ LẠI BẰNG #]: print(f"v13 B2 sem     : {args.use_sem} (lr {args.sem_lr}, weights {args.sem_weights or 'timm tự tải'}) | B3 dsc: {args.use_dsc} (lr {args.dsc_lr})")
    print(f"v13 B2 sem     : {args.use_sem} (lr {args.sem_lr}, weights {args.sem_weights or 'timm tự tải'}) | B3 dsc: {args.use_dsc} (zm={args.dsc_zm}, mgate={args.dsc_mgate}, lr {args.dsc_lr})")
    print(f"v9             : {args.v9} | band_cfg: {args.band_cfg} | band_gate: {args.band_gate} | band_dc: {args.band_dc} | trate: {args.use_trate} | mgate: {args.mgate}")
    print(f"band_rag       : {args.band_rag_mode} | band_rag_lr: {args.band_rag_lr}")   # [THÊM MỚI - band_rag]
    print(f"v11 độ đậm S   : {args.use_strength} | lr: {args.strength_lr} | λ_S: {args.strength_lam} | "
          f"loss: {args.strength_loss} | norm: {args.strength_norm} | init: {args.strength_init}")
    print(f"v12 cổng sạch  : {args.clean_gate} | gate_lr: {args.gate_lr}")
    print(f"v9s strong loss: λ={args.strong_lam} | S ramp lowpass|I−T| {args.strong_lo}->{args.strong_hi} (σ={args.strong_sigma}) | sàn {args.strong_nmin}")
    print(f"v10 RGain      : {args.use_rgain} | lr: {args.rgain_lr} | λ: {args.rgain_lam} | LL3 x[{args.rgain_ll_min}, {args.rgain_ll_max}]")
    print(f"RLH (v8)       : {args.use_rlh} | lr: {args.rlh_lr} | λ_loc: {args.rlh_lam} | loss on: {args.rlh_loss_on} | nhãn lo/hi: {args.rlh_lo}/{args.rlh_hi}")
    print(f"Use SACM       : {args.use_sacm} | Freeze epochs: {args.freeze_epochs} | Real ratio: {args.real_ratio} | Seed: {args.seed}")
    print(f"Eval frequency : Every {args.save_model_freq} epoch(s)")
    print(f"Early Stopping : Patience = {args.patience} epochs")
    max_h_str = "Auto (11.0h on Kaggle / Unlimited locally)" if args.max_hours < 0 else ("Unlimited" if args.max_hours == 0 else f"{args.max_hours:.1f}h")
    print(f"Kaggle Guard   : Max runtime = {max_h_str}")
    print(f"Resume file    : {args.resume_file if args.resume_file else 'None'}")
    print("=" * 65)
    
    solver = Solver(args) 
    solver.train_model()

if __name__ == '__main__':
    main()
