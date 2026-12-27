# RAGNet Fine-Tuning Pipeline (7.6k Dataset)
Implementation of **"Two-Stage Single Image Reflection Removal with Reflection-Aware Guidance"** with fine-tuning, enhanced losses, and early stopping.

This codebase is configured to **warm-start fine-tune from `pretrain.pth` (24.90 dB baseline)** on your **7,643 synthetic pairs + 109 real images** for ~10–15 epochs.

---

## What Was Enhanced

1. **Multi-Mode Reflection Data Synthesis (`utils/utils.py`)**:
   * Mode 1 (55%): Physical defocus reflection ($\sigma \in [1.5, 5.0]$)
   * Mode 2 (30%): Energy-conserving **Ghost Reflection** simulation ($\Delta x, \Delta y \in [-7, 7]$, $w_{ghost} \in [0.18, 0.35]$)
   * Mode 3 (15%): Soft diffuse glare ($\sigma \in [5.0, 9.0]$)
2. **Enhanced Transmission Guidance Losses (`solver.py`)**:
   * `t_aware`: Reflection-aware L1 loss penalizing high-reflection regions ($30\%$)
   * `t_grad`: Gradient loss preserving sharp edges, text, and barcodes ($5\%$)
   * `t_wavelet`: 2D Haar wavelet subband energy loss ($5\%$)
   * `t_multiscale`: Multi-scale spatial L1 loss ($10\%$)
   * Standard `t_l1`: Pixel-level transmission L1 loss ($20\%$)
3. **Warm-Start from `pretrain.pth` & Early Stopping (`train.py` & `solver.py`)**:
   * Starts directly at the author's **24.90 dB** baseline.
   * Fine-tunes with a stable learning rate (`lr = 2e-5`) over 10–15 epochs (~1.5–2.5 hours on RTX 5060).
   * **Early Stopping (`--patience 4`)**: Automatically stops training if validation metrics do not improve for 4 consecutive evaluations, preventing overfitting and saving GPU time.
   * **Full Testset Results Breakdown**: Evaluates and displays individual PSNR/SSIM for all 4 testsets (`Real20`, `SIR-Wild`, `SIR-Solid`, `SIR-Postcard`) compared with the author's baseline, and logs full history into `checkpoint/training_metrics.csv`.
   * Automatically saves `checkpoint/best_psnr.pth` whenever the model beats the author's benchmark!

---

## Commands to Run

### 1. Start Fine-Tuning with Early Stopping:
```bash
python train.py --num_epochs 15 --lr 2e-5 --save_model_freq 1 --patience 4
```

### 2. Resume Fine-Tuning (if interrupted):
```bash
python train.py --resume_file ./checkpoint/latest.pth
```

### 3. Evaluate Any Checkpoint:
```bash
python test.py --ckpt_path ./checkpoint/best_psnr.pth
```

---
## v8 — RLH (Reflection Location Head)
- `models/rlh.py`: đầu định vị phản xạ trên decoder G_R (z3 1/4 + z1 1/1, ~34K tham số), nhãn vị trí kiểu MaxRF
  (ảnh tổng hợp: từ gt_r; ảnh thật: từ I − â·T), loss BCE + Dice.
- G_R có giám sát trên **ảnh thật** lần đầu (qua L_loc); M̂ (detach) là kênh prior thứ 4 của SACM+ v2 ở 4 tầng G_T.
- Bật: `--use_rlh True` (cần `--sacm_version v2`). Tham số: `--rlh_lam 0.1 --rlh_lr 1e-4 --rlh_loss_on all --rlh_lo 0.02 --rlh_hi 0.10`.
- `diag_loc.py`: xem nhãn vị trí (và M̂ nếu có checkpoint) trước/sau khi train.

---
## v9 — SACM theo dải tần + M̂ điều khiển trong/ngoài (nền: v8.4)
- `models/band_sacm.py`: `BandSACM` (Haar 1–2 tầng, thân SACM chung, head α_b/g_b/dlogit, head H1 ở đúng độ phân giải),
  `parse_band_cfg`, `detect_v9`.
- upy1: SACMv2 không gian + head ngoài (`head_alpha_out`, `head_mask_out`); upy2: 2 dải; upy3, upy4: 3 dải (mặc định `3320`).
- α_b = 1 + 0,5·tanh(M̂·A_trong + (1−M̂)·A_ngoài); g_b = 2·σ(M̂·G_trong + (1−M̂)·G_ngoài); D_b = g_b·(F_I,b − α_b·F_R,b);
  F_diff = IDWT(D); dlogit (trong/ngoài) cộng vào logit mask_e của MASK_GENE gốc; mask_d giữ nguyên.
- Prior: r(R̂) + M̂ trung bình + M̂ max (5 kênh).
- Mọi head khởi tạo 0 -> đầu ra trùng v8.4 ở bước 0 (đo được lệch < 1e-6). ~0,81M tham số thêm.
- Cờ: `--v9 True --band_cfg 3320 --band_gate True` (ablation: `--band_cfg 3300`, `--band_gate False`).

## v12 — Cổng sạch trong BandSACM (trên nền v11b)

- `models/band_sacm.py`: `D_b = g_b·(F_I,b − z_b·α_b·F_R,b)`, `z_b = σ(c_b + a_b·S̃ + w_b·M̂)·(1 + e^{-3})` theo từng kênh,
  ở mỗi dải (thấp, giữa/cao, H1). Khởi tạo `c = 3, a = w = 0` → `z = 1`, trùng v11b ở bước 0 (đã kiểm: sai khác 0.0).
  Vùng sạch: `z → 0` = tắt hẳn phép trừ (α ∈ [0.5, 1.5] không làm được). 3.264 tham số, chỉ ở upy2–upy4 (upy1 là SACM không gian).
- Train: `--clean_gate True --gate_lr 2e-3` (nhóm lr riêng `gate`), còn lại giữ nguyên cấu hình v11b.
- Log mới: `cổng z (sạch/phản xạ): ... | c = ...` dưới mỗi dòng `dải (α/g)`.
- Eval: `--ckpt_v12`; `detect_v9` tự nhận cổng (khoá `.sacm.gate_p`), checkpoint cũ vẫn nạp đúng.
- Thử không cần train: `--s_modes sn0.2,sn0.3,st0.03,sn0.15st0.03` (sn = thang S̃, st = ngưỡng mềm S̃ = (S − st)/thang),
  áp cho mọi model có nhánh S (v11, v11b, v12).
