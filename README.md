# RAGNet Architecture Optimization (`ragnet-arch-opt`)

Single Image Reflection Removal (SIRR) built on the two-stage **RAGNet** architecture (*"Two-Stage Single Image Reflection Removal with Reflection-Aware Guidance"*), extended with spatial/frequency-band feature calibration, reflection localization, semantic priors, and evaluation tooling.

---

## Repository Structure

```text
ragnet-arch-opt/
├── train.py              # Main training / fine-tuning entry point & CLI arguments
├── solver.py             # Training loop, losses, optimizer groups, LR schedule, early stopping
├── test.py               # Standard benchmark evaluation (Real20, Real45, SIR^2)
├── eval_compare.py       # Side-by-side checkpoint comparison, region PSNR, Wilcoxon test, TTA
├── models/               # Network architectures & pluggable modules
│   ├── GR.py             # Stage 1: Reflection estimation network (G_R)
│   ├── GT.py             # Stage 2: Transmission reconstruction network (G_T) + SACM / SACM+
│   ├── band_sacm.py      # Haar DWT frequency-band SACM (BandSACM) & BandRAGBranch
│   ├── rlh.py            # Reflection Location Head (RLH) producing reflection mask M̂
│   ├── rrm.py            # Region-wise Reflection Refinement Module (RRM-G)
│   ├── rgain.py          # Frequency-band amplitude calibration for R̂ (RGain)
│   ├── gic.py            # Global Intensity Calibration (GIC) at G_T output
│   ├── semfuse.py        # Parallel ConvNeXt-T semantic fusion (B2) & decoder shortcuts (B3)
│   ├── semantic_prior.py # Frozen ImageNet backbone prior (MaxViT-T / ConvNeXt-T)
│   ├── strength.py       # Reflection strength map head & FiLM modulation (S)
│   ├── trate.py          # Transmission rate prompt module
│   ├── hfd.py            # High-frequency detail branch for G_R
│   ├── transformer_block.py # Restormer-style Transformer block for G_R (1/8, 1/16)
│   └── encoder_build.py  # VGG-19 encoder builder
├── data/
│   └── dataset.py        # MyDataset & FusionDataset (synthetic + real mixing)
├── utils/
│   ├── utils.py          # Reflection synthesis modes (original, spatial, phys, local, custom)
│   ├── padding.py        # Reflection-padded Conv2d helpers
│   └── index.py          # PSNR / SSIM metrics
├── diagrams/             # Architecture diagrams (.drawio)
└── scripts/              # Standalone diagnostic & ablation scripts
```

---

## Key Architectural Extensions

| Module / Feature | File | Flag(s) | Summary |
| :--- | :--- | :--- | :--- |
| **SACM / SACM+** | `models/GT.py` | `--use_sacm`, `--sacm_version v1\|v2` | Dual-head spatial calibration ($\alpha$) and mask confidence ($C^i$ or additive mask logit) using multi-scale depthwise convolutions (`d=1, d=3`). |
| **BandSACM** | `models/band_sacm.py` | `--v9 True --band_cfg 3320` | Splits features with parameter-free Haar DWT (`levels=1, 2`) so each frequency band has its own $\alpha_b, g_b$ and inside/outside reflection heads driven by $\hat{M}$. |
| **BandRAGBranch** | `models/band_sacm.py` | `--band_rag_mode mask\|mask_pconv\|mask_hpconv\|mask_residual` | Band-wise reflection masking / Partial Conv / residual gating inside `BandSACM`. |
| **Clean Gate** | `models/band_sacm.py` | `--clean_gate True` | Per-channel clean-region gate $z_b \in [0, 1]$ allowing subtraction to shut off cleanly in reflection-free regions. |
| **RLH** | `models/rlh.py` | `--use_rlh True` | Reflection Location Head on `G_R` decoder supervised on both synthetic and real images, feeding $\hat{M}$ into `SACM+` / `BandSACM`. |
| **SemFuse & DSC** | `models/semfuse.py` | `--use_sem True`, `--use_dsc True` | Frozen ConvNeXt-T parallel semantic branch (`B2`) and deep-to-fine decoder shortcuts (`B3`). |
| **Semantic Prior** | `models/semantic_prior.py` | `--use_prior True` | Frozen MaxViT-T / ConvNeXt-T prior injected into `G_T` and/or `G_R`. |
| **RRM-G / RGain / GIC** | `models/rrm.py`, `rgain.py`, `gic.py` | `--use_rrm`, `--use_rgain`, `--use_gic` | Intermediate reflection amplitude/band calibration and global output intensity calibration. |
| **G_R Transformer & HFD** | `models/transformer_block.py`, `hfd.py` | `--use_tb True`, `--use_hfd True` | Restormer blocks at `1/8`, `1/16` scales and high-frequency detail branch in `G_R`. |
| **Strength & TRate** | `models/strength.py`, `trate.py` | `--use_strength True`, `--use_trate True` | Reflection strength map $S$ (FiLM + `BandSACM` modulation) and transmission rate prompt. |

---

## Requirements

- Python 3.10+
- PyTorch + torchvision (CUDA recommended)
- `opencv-python`, `numpy`, `scipy` (for `eval_compare.py` Wilcoxon test)
- `timm` (required when using `--use_sem True` or `--use_prior True`)

Pretrained weights expected by default (auto-discovered in `./checkpoint` or `/kaggle/input`):
- `vgg19-dcbb9e9d.pth` (VGG-19 perceptual/encoder backbone)
- `pretrain.pth` (RAGNet warm-start checkpoint, optional when training from scratch)

---

## Dataset Layout

```text
synthetic/
├── transmission_layer/
├── reflection_layer/
└── blended/

real/
├── transmission_layer/
└── blended/

testsets/
├── real20/              # transmission_layer/, blended/
├── real45/              # blended/ (optional)
├── WildSceneDataset/    # withgt/ or direct
├── PostcardDataset/
└── SolidObjectDataset/
```

Data synthesis modes (`--syn_mode`):
- `original`: RAGNet paper Gaussian blur ($\sigma \in [2.0, 5.0]$) + linear blending + $1.3\times$ overexposure control.
- `custom`: Multi-mode reflection synthesis (55% defocus, 30% energy-conserving ghost reflection, 15% soft diffuse glare).
- `spatial` / `phys` / `local` / `mix_local`: Spatially varying, physical Fresnel, or localized reflection synthesis (tunable via `--syn_cfg`).

---

## Usage

### 1. Fine-Tuning (Warm-Start from `pretrain.pth`)
```bash
python train.py \
  --num_epochs 15 \
  --lr 2e-5 \
  --sacm_lr 3e-5 \
  --save_model_freq 1 \
  --patience 4
```

### 2. Training Band-SACM + RLH + Clean Gate (Example)
```bash
python train.py \
  --sacm_version v2 \
  --use_rlh True \
  --v9 True \
  --band_cfg 3320 \
  --band_rag_mode mask_residual \
  --clean_gate True \
  --num_epochs 15
```

### 3. Resume Training
```bash
python train.py --resume_file ./checkpoint/latest.pth
```

### 4. Evaluate a Checkpoint
```bash
python test.py --ckpt_path ./checkpoint/best_psnr.pth --testsets_dir ./testsets
```

### 5. Compare Checkpoints (`eval_compare.py`)
```bash
python eval_compare.py \
  --ckpt_pretrain ./checkpoint/pretrain.pth \
  --ckpt_sacm ./checkpoint/best_psnr.pth \
  --out_dir ./eval_out \
  --tta 1
```
Outputs `per_image.csv`, `summary.csv` (overall + strong/edge/weak region PSNR), `wilcoxon.txt`, and optional visual comparisons (`images/`, `maps/`).
