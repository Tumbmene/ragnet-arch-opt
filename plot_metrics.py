import os
import csv
import tempfile

os.environ.setdefault('MPLCONFIGDIR', os.path.join(tempfile.gettempdir(), 'matplotlib_cache'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASELINE = {
    'real20': (22.9472, 0.7930),
    'sir_wild': (25.5264, 0.8804),
    'sir_solid': (26.1478, 0.9025),
    'sir_postcard': (23.6661, 0.8792),
    'avg': (24.8988, 0.8856),
}

def plot_training_metrics(csv_path='./checkpoint/training_metrics.csv', output_dir='./checkpoint'):
    if not os.path.isfile(csv_path):
        return None

    rows = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    if not rows:
        return None

    os.makedirs(output_dir, exist_ok=True)

    def extract_series(col_name):
        x, y = [], []
        for r in rows:
            val = r.get(col_name, '').strip()
            if val != '':
                try:
                    x.append(int(r['epoch']))
                    y.append(float(val))
                except ValueError:
                    pass
        return x, y

    ep_g, val_g = extract_series('g_loss')
    _, val_d = extract_series('d_loss')
    _, val_extra = extract_series('extra_loss')

    ep_p, val_avg_p = extract_series('avg_psnr')
    _, val_avg_s = extract_series('avg_ssim')

    _, val_r20_p = extract_series('real20_psnr')
    _, val_wild_p = extract_series('wild_psnr')
    _, val_solid_p = extract_series('solid_psnr')
    _, val_post_p = extract_series('postcard_psnr')

    # Apply professional styling
    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
    plt.rcParams['axes.edgecolor'] = '#94a3b8'
    plt.rcParams['axes.linewidth'] = 0.8

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=140)
    fig.patch.set_facecolor('#ffffff')

    # -------------------------------------------------------------
    # Subplot 1: Loss Curves
    # -------------------------------------------------------------
    ax_loss = axes[0, 0]
    if ep_g and val_g:
        ax_loss.plot(ep_g, val_g, 'o-', color='#dc2626', linewidth=1.8, markersize=3, label='Generator Loss ($G_{loss}$)')
    if val_d:
        ax_loss.plot(ep_g, val_d, 's--', color='#2563eb', linewidth=1.5, markersize=3, label='Discriminator Loss ($D_{loss}$)')
    if val_extra and any(v > 1e-5 for v in val_extra):
        ax_loss.plot(ep_g, val_extra, '^-.', color='#059669', linewidth=1.5, markersize=3, label='Extra Transmission Loss')

    ax_loss.set_title("Training Loss Convergence", fontsize=12, fontweight='bold', pad=8)
    ax_loss.set_xlabel("Epoch", fontsize=10)
    ax_loss.set_ylabel("Loss Value", fontsize=10)
    ax_loss.grid(True, linestyle=':', alpha=0.6)
    ax_loss.legend(frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1', fontsize=9)

    # -------------------------------------------------------------
    # Subplot 2: Average PSNR vs Author Baseline
    # -------------------------------------------------------------
    ax_psnr = axes[0, 1]
    baseline_psnr = BASELINE['avg'][0]
    if ep_p and val_avg_p:
        ax_psnr.plot(ep_p, val_avg_p, 'o-', color='#0284c7', linewidth=2.0, markersize=4, label='Fine-tuned Avg PSNR')
        best_p = max(val_avg_p)
        best_p_idx = val_avg_p.index(best_p)
        best_p_ep = ep_p[best_p_idx]
        ax_psnr.scatter([best_p_ep], [best_p], color='#e11d48', s=80, zorder=5, label=f'Best: {best_p:.4f} dB (Ep {best_p_ep})')
        ax_psnr.annotate(f"Best: {best_p:.2f} dB", (best_p_ep, best_p),
                         textcoords="offset points", xytext=(0, 8), ha='center',
                         fontsize=9, fontweight='bold', color='#be123c')

    ax_psnr.axhline(baseline_psnr, color='#dc2626', linestyle='--', linewidth=1.6, alpha=0.85,
                    label=f"Author's pretrain.pth ({baseline_psnr:.2f} dB)")
    ax_psnr.set_title("Average PSNR vs Author's Baseline", fontsize=12, fontweight='bold', pad=8)
    ax_psnr.set_xlabel("Epoch", fontsize=10)
    ax_psnr.set_ylabel("PSNR (dB)", fontsize=10)
    ax_psnr.grid(True, linestyle=':', alpha=0.6)
    ax_psnr.legend(frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1', fontsize=9)

    # -------------------------------------------------------------
    # Subplot 3: Average SSIM vs Author Baseline
    # -------------------------------------------------------------
    ax_ssim = axes[1, 0]
    baseline_ssim = BASELINE['avg'][1]
    if ep_p and val_avg_s:
        ax_ssim.plot(ep_p, val_avg_s, 's-', color='#7c3aed', linewidth=2.0, markersize=4, label='Fine-tuned Avg SSIM')
        best_s = max(val_avg_s)
        best_s_idx = val_avg_s.index(best_s)
        best_s_ep = ep_p[best_s_idx]
        ax_ssim.scatter([best_s_ep], [best_s], color='#e11d48', s=80, zorder=5, label=f'Best: {best_s:.4f} (Ep {best_s_ep})')
        ax_ssim.annotate(f"Best: {best_s:.4f}", (best_s_ep, best_s),
                         textcoords="offset points", xytext=(0, 8), ha='center',
                         fontsize=9, fontweight='bold', color='#be123c')

    ax_ssim.axhline(baseline_ssim, color='#dc2626', linestyle='--', linewidth=1.6, alpha=0.85,
                    label=f"Author's pretrain.pth ({baseline_ssim:.4f})")
    ax_ssim.set_title("Average SSIM vs Author's Baseline", fontsize=12, fontweight='bold', pad=8)
    ax_ssim.set_xlabel("Epoch", fontsize=10)
    ax_ssim.set_ylabel("SSIM", fontsize=10)
    ax_ssim.grid(True, linestyle=':', alpha=0.6)
    ax_ssim.legend(frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1', fontsize=9)

    # -------------------------------------------------------------
    # Subplot 4: Individual Testsets PSNR Progression
    # -------------------------------------------------------------
    ax_sets = axes[1, 1]
    testsets_info = [
        ('Real20', val_r20_p, '#059669', 'o-'),
        ('SIR-Wild', val_wild_p, '#d97706', 's-'),
        ('SIR-Solid', val_solid_p, '#2563eb', '^-'),
        ('SIR-Postcard', val_post_p, '#db2777', 'd-')
    ]
    for name, series, clr, ls in testsets_info:
        if ep_p and series and len(series) == len(ep_p):
            ax_sets.plot(ep_p, series, ls, color=clr, linewidth=1.6, markersize=3.5, label=name)

    ax_sets.set_title("Individual Testsets PSNR Progression", fontsize=12, fontweight='bold', pad=8)
    ax_sets.set_xlabel("Epoch", fontsize=10)
    ax_sets.set_ylabel("PSNR (dB)", fontsize=10)
    ax_sets.grid(True, linestyle=':', alpha=0.6)
    ax_sets.legend(frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1', fontsize=9)

    fig.suptitle("RAGNet Fine-Tuning Performance Dashboard", fontsize=15, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    dashboard_path = os.path.join(output_dir, 'summary_dashboard.png')
    fig.savefig(dashboard_path, dpi=140)
    plt.close(fig)

    return dashboard_path

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Plot RAGNet Training Metrics")
    parser.add_argument('--csv_path', default='./checkpoint/training_metrics.csv', help="Path to training_metrics.csv")
    parser.add_argument('--output_dir', default='./checkpoint', help="Directory to save generated plots")
    args = parser.parse_args()

    saved_path = plot_training_metrics(args.csv_path, args.output_dir)
    if saved_path:
        print(f">> [SUCCESS] Generated dashboard: {saved_path}")
    else:
        print(">> [NOTICE] No metrics found or CSV empty yet.")
