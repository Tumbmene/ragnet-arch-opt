import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    plt.rcParams["font.family"] = ["DejaVu Sans", "Arial", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    colors = {
        "RAGNet gốc": "#6c7a89",
        "Đối chứng (Loss gốc)": "#95a5a6",
        "Loss mới (L_ours)": "#5db7e8",
        "SACM+": "#4a90d9",
        "SACM+ + RLH": "#2a9d63",
        "BandSACM": "#1c5d82",
        "SPF-B2 (Đề xuất)": "#c0392b",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.1), dpi=300)

    # =========================================================================
    # Panel (a): So sánh PSNR theo tập kiểm thử (Epoch 6)
    # =========================================================================
    groups = [
        "Real20\n(20)",
        "SIR² Wild\n(55)",
        "SIR² Solid\n(200)",
        "SIR² Postcard\n(199)",
        "TB 474 ảnh",
    ]
    psnr_models = [
        ("RAGNet gốc", [22.947, 25.525, 26.148, 23.666, 24.899]),
        ("SACM+", [23.208, 25.546, 25.917, 24.030, 24.967]),
        ("SACM+ + RLH", [23.379, 26.409, 25.979, 24.001, 25.089]),
        ("BandSACM", [23.489, 26.453, 26.247, 24.019, 25.219]),
        ("SPF-B2 (Đề xuất)", [23.608, 26.529, 25.988, 24.263, 25.226]),
    ]

    x = np.arange(len(groups))
    n_models = len(psnr_models)
    width = 0.155
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * width

    bars_by_name = {}
    for idx, (name, vals) in enumerate(psnr_models):
        bars = ax1.bar(
            x + offsets[idx],
            vals,
            width=width,
            color=colors[name],
            label=name,
            zorder=3,
            edgecolor="white",
            linewidth=0.4,
        )
        bars_by_name[name] = (bars, vals)

    def _annotate_bar(ax, bar, text, color="#222222", fontweight="normal", fontsize=7.5, y_offset=0.06):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + y_offset,
            text,
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight=fontweight,
            color=color,
            zorder=4,
        )

    # Annotate RAGNet gốc (first bar) and SPF-B2 (last bar) for every group,
    # plus BandSACM peak on SIR² Solid (with slight extra offset to stay clear of SPF-B2).
    for g_idx in range(len(groups)):
        bar_base, val_base = bars_by_name["RAGNet gốc"]
        _annotate_bar(
            ax1,
            bar_base[g_idx],
            f"{val_base[g_idx]:.2f}",
            color="#2c3e50",
            fontweight="normal",
            fontsize=7.5,
            y_offset=0.06,
        )

        bar_prop, val_prop = bars_by_name["SPF-B2 (Đề xuất)"]
        _annotate_bar(
            ax1,
            bar_prop[g_idx],
            f"{val_prop[g_idx]:.2f}",
            color="#922b21",
            fontweight="bold",
            fontsize=7.8,
            y_offset=0.06,
        )

        if g_idx == 2:  # SIR² Solid peak: BandSACM (26.25)
            bar_band, val_band = bars_by_name["BandSACM"]
            _annotate_bar(
                ax1,
                bar_band[g_idx],
                f"{val_band[g_idx]:.2f}",
                color="#1c5d82",
                fontweight="normal",
                fontsize=7.5,
                y_offset=0.15,
            )

    ax1.set_title("(a) So sánh PSNR theo tập kiểm thử (Epoch 6)", fontsize=11, pad=10)
    ax1.set_ylabel("PSNR (dB)", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9)
    ax1.set_ylim(22.0, 27.95)
    ax1.set_yticks([22, 23, 24, 25, 26, 27])
    ax1.yaxis.grid(True, linestyle="--", alpha=0.45, zorder=0)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=8.5)

    # =========================================================================
    # Panel (b): Tiến trình cải thiện PSNR và SSIM trung bình (474 ảnh)
    # =========================================================================
    ssim_labels = [
        "RAGNet\ngốc",
        "Đối chứng\n(Loss gốc)",
        "Loss mới\n($\\mathcal{L}_{\\mathrm{ours}}$)",
        "SACM+",
        "SACM+\n+ RLH",
        "BandSACM",
        "SPF-B2\n(Đề xuất)",
    ]
    ssim_vals = [0.8856, 0.8889, 0.8900, 0.8908, 0.8986, 0.9005, 0.9014]
    psnr_avg_vals = [24.899, 24.816, 24.831, 24.967, 25.089, 25.219, 25.226]
    ssim_colors = [
        colors["RAGNet gốc"],
        colors["Đối chứng (Loss gốc)"],
        colors["Loss mới (L_ours)"],
        colors["SACM+"],
        colors["SACM+ + RLH"],
        colors["BandSACM"],
        colors["SPF-B2 (Đề xuất)"],
    ]

    x2 = np.arange(len(ssim_labels))
    bars2 = ax2.bar(
        x2,
        ssim_vals,
        width=0.56,
        color=ssim_colors,
        alpha=0.88,
        zorder=3,
        edgecolor="white",
        linewidth=0.5,
        label="SSIM trung bình (trục trái)",
    )

    h_base = ax2.axhline(
        0.8856,
        color="#6c7a89",
        linestyle="--",
        linewidth=1.1,
        zorder=2,
        label="SSIM RAGNet gốc (0,8856)",
    )

    dark_bar_indices = {0, 3, 4, 5, 6}
    for idx, (bar, val) in enumerate(zip(bars2, ssim_vals)):
        is_proposed = idx == len(bars2) - 1
        txt_color = "#ffffff" if idx in dark_bar_indices else "#1a252f"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val - 0.0010,
            f"{val:.4f}",
            ha="center",
            va="top",
            fontsize=7.8 if is_proposed else 7.6,
            fontweight="bold" if is_proposed else "semibold",
            color=txt_color,
            zorder=4,
        )

    ax2.set_title("(b) Tiến trình cải thiện PSNR và SSIM trung bình (474 ảnh)", fontsize=11, pad=10)
    ax2.set_ylabel("SSIM trung bình (474 ảnh)", fontsize=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(ssim_labels, fontsize=8.6)
    ax2.set_ylim(0.880, 0.909)
    ax2.set_yticks([0.880, 0.885, 0.890, 0.895, 0.900, 0.905])
    ax2.yaxis.grid(True, linestyle="--", alpha=0.45, zorder=0)
    ax2.set_axisbelow(True)

    ax2_r = ax2.twinx()
    line_psnr = ax2_r.plot(
        x2,
        psnr_avg_vals,
        color="#1f2937",
        marker="o",
        markersize=6.0,
        markerfacecolor="#f59e0b",
        markeredgecolor="#1f2937",
        markeredgewidth=1.4,
        linewidth=2.0,
        zorder=5,
        label="PSNR trung bình (trục phải)",
    )
    ax2_r.set_ylabel("PSNR trung bình (dB)", fontsize=10, color="#1f2937")
    ax2_r.set_ylim(24.25, 25.42)
    ax2_r.set_yticks([24.4, 24.6, 24.8, 25.0, 25.2, 25.4])
    ax2_r.tick_params(axis="y", colors="#1f2937")

    for idx, (px, py) in enumerate(zip(x2, psnr_avg_vals)):
        is_proposed = idx == len(psnr_avg_vals) - 1
        ax2_r.text(
            px,
            py + 0.045,
            f"{py:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.1 if is_proposed else 8.0,
            fontweight="bold" if is_proposed else "semibold",
            color="#922b21" if is_proposed else "#1f2937",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.0),
            zorder=6,
        )

    handles = [bars2, h_base, line_psnr[0]]
    labels = [h.get_label() for h in handles]
    leg2 = ax2_r.legend(handles, labels, loc="upper left", frameon=True, framealpha=0.92, fontsize=8.4)
    leg2.set_zorder(7)

    plt.tight_layout(w_pad=2.8)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ablation_psnr_ssim_b2.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart to: {out_path}")


if __name__ == "__main__":
    main()
