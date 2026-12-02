"""
Plot PSNR, SSIM, LPIPS vs noise sigma for all models.
Reads results from experiment folders and produces three line charts.
"""
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_gan_swinir_averages(results_path):
    with open(results_path) as f:
        text = f.read()
    psnr = float(re.search(r"average sr psnr: ([\d.]+)", text).group(1))
    ssim = float(re.search(r"average sr ssim: ([\d.]+)", text).group(1))
    lpips = float(re.search(r"average sr lpips: ([\d.]+)", text).group(1))
    return psnr, ssim, lpips


def parse_dip_averages(sigma_dir):
    total_psnr = total_ssim = total_lpips = 0.0
    count = 0
    for img_dir in sorted(os.listdir(sigma_dir)):
        results_path = os.path.join(sigma_dir, img_dir, "test_results.txt")
        if not os.path.exists(results_path):
            continue
        with open(results_path) as f:
            text = f.read()
        psnr = re.search(r"sr psnr: ([\d.]+)", text)
        ssim = re.search(r"sr ssim: ([\d.]+)", text)
        lpips = re.search(r"sr lpips: ([\d.]+)", text)
        if psnr and ssim and lpips:
            total_psnr += float(psnr.group(1))
            total_ssim += float(ssim.group(1))
            total_lpips += float(lpips.group(1))
            count += 1
    if count == 0:
        return None, None, None
    return total_psnr / count, total_ssim / count, total_lpips / count


def main():
    sigmas = [0.0, 0.02, 0.05, 0.10]
    sigma_dirs = ["0.02sigma", "0.05sigma", "0.10sigma"]

    models = {
        "SRGAN": {"clean": "exp_gan/test14/test_results.txt", "noise_dir": "exp_gan_noise", "type": "gan"},
        "DIP": {"clean": "exp_dip/test11", "noise_dir": "exp_dip_noise", "type": "dip"},
        "SwinIR": {"clean": "exp_swinir/test1/test_results.txt", "noise_dir": "exp_swinir_noise", "type": "gan"},
    }

    results = {}
    for name, info in models.items():
        psnr_vals, ssim_vals, lpips_vals = [], [], []

        if info["type"] == "dip":
            p, s, l = parse_dip_averages(info["clean"])
        else:
            p, s, l = parse_gan_swinir_averages(info["clean"])
        psnr_vals.append(p)
        ssim_vals.append(s)
        lpips_vals.append(l)

        for sd in sigma_dirs:
            path = os.path.join(info["noise_dir"], sd)
            if info["type"] == "dip":
                p, s, l = parse_dip_averages(path)
            else:
                p, s, l = parse_gan_swinir_averages(os.path.join(path, "test_results.txt"))
            psnr_vals.append(p)
            ssim_vals.append(s)
            lpips_vals.append(l)

        results[name] = {"psnr": psnr_vals, "ssim": ssim_vals, "lpips": lpips_vals}

    os.makedirs("noise_plots", exist_ok=True)

    metrics = [
        ("psnr", "PSNR (dB)", "PSNR vs Noise Level"),
        ("ssim", "SSIM", "SSIM vs Noise Level"),
        ("lpips", "LPIPS", "LPIPS vs Noise Level"),
    ]

    colors = {"SRGAN": "#4C72B0", "DIP": "#DD8452", "SwinIR": "#55A868"}
    markers = {"SRGAN": "o", "DIP": "s", "SwinIR": "D"}

    for metric_key, ylabel, title in metrics:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name in models:
            vals = results[name][metric_key]
            ax.plot(sigmas, vals, marker=markers[name], color=colors[name],
                    label=name, linewidth=2, markersize=8)

        ax.set_xlabel("Noise Level (σ)", fontsize=14)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.set_title(title, fontsize=16)
        ax.set_xticks(sigmas)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(labelsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join("noise_plots", f"{metric_key}_vs_sigma.png"), dpi=300)
        plt.close(fig)
        print(f"Saved noise_plots/{metric_key}_vs_sigma.png")


if __name__ == "__main__":
    main()
