"""
Run Deep Image Prior for super-resolution on the DIV2K validation set.

DIP works per-image: for each LR image, it optimises a network from scratch
to produce an HR output. There is no training phase across the dataset.

Usage:
    python train_dip.py --config config_dip.yaml --exp_name dip_run1
"""

import os
import argparse
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import transforms
from tqdm import tqdm
from models.dip import DIPNetwork, get_noise
from utils.dataloader import get_dataloaders
from utils.metrics import compute_psnr, compute_ssim, compute_lpips
from util import build_env, initialize_seed, load_config


def downscale(hr, scale):
    """Bicubic downscale to simulate the forward degradation model."""
    return F.interpolate(hr, scale_factor=1.0 / scale, mode='bicubic', align_corners=False, antialias=True)

def add_noise(img_tensor, sigma):
    noisy = img_tensor + torch.randn_like(img_tensor) * sigma
    return torch.clamp(noisy, 0, 1)

def evaluate(sr, hr):
    with torch.no_grad():
        psnr = compute_psnr(sr, hr)
        ssim = compute_ssim(sr, hr)
        lpips = compute_lpips(sr, hr)
    return psnr, ssim, lpips

def tv_loss(x):
    return torch.mean(torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:])) + \
           torch.mean(torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :]))

def plot_curve(val_steps, val_vals, ylabel, title, save_path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(val_steps, val_vals, color='steelblue', label="Validation")
    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3, linestyle='--')
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    
def run_dip_single(idx, lr, hr, hr_size, cfg, device):
    """
    Run DIP optimisation for a single image.

    Args:
        lr: [1, 3, h, w] tensor — the low-resolution input
        hr_size: (H, W) — target output resolution
        cfg: loaded config dict
        device: torch device

    Returns:
        sr: [1, 3, H, W] tensor — the super-resolved         output
    """
    torch.cuda.synchronize()
    start_time = time.perf_counter()
    input_depth = cfg['model']['input_depth']
    num_iter = cfg['train']['num_iter']
    scale = hr_size[0] // lr.shape[2]

    # Build network — outputs at HR resolution
    net = DIPNetwork(
        input_depth=input_depth,
        output_channels=cfg['model']['output_channels'],
        num_scales=cfg['model']['num_scales'],
        channels_down=cfg['model']['channels_down'],
        channels_up=cfg['model']['channels_up'],
        channels_skip=cfg['model']['channels_skip'],
        upsample_mode=cfg['model']['upsample_mode'],
        pad=cfg['model']['pad'],
    ).to(device)

    # Random noise input at HR spatial size
    net_input = get_noise(input_depth, (hr_size[0], hr_size[1]), device=device).detach()
    net_input_saved = net_input.clone()

    # Optimiser
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg['train']['lr'])
    mse = nn.MSELoss()

    # Exponential moving average for smoothing
    out_avg = None
    reg_noise_std = 1.0 / 30.0
    exp_weight = cfg['train']['exp_weight']

    lr = lr.to(device)

    val_loss = []
    val_steps = []
    val_psnr = []
    val_ssim = []
    val_lpips = []
    num_save = cfg['train']['num_save']
    snapshots = []

    t_start = time.perf_counter()
    #for i in range(num_iter):
    for i in tqdm(range(num_iter), desc=f"Image {idx+1}"):
        optimizer.zero_grad()

        # Add slight noise to input for regularisation
        net_input = net_input_saved + torch.randn_like(net_input_saved) * reg_noise_std

        # Forward pass — network outputs HR-sized image
        #with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        #    out_hr = net(net_input)
        #out_hr = out_hr.float()
        out_hr = net(net_input)
        # Downscale output to compare with LR input
        out_lr = downscale(out_hr, scale)

        # Loss: compare downscaled output with the actual LR image
        loss = mse(out_lr, lr) + cfg['train']['tv_weight'] * tv_loss(out_hr)
        loss.backward()
        optimizer.step()

        # Exponential moving average
        with torch.no_grad():
            if out_avg is None:
                out_avg = out_hr.detach().clone()
            else:
                out_avg = out_avg * exp_weight + out_hr.detach() * (1 - exp_weight)

        if (idx < num_save):
            if (i+1) % cfg['train']['snap_interval'] == 0:
                snapshots.append((i+1, out_avg.detach().clone()))
            if (i+1) % cfg['train']['val_interval'] == 0 and i != 0:
                if device.type == 'cuda':
                    torch.cuda.synchronize()        # wait for GPU work to finish before reading the clock
                step_time = (time.perf_counter() - t_start) / cfg['train']['val_interval']
                elapsed_time = time.perf_counter() - start_time
                out_avg_trimmed = out_avg[:, :, :hr.shape[2], :hr.shape[3]]
                psnr, ssim, lpips = evaluate(out_avg_trimmed, hr)
                val_loss.append(loss.item())
                val_psnr.append(psnr)
                val_ssim.append(ssim)
                val_lpips.append(lpips)
                val_steps.append(i+1)

                print(f"Step: {i+1}/{num_iter} Loss: {loss.item():.4f} PSNR: {psnr:.4f} SSIM: {ssim:.4f} LPIPS: {lpips:.4f} Step Time: {step_time:.4f}s Elapsed Time: {elapsed_time/60:.4f}minutes")
                t_start = time.perf_counter()
    
    torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - start_time
    print(f"  Image done in {total_elapsed/60:.4f} minutes")
    
    if (idx < num_save):
        return torch.clamp(out_avg, 0, 1), snapshots, val_loss, val_psnr, val_ssim, val_lpips, val_steps
    else:
        return torch.clamp(out_avg, 0, 1)

def run(args, cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    torch.backends.cudnn.benchmark = True
    _, val_loader = get_dataloaders(
        data_root="data",
        batch_size=1,
        patch_size=None,
        num_workers=cfg['train']['num_workers'],
        augment=False,
    )
    num_images = len(val_loader.dataset)

    all_psnr, all_ssim, all_lpips = [], [], []
    num_save = cfg['train']['num_save']


    for idx, (lr, hr) in enumerate(val_loader):
        torch.cuda.empty_cache()
        filename = os.path.basename(val_loader.dataset.hr_paths[idx])
        img_name = os.path.splitext(filename)[0]          # "0801.png" -> "0801"
        img_dir = os.path.join(args.exp_path, img_name)
        os.makedirs(img_dir, exist_ok=True)
        print(f"\nImage {idx + 1}/{num_images}: {filename}")

        lr, hr = lr.to(device), hr.to(device)
        hr_size = (hr.shape[2], hr.shape[3])

        if cfg['data']['upscale_factor'] == 16:
            lr = F.interpolate(lr, scale_factor=0.5, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)

        if cfg['test']['sigma'] > 0.0:
            lr = add_noise(lr, cfg['test']['sigma'])
        # Run DIP
        if idx < num_save:
        #if idx == 1:
            sr, snapshots, val_loss, val_psnr, val_ssim, val_lpips, val_steps = run_dip_single(idx, lr, hr, hr_size, cfg, device)
            plot_curve(val_steps, val_loss, "Loss", "Training and validation loss for generator", os.path.join(img_dir, f"loss_curve.png"))
            plot_curve(val_steps, val_psnr, "PSNR", "Validation PSNR", os.path.join(img_dir, f"PSNR_curve.png"))
            plot_curve(val_steps, val_ssim, "SSIM", "Validation SSIM", os.path.join(img_dir, f"SSIM_curve.png"))
            plot_curve(val_steps, val_lpips, "LPIPS", "Validation LPIPS", os.path.join(img_dir, f"LPIPS_curve.png"))
        else:
            sr = run_dip_single(idx, lr, hr, hr_size, cfg, device)
        bicubic = F.interpolate(lr, size=(hr.shape[2], hr.shape[3]), mode='bicubic', align_corners=False).clamp(0, 1)
        # Compute metrics against ground truth
        psnr = compute_psnr(sr, hr)
        ssim = compute_ssim(sr, hr)
        lpips = compute_lpips(sr, hr)

        psnr_lr = compute_psnr(bicubic, hr)
        ssim_lr = compute_ssim(bicubic, hr)
        lpips_lr = compute_lpips(bicubic, hr)

        all_psnr.append(psnr)
        all_ssim.append(ssim)
        all_lpips.append(lpips)

        print(f"  SR PSNR: {psnr:.2f}, SSIM: {ssim:.4f}, LPIPS: {lpips:.4f}")
        print(f"  LR Bicubic PSNR: {psnr_lr:.2f}, SSIM: {ssim_lr:.4f}, LPIPS: {lpips_lr:.4f}")

        # Save a few sample outputs
        if idx < num_save:
            save_path = os.path.join(img_dir, filename)
            transforms.ToPILImage()(sr.squeeze(0).cpu()).save(save_path)
            comparison = torch.cat([bicubic, sr, hr], dim=3)          # dim 3 = width
            transforms.ToPILImage()(comparison.squeeze(0).cpu()).save(
                os.path.join(img_dir, f"{img_name}_comparison.png")
            )
            results_path = os.path.join(img_dir, "test_results.txt")
            with open(results_path, "w") as f:
                f.write(f"sr loss: {val_loss[-1]:.4f}\n")
                f.write(f"sr psnr: {psnr:.4f}\n")
                f.write(f"sr ssim: {ssim:.4f}\n")
                f.write(f"sr lpips: {lpips:.4f}\n")

                f.write(f"lr bicubic psnr: {psnr_lr:.4f}\n")
                f.write(f"lr bicubic ssim: {ssim_lr:.4f}\n")
                f.write(f"lr bicubic lpips: {lpips_lr:.4f}\n")

            imgs = [torch.clamp(snap, 0, 1) for _, snap in snapshots]
            strip = torch.cat(imgs, dim=3)  # dim 3 = width
            transforms.ToPILImage()(strip.squeeze(0).cpu()).save(
                os.path.join(img_dir, "progression.png")
            )
        if (idx + 1) == num_save:
            break

    # Summary
    print("\n=== Results ===")
    print(f"Avg PSNR:  {sum(all_psnr) / len(all_psnr):.2f}")
    print(f"Avg SSIM:  {sum(all_ssim) / len(all_ssim):.4f}")
    print(f"Avg LPIPS: {sum(all_lpips) / len(all_lpips):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_folder', default='exp')
    parser.add_argument('--exp_name', default=None)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()

    args.exp_path = os.path.join(args.exp_folder, args.exp_name) if args.exp_name else args.exp_folder
    os.makedirs(args.exp_path, exist_ok=True)

    cfg = load_config(args.config)
    initialize_seed(cfg['train']['seed'])
    build_env(args.config, 'config.yaml', args.exp_path)

    run(args, cfg)


if __name__ == "__main__":
    main()