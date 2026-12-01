import argparse
import os
import json
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ExponentialLR
from torchvision import transforms
import torchvision
import torchvision.transforms.functional as TF
import torch.nn.functional as F
from tqdm import tqdm
from models.network_swinir import SwinIR, count_parameters
from utils.dataloader import DIV2KDataset, get_dataloaders
from utils.metrics import compute_psnr, compute_ssim, compute_lpips
from util import (
    build_env,
    initialize_seed,
    load_config,
    save_checkpoint
)


def add_noise(img_tensor, sigma):
    noisy = img_tensor + torch.randn_like(img_tensor) * sigma
    return torch.clamp(noisy, 0, 1)
    

def evaluate(model, val_loader, criterion, cfg, device):
    model.eval()
    total_loss = total_psnr = total_ssim = total_lpips = 0.0
    window_size = 8
    scale = cfg['data']['upscale_factor']
    with torch.no_grad():
        for lr, hr in val_loader:
            lr, hr = lr.to(device), hr.to(device)
            if scale == 16:
                lr = F.interpolate(lr, scale_factor=0.5, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
            
            _, _, h_old, w_old = lr.size()
            h_pad = (h_old // window_size + 1) * window_size - h_old
            w_pad = (w_old // window_size + 1) * window_size - w_old
            lr_padded = torch.cat([lr, torch.flip(lr, [2])], 2)[:, :, :h_old + h_pad, :]
            lr_padded = torch.cat([lr_padded, torch.flip(lr_padded, [3])], 3)[:, :, :, :w_old + w_pad]
            sr = model(lr_padded)
            sr = sr[..., :h_old * scale, :w_old * scale].clamp(0, 1)

            min_h = min(sr.shape[2], hr.shape[2])
            min_w = min(sr.shape[3], hr.shape[3])
            sr = sr[:, :, :min_h, :min_w]
            hr = hr[:, :, :min_h, :min_w]

            total_psnr += compute_psnr(sr, hr)
            total_ssim += compute_ssim(sr, hr)
            total_lpips += compute_lpips(sr, hr)

            hr_crop = TF.center_crop(hr, [cfg['train']['patch_size'], cfg['train']['patch_size']])
            sr_crop = TF.center_crop(sr, [cfg['train']['patch_size'], cfg['train']['patch_size']])
            
            total_loss += criterion(sr_crop, hr_crop)
    n = len(val_loader)
    return total_loss / n, total_psnr / n, total_ssim / n, total_lpips / n

def plot_curve(train_steps, train_vals, val_steps, val_vals, loss, ylabel, title, save_path):
    fig, ax = plt.subplots(figsize=(6, 4))
    if train_vals is not None:
        label = "Training" if loss else "Bicubic Metrics"
        ax.plot(train_steps, train_vals, color='steelblue', label=label)
    if val_vals is not None:
        label = "Validation" if loss else "SR Metrics"
        ax.plot(val_steps, val_vals, color='coral', label=label)
    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3, linestyle='--')
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)

def save_plots(train_loss_steps, train_losses_d, train_losses_g, train_perceptual_losses_g, val_loss_steps, val_losses_d, val_losses_g, val_psnr, val_ssim, val_lpips, lr_psnr, lr_ssim, lr_lpips, dir):
    plot_curve(train_loss_steps, train_losses_d, val_loss_steps, val_losses_d, True, "Loss", "Training and validation loss for discriminator", os.path.join(dir, "loss_curve_d.png"))
    plot_curve(train_loss_steps, train_losses_g, val_loss_steps, val_losses_g, True, "Adversarial Loss", "Training and validation general adversarial loss for generator", os.path.join(dir, "loss_curve_g.png"))
    plot_curve(train_loss_steps, train_perceptual_losses_g, None, None, True, "Perceptual Loss", "Training perceptual loss for generator", os.path.join(dir, "perceptual_loss_curve_g.png"))
    plot_curve(val_loss_steps, lr_psnr, val_loss_steps, val_psnr, False, "PSNR", "Validation PSNR", os.path.join(dir, "PSNR_curve.png"))
    plot_curve(val_loss_steps, lr_ssim, val_loss_steps, val_ssim, False, "SSIM", "Validation SSIM", os.path.join(dir, "SSIM_curve.png"))
    plot_curve(val_loss_steps, lr_lpips, val_loss_steps, val_lpips, False, "LPIPS", "Validation LPIPS", os.path.join(dir, "LPIPS_curve.png"))

def train(args, cfg):
    train_loader, val_loader, _ = get_dataloaders(data_root="data", batch_size = cfg['train']['batch_size'], patch_size = cfg['train']['patch_size'], num_workers = cfg['train']['num_workers'], augment = cfg['train']['augment'], val_split = cfg['train']['val_split'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    scale = cfg['data']['upscale_factor']
    window_size = 8
    model = SwinIR(
            upscale=scale, in_chans=3, img_size=48, window_size=window_size,
            img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2,
            upsampler='pixelshuffle', resi_connection='1conv'
        ).to(device)
    pretrained = torch.load("model_zoo/swinir/001_classicalSR_DIV2K_s48w8_SwinIR-M_x8.pth", map_location=device)
    params = pretrained['params'] if 'params' in pretrained else pretrained
    model.load_state_dict(params, strict=False)  # loads everything that matches, skips the rest
    print(f"SwinIR trainable parameters: {count_parameters(model):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['train']['lr'], weight_decay=cfg['train']['weight_decay'])
    scheduler = ExponentialLR(optimizer, cfg['train']['lr_decay'])

    criterion = nn.L1Loss()

    best_val_psnr = 0.0
    bicubic_psnr_val = bicubic_ssim_val = bicubic_lpips_val = 0.0

    with torch.no_grad():
        for lr, hr in val_loader:
            lr, hr = lr.to(device), hr.to(device)
            if cfg['data']['upscale_factor'] == 16:
                lr = F.interpolate(lr, scale_factor=0.5, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
            bicubic = F.interpolate(lr, size=(hr.shape[2], hr.shape[3]), mode='bicubic', align_corners=False).clamp(0, 1)
            bicubic_psnr_val += compute_psnr(bicubic, hr)
            bicubic_ssim_val += compute_ssim(bicubic, hr)
            bicubic_lpips_val += compute_lpips(bicubic, hr)

    n = len(val_loader)
    bicubic_psnr_val /= n
    bicubic_ssim_val /= n
    bicubic_lpips_val /= n

    train_loss_steps = []
    train_losses = []
    val_loss_steps = []
    val_losses = []
    val_psnr = []
    val_ssim = []
    val_lpips = []
    bicubic_psnr = []
    bicubic_ssim = []
    bicubic_lpips = []
    step = 0
    running_loss = 0.0
    running_steps = 0

    graph_dir = os.path.join(args.exp_path, "training_graphs")
    os.makedirs(graph_dir, exist_ok=True)
    for epoch in range(cfg['train']['num_epochs']):
        for lr, hr in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['train']['num_epochs']}"):
            lr, hr = lr.to(device), hr.to(device)
            if cfg['data']['upscale_factor'] == 16:
                lr = F.interpolate(lr, scale_factor=0.5, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
                
            _, _, h_old, w_old = lr.size()
            h_pad = (h_old // window_size + 1) * window_size - h_old
            w_pad = (w_old // window_size + 1) * window_size - w_old
            lr_padded = torch.cat([lr, torch.flip(lr, [2])], 2)[:, :, :h_old + h_pad, :]
            lr_padded = torch.cat([lr_padded, torch.flip(lr_padded, [3])], 3)[:, :, :, :w_old + w_pad]
            sr = model(lr_padded)
            sr = sr[..., :h_old * scale, :w_old * scale].clamp(0, 1)

            loss = criterion(sr, hr)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_steps += 1
            if (step + 1) % cfg['train']['loss_interval'] == 0 and step != 0:
                avg_loss = running_loss / running_steps
                train_loss_steps.append(step)
                train_losses.append(avg_loss)
                print(f"epoch {epoch+1}/{cfg['train']['num_epochs']}  "
                    f"step={step+1} loss={avg_loss:.4f}")
                running_loss = 0.0
                running_steps = 0

            if (step + 1) % cfg['train']['val_interval'] == 0 and step != 0:
                val_loss, psnr_score, ssim_score, lpips_score = evaluate(model, val_loader, criterion, cfg, device)
                model.train()
                val_losses.append(val_loss.item())
                val_loss_steps.append(step)
                val_psnr.append(psnr_score)
                val_ssim.append(ssim_score)
                val_lpips.append(lpips_score)
                bicubic_psnr.append(bicubic_psnr_val)
                bicubic_ssim.append(bicubic_ssim_val)
                bicubic_lpips.append(bicubic_lpips_val)
                print(f"SR Loss={val_loss:.4f}  SR PSNR={psnr_score:.4f}  SR SSIM={ssim_score:.4f}  SR LPIPS={lpips_score:.4f} "
                    f"LR PSNR={bicubic_psnr_val:.4f} LR SSIM={bicubic_ssim_val:.4f} LR LPIPS={bicubic_lpips_val:.4f}")
                if psnr_score > best_val_psnr:
                    best_val_psnr = psnr_score

                    checkpoint_g = {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "step": step,
                        "epoch": epoch,
                    }
                    save_checkpoint(
                        os.path.join(args.exp_path, "best_psnr_model.pth"),
                        checkpoint_g,
                    )
                    print(f"  saved best checkpoint (psnr_score={psnr_score:.4f})")
            step += 1
        checkpoint_g = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "epoch": epoch,
        }
        save_checkpoint(
            os.path.join(args.exp_path, "best_model_g.pth"),
            checkpoint_g,
        )
        plot_curve(train_loss_steps, train_losses, val_loss_steps, val_losses, True, "Loss", "Training loss for generator", os.path.join(graph_dir, "loss_curve.png"))
        plot_curve(val_loss_steps, bicubic_psnr, val_loss_steps, val_psnr, False, "PSNR", "Validation PSNR", os.path.join(graph_dir, "PSNR_curve.png"))
        plot_curve(val_loss_steps, bicubic_ssim, val_loss_steps, val_ssim, False, "SSIM", "Validation SSIM", os.path.join(graph_dir, "SSIM_curve.png"))
        plot_curve(val_loss_steps, bicubic_lpips, val_loss_steps, val_lpips, False, "LPIPS", "Validation LPIPS", os.path.join(graph_dir, "LPIPS_curve.png"))
        scheduler.step()
    print("     Training completed. Saving final plots.")
    with open(os.path.join(graph_dir, "metrics.json"), "w") as f:
        json.dump({"steps": val_loss_steps, "psnr": val_psnr, "ssim": val_ssim, "lpips": val_lpips}, f)

  
def evaluate_test(cfg, checkpoint_dir):
    """Load best checkpoint and report test accuracy. Call manually after training."""
    _, _, test_loader = get_dataloaders(data_root="data", num_workers = cfg['train']['num_workers'], val_split = cfg['train']['val_split'])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scale = cfg['data']['upscale_factor']
    window_size = 8

    model = SwinIR(
        upscale=scale, in_chans=3, img_size=48, window_size=window_size,
        img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2,
        upsampler='pixelshuffle', resi_connection='1conv'
    ).to(device)
    checkpoint_path = os.path.join(checkpoint_dir, "best_model_g.pth")
    pretrained = torch.load(checkpoint_path, map_location=device)
    if 'model' in pretrained:
        model.load_state_dict(pretrained['model'], strict=True)
    elif 'params' in pretrained:
        model.load_state_dict(pretrained['params'], strict=True)
    else:
        model.load_state_dict(pretrained, strict=True)    
    model.eval()

    total_psnr_sr = total_ssim_sr = total_lpips_sr = 0.0
    total_psnr_lr = total_ssim_lr = total_lpips_lr = 0.0

    img_dir = os.path.join(checkpoint_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    results_path = os.path.join(checkpoint_dir, "test_results.txt")
    open(results_path, "w").close()
    print("     Starting testing")
    with torch.no_grad():
        for idx, (lr, hr) in enumerate(test_loader):
            filename = os.path.basename(test_loader.dataset.hr_paths[idx])
            img_name = os.path.splitext(filename)[0]
            lr, hr = lr.to(device), hr.to(device)
            if cfg['data']['upscale_factor'] == 16:
                lr = F.interpolate(lr, scale_factor=0.5, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
            if cfg['test']['sigma'] > 0.0:
                lr = add_noise(lr, cfg['test']['sigma'])
            
            _, _, h_old, w_old = lr.size()
            h_pad = (h_old // window_size + 1) * window_size - h_old
            w_pad = (w_old // window_size + 1) * window_size - w_old
            lr_padded = torch.cat([lr, torch.flip(lr, [2])], 2)[:, :, :h_old + h_pad, :]
            lr_padded = torch.cat([lr_padded, torch.flip(lr_padded, [3])], 3)[:, :, :, :w_old + w_pad]
            sr = model(lr_padded)
            sr = sr[..., :h_old * scale, :w_old * scale].clamp(0, 1)

            bicubic = F.interpolate(lr, size=(hr.shape[2], hr.shape[3]), mode='bicubic', align_corners=False).clamp(0, 1)
            min_h = min(sr.shape[2], hr.shape[2])
            min_w = min(sr.shape[3], hr.shape[3])
            sr = sr[:, :, :min_h, :min_w]
            hr = hr[:, :, :min_h, :min_w]
            bicubic = bicubic[:, :, :min_h, :min_w]

            psnr_sr = compute_psnr(sr, hr)
            total_psnr_sr += psnr_sr
            ssim_sr = compute_ssim(sr, hr)
            total_ssim_sr += ssim_sr
            lpips_sr = compute_lpips(sr, hr)
            total_lpips_sr += lpips_sr
            
            psnr_lr = compute_psnr(bicubic, hr)
            total_psnr_lr += psnr_lr
            ssim_lr = compute_ssim(bicubic, hr)
            total_ssim_lr += ssim_lr
            lpips_lr = compute_lpips(bicubic, hr)
            total_lpips_lr += lpips_lr

            with open(results_path, "a") as f:
                f.write(f"Image: {img_name}\n") 
                f.write(f"SR PSNR: {psnr_sr:.4f} SR SSIM: {ssim_sr:.4f} SR LPIPS: {lpips_sr:.4f}\n")
                f.write(f"LR Bicubic PSNR: {psnr_lr:.4f} LR Bicubic SSIM: {ssim_lr:.4f} LR Bicubic LPIPS: {lpips_lr:.4f}\n")
                f.write("\n")          
            
            if idx < 10:
                save_path = os.path.join(img_dir, filename)
                transforms.ToPILImage()(sr.squeeze(0).cpu()).save(save_path)
                comparison = torch.cat([bicubic, sr, hr], dim=3)          # dim 3 = width
                transforms.ToPILImage()(comparison.squeeze(0).cpu()).save(
                    os.path.join(img_dir, f"{img_name}_comparison.png")
                )
            
    n = len(test_loader)
    print("     Testing completed. Saving results to text file")
    with open(results_path, "a") as f:
        f.write(f"average sr psnr: {total_psnr_sr/n:.4f}\n")
        f.write(f"average sr ssim: {total_ssim_sr/n:.4f}\n")
        f.write(f"average sr lpips: {total_lpips_sr/n:.4f}\n")

        f.write(f"average lr bicubic psnr: {total_psnr_lr/n:.4f}\n")
        f.write(f"average lr bicubic ssim: {total_ssim_lr/n:.4f}\n")
        f.write(f"average lr bicubic lpips: {total_lpips_lr/n:.4f}\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_folder', default='exp')
    parser.add_argument('--exp_name', default=None)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()

    # construct experiment directory path
    args.exp_path = os.path.join(args.exp_folder, args.exp_name) if args.exp_name else args.exp_folder
    os.makedirs(args.exp_path, exist_ok=True)

    cfg = load_config(args.config)
    initialize_seed(cfg['train']['seed'])
    build_env(args.config, 'config.yaml', args.exp_path)

    train(args, cfg)
    evaluate_test(cfg, args.exp_path)


if __name__ == "__main__":
    main()