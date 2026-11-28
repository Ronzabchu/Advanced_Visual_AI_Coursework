import argparse
import os
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ExponentialLR
from torchvision import transforms
import torchvision.transforms.functional as TF
import torch.nn.functional as F
from models.gan import Generator, Discriminator, count_parameters
from utils.dataloader import DIV2KDataset, get_dataloaders
from utils.metrics import compute_psnr, compute_ssim, compute_lpips
from util import (
    build_env,
    initialize_seed,
    load_config,
    save_checkpoint
)

def evaluate(generator, discriminator, val_loader, criterion, cfg, device):
    generator.eval()
    discriminator.eval()
    total_loss_d = total_loss_g = total_psnr = total_ssim = total_lpips = 0.0
    with torch.no_grad():
        for lr, hr in val_loader:
            lr, hr = lr.to(device), hr.to(device)
            if cfg['data']['upscale_factor'] == 16:
                lr = F.interpolate(lr, scale_factor=0.5, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
            sr = generator(lr).clamp(0,1)
            min_h = min(sr.shape[2], hr.shape[2])
            min_w = min(sr.shape[3], hr.shape[3])
            sr = sr[:, :, :min_h, :min_w]
            hr = hr[:, :, :min_h, :min_w]

            total_psnr += compute_psnr(sr, hr)
            total_ssim += compute_ssim(sr, hr)
            total_lpips += compute_lpips(sr, hr)

            hr_crop = TF.center_crop(hr, [cfg['train']['patch_size'], cfg['train']['patch_size']])
            sr_crop = TF.center_crop(sr, [cfg['train']['patch_size'], cfg['train']['patch_size']])
            real_preds = discriminator(hr_crop)
            fake_preds = discriminator(sr_crop)
            total_loss_d += criterion(real_preds, torch.ones_like(real_preds)).item() + criterion(fake_preds, torch.zeros_like(fake_preds)).item()
            total_loss_g += criterion(fake_preds, torch.ones_like(fake_preds)).item()
    n = len(val_loader)
    return total_loss_d / n, total_loss_g / n, total_psnr / n, total_ssim / n, total_lpips / n

def plot_curve(train_steps, train_vals, val_steps, val_vals, loss, ylabel, title, save_path):
    if train_vals is not None:
        if loss:
            plt.plot(train_steps, train_vals, label="Training")
        else:
            plt.plot(train_steps, train_vals, label="Bicubic Metrics")
    if val_vals is not None:
        if loss:
            plt.plot(val_steps, val_vals, label="Validation")
        else:
            plt.plot(val_steps, val_vals, label="SR Metrics")
    plt.xlabel("Training step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_plots(train_loss_steps, train_losses_d, train_losses_g, train_content_losses_g, val_loss_steps, val_losses_d, val_losses_g, val_psnr, val_ssim, val_lpips, lr_psnr, lr_ssim, lr_lpips, args):
    plot_curve(train_loss_steps, train_losses_d, val_loss_steps, val_losses_d, True, "Loss", "Training and validation loss for discriminator", os.path.join(args.exp_path, "loss_curve_d.png"))
    plot_curve(train_loss_steps, train_losses_g, val_loss_steps, val_losses_g, True, "Adversarial Loss", "Training and validation general adversarial loss for generator", os.path.join(args.exp_path, "loss_curve_g.png"))
    plot_curve(train_loss_steps, train_content_losses_g, None, None, True, "Content Loss", "Training content loss for generator", os.path.join(args.exp_path, "content_loss_curve_g.png"))
    plot_curve(val_loss_steps, lr_psnr, val_loss_steps, val_psnr, False, "PSNR", "Validation PSNR", os.path.join(args.exp_path, "PSNR_curve.png"))
    plot_curve(val_loss_steps, lr_ssim, val_loss_steps, val_ssim, False, "SSIM", "Validation SSIM", os.path.join(args.exp_path, "SSIM_curve.png"))
    plot_curve(val_loss_steps, lr_lpips, val_loss_steps, val_lpips, False, "LPIPS", "Validation LPIPS", os.path.join(args.exp_path, "LPIPS_curve.png"))

def train(args, cfg):
    train_loader, val_loader, _ = get_dataloaders(data_root="data", batch_size = cfg['train']['batch_size'], patch_size = cfg['train']['patch_size'], num_workers = cfg['train']['num_workers'], augment = cfg['train']['augment'], val_split = cfg['train']['val_split'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    generator = Generator(num_features=cfg['model']['num_features'], num_residual_blocks=cfg['model']['num_residual_blocks'], upscale_factor=cfg['data']['upscale_factor']).to(device)
    discriminator = Discriminator().to(device)
    print(f"Generator trainable parameters: {count_parameters(generator):,}")
    print(f"Discriminator trainable parameters: {count_parameters(discriminator):,}")

    optimizer_g = torch.optim.AdamW(generator.parameters(), lr=cfg['train']['lr_g'], weight_decay=cfg['train']['weight_decay'])
    optimizer_d = torch.optim.AdamW(discriminator.parameters(), lr=cfg['train']['lr_d'], weight_decay=cfg['train']['weight_decay'])

    scheduler_g = ExponentialLR(optimizer_g, cfg['train']['lr_decay_g'])
    scheduler_d = ExponentialLR(optimizer_d, cfg['train']['lr_decay_d'])
    criterion = nn.BCEWithLogitsLoss()
    pixel_criterion = nn.L1Loss()

    best_val_lpips = float('inf')

    step = 0

    train_loss_steps = []
    train_losses_d = []
    train_losses_g = []
    train_content_losses_g = []
    val_loss_steps = []
    val_losses_d = []
    val_losses_g = []
    val_psnr = []
    val_ssim = []
    val_lpips = []
    bicubic_psnr = []
    bicubic_ssim = []
    bicubic_lpips = []
    running_loss_d = running_loss_g = running_content_loss_g = 0.0
    running_steps = 0

    bicubic_psnr_val, bicubic_ssim_val, bicubic_lpips_val = 0.0, 0.0, 0.0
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

    for epoch in range(cfg['train']['num_epochs']):
        for lr, hr in train_loader:
            lr, hr = lr.to(device), hr.to(device)
            if cfg['data']['upscale_factor'] == 16:
                lr = F.interpolate(lr, scale_factor=0.5, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
            sr = generator(lr)

            d_out = discriminator(torch.cat([hr, sr.detach()], dim=0))
            real_preds, fake_preds = d_out.chunk(2)
            #real_preds = discriminator(hr)
            #fake_preds = discriminator(sr.detach())
            loss_d = criterion(real_preds, torch.ones_like(real_preds)) + criterion(fake_preds, torch.zeros_like(fake_preds))
            optimizer_d.zero_grad()
            loss_d.backward()
            optimizer_d.step()

            fake_preds_g = discriminator(sr)
            loss_content = pixel_criterion(sr, hr)
            loss_adv = criterion(fake_preds_g, torch.ones_like(fake_preds_g))
            loss_g = cfg['train']['adv_weight'] * loss_adv + loss_content
            optimizer_g.zero_grad()
            loss_g.backward()
            optimizer_g.step()

            running_loss_d += loss_d.item()
            running_loss_g += loss_adv.item()
            running_content_loss_g += loss_content.item()
            running_steps += 1
            if (step + 1) % cfg['train']['loss_interval'] == 0 and step != 0:
                avg_loss_d = running_loss_d / running_steps
                avg_loss_g = running_loss_g / running_steps
                avg_content_loss_g = running_content_loss_g / running_steps
                train_loss_steps.append(step)
                train_losses_d.append(avg_loss_d)
                train_losses_g.append(avg_loss_g)
                train_content_losses_g.append(avg_content_loss_g)
                print(f"epoch {epoch+1}/{cfg['train']['num_epochs']}  "
                      f"step={step+1}  train_loss_d={avg_loss_d:.4f}  train_loss_g={avg_loss_g:.4f} content_loss_g={avg_content_loss_g:.4f}")
                running_loss_d = running_loss_g = running_content_loss_g = 0.0
                running_steps = 0

            if (step + 1) % cfg['train']['val_interval'] == 0 and step != 0:
                val_loss_d, val_loss_g, psnr_score, ssim_score, lpips_score = evaluate(generator, discriminator, val_loader, criterion, cfg, device)
                generator.train()
                discriminator.train()
                val_loss_steps.append(step)
                val_losses_d.append(val_loss_d)
                val_losses_g.append(val_loss_g)
                val_psnr.append(psnr_score)
                val_ssim.append(ssim_score)
                val_lpips.append(lpips_score)
                bicubic_psnr.append(bicubic_psnr_val)
                bicubic_ssim.append(bicubic_ssim_val)
                bicubic_lpips.append(bicubic_lpips_val)
                print(f"  val_loss_d={val_loss_d:.4f}  val_loss_g={val_loss_g:.4f}  "
                      f"SR PSNR={psnr_score:.4f}  SR SSIM={ssim_score:.4f}  SR LPIPS={lpips_score:.4f} "
                      f"LR PSNR={bicubic_psnr_val:.4f} LR SSIM={bicubic_ssim_val:.4f} LR LPIPS={bicubic_lpips_val:.4f}")
                if lpips_score < best_val_lpips:
                    best_val_lpips = lpips_score

                    checkpoint_g = {
                        "model": generator.state_dict(),
                        "optimizer": optimizer_g.state_dict(),
                        "scheduler": scheduler_g.state_dict(),
                        "step": step,
                        "epoch": epoch,
                    }
                    save_checkpoint(
                        os.path.join(args.exp_path, "best_model_g.pth"),
                        checkpoint_g,
                    )
                    print(f"  saved best checkpoint (lpips_score={lpips_score:.4f})")
            step += 1
        save_plots(train_loss_steps, train_losses_d, train_losses_g, train_content_losses_g, val_loss_steps, val_losses_d, val_losses_g, val_psnr, val_ssim, val_lpips, bicubic_psnr, bicubic_ssim, bicubic_lpips, args)
        scheduler_d.step()
        scheduler_g.step()

    print("     Training completed. Saving final plots.")
    save_plots(train_loss_steps, train_losses_d, train_losses_g, train_content_losses_g, val_loss_steps, val_losses_d, val_losses_g, val_psnr, val_ssim, val_lpips, bicubic_psnr, bicubic_ssim, bicubic_lpips, args)

def evaluate_test(cfg, checkpoint_dir):
    """Load best checkpoint and report test accuracy. Call manually after training."""
    _, _, test_loader = get_dataloaders(data_root="data", num_workers = cfg['train']['num_workers'], val_split = cfg['train']['val_split'])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    generator = Generator(num_features=cfg['model']['num_features'], num_residual_blocks=cfg['model']['num_residual_blocks'], upscale_factor=cfg['data']['upscale_factor']).to(device)
    checkpoint_path = os.path.join(checkpoint_dir, "best_model_g.pth")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    generator.load_state_dict(checkpoint["model"])
    #model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    generator.eval()
    total_psnr_sr = total_ssim_sr = total_lpips_sr = 0.0
    total_psnr_lr = total_ssim_lr = total_lpips_lr = 0.0

    img_dir = os.path.join(checkpoint_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    results_path = os.path.join(checkpoint_dir, "test_results.txt")
    open(results_path, "w").close()
    print("     Starting testing")
    with torch.no_grad():
        for idx, (lr, hr) in enumerate(test_loader):
            #if idx >= 5:
            #    break
            filename = os.path.basename(test_loader.dataset.hr_paths[idx])
            img_name = os.path.splitext(filename)[0]
            lr, hr = lr.to(device), hr.to(device)
            if cfg['data']['upscale_factor'] == 16:
                lr = F.interpolate(lr, scale_factor=0.5, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
            sr = generator(lr).clamp(0,1)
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
                f.write(f"Image: {img_name} SR PSNR: {psnr_sr:.4f} SR SSIM: {ssim_sr:.4f} SR LPIPS: {lpips_sr:.4f}\n")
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