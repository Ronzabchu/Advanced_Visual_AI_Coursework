# VGG perceptual loss based on:
# Johnson et al., "Perceptual Losses for Real-Time Style Transfer and Super-Resolution", 2016
# arXiv:1603.08155 — https://arxiv.org/abs/1603.08155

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
from models.gan import Generator, Discriminator, count_parameters
from utils.dataloader import DIV2KDataset, get_dataloaders
from utils.metrics import compute_psnr, compute_ssim, compute_lpips
from util import (
    build_env,
    initialize_seed,
    load_config,
    save_checkpoint
)

class VGGFeatureExtractor(nn.Module):
    def __init__(self, layer_index=36):
        super().__init__()
        vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(vgg.features.children())[:layer_index]).eval()
        for param in self.features.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.features(x)

def add_noise(img_tensor, sigma):
    noisy = img_tensor + torch.randn_like(img_tensor) * sigma
    return torch.clamp(noisy, 0, 1)
    
def evaluate_pretrain(generator, val_loader, cfg, device):
    generator.eval()
    total_psnr = total_ssim = total_lpips = 0.0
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

    n = len(val_loader)
    return total_psnr / n, total_ssim / n, total_lpips / n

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

    generator = Generator(num_features=cfg['model']['num_features'], num_residual_blocks=cfg['model']['num_residual_blocks'], upscale_factor=cfg['data']['upscale_factor']).to(device)
    discriminator = Discriminator().to(device)
    print(f"Generator trainable parameters: {count_parameters(generator):,}")
    print(f"Discriminator trainable parameters: {count_parameters(discriminator):,}")

    optimizer_g = torch.optim.Adam(generator.parameters(), lr=cfg['train']['lr_g'])
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=cfg['train']['lr_d'])

    scheduler_g = ExponentialLR(optimizer_g, cfg['train']['lr_decay_g'])
    scheduler_d = ExponentialLR(optimizer_d, cfg['train']['lr_decay_d'])
    criterion = nn.BCEWithLogitsLoss()
    pixel_criterion = nn.MSELoss()
    vgg_criterion = nn.MSELoss()
    vgg_extractor = VGGFeatureExtractor().to(device)

    best_val_lpips = float('inf')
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

    if cfg['train']['pretrain'] == True:
        train_loss_steps = []
        train_pixel_losses_g = []
        train_perceptual_losses_g = []
        val_loss_steps = []
        val_psnr = []
        val_ssim = []
        val_lpips = []
        bicubic_psnr = []
        bicubic_ssim = []
        bicubic_lpips = []
        step = 0
        running_pixel_loss_g = 0.0
        running_pretraining_steps = 0

        pretrained_dir = os.path.join(args.exp_path, "pretrained_graphs")
        os.makedirs(pretrained_dir, exist_ok=True)
        for epoch in range(cfg['train']['pretrain_epochs']):
            #for lr, hr in train_loader:
            for lr, hr in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['train']['pretrain_epochs']}"):
                lr, hr = lr.to(device), hr.to(device)
                if cfg['data']['upscale_factor'] == 16:
                    lr = F.interpolate(lr, scale_factor=0.5, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
                
                sr = generator(lr)
                loss = pixel_criterion(sr, hr)
                optimizer_g.zero_grad()
                loss.backward()
                optimizer_g.step()

                running_pixel_loss_g += loss.item()
                running_pretraining_steps += 1
                if (step + 1) % cfg['train']['loss_interval'] == 0 and step != 0:
                    avg_pixel_loss_g = running_pixel_loss_g / running_pretraining_steps
                    train_loss_steps.append(step)
                    train_pixel_losses_g.append(avg_pixel_loss_g)
                    print(f"epoch {epoch+1}/{cfg['train']['pretrain_epochs']}  "
                        f"step={step+1} pixel_loss_g={avg_pixel_loss_g:.4f}")
                    running_pixel_loss_g = 0.0
                    running_pretraining_steps = 0

                if (step + 1) % cfg['train']['val_interval'] == 0 and step != 0:
                    psnr_score, ssim_score, lpips_score = evaluate_pretrain(generator, val_loader, cfg, device)
                    generator.train()
                    val_loss_steps.append(step)
                    val_psnr.append(psnr_score)
                    val_ssim.append(ssim_score)
                    val_lpips.append(lpips_score)
                    bicubic_psnr.append(bicubic_psnr_val)
                    bicubic_ssim.append(bicubic_ssim_val)
                    bicubic_lpips.append(bicubic_lpips_val)
                    print(f"SR PSNR={psnr_score:.4f}  SR SSIM={ssim_score:.4f}  SR LPIPS={lpips_score:.4f} "
                        f"LR PSNR={bicubic_psnr_val:.4f} LR SSIM={bicubic_ssim_val:.4f} LR LPIPS={bicubic_lpips_val:.4f}")
                    if psnr_score > best_val_psnr:
                        best_val_psnr = psnr_score

                        checkpoint_g = {
                            "model": generator.state_dict(),
                            "optimizer": optimizer_g.state_dict(),
                            "scheduler": scheduler_g.state_dict(),
                            "step": step,
                            "epoch": epoch,
                        }
                        save_checkpoint(
                            os.path.join(args.exp_path, "best_psnr_pretrained_model_g.pth"),
                            checkpoint_g,
                        )
                        print(f"  saved best checkpoint (psnr_score={psnr_score:.4f})")
                step += 1
            checkpoint_g = {
                "model": generator.state_dict(),
                "optimizer": optimizer_g.state_dict(),
                "scheduler": scheduler_g.state_dict(),
                "step": step,
                "epoch": epoch,
            }
            save_checkpoint(
                os.path.join(args.exp_path, "best_pretrained_model_g.pth"),
                checkpoint_g,
            )
            plot_curve(train_loss_steps, train_pixel_losses_g, None, None, True, "Pixel Loss", "Training pixel loss for generator", os.path.join(pretrained_dir, "pixel_loss_curve_g.png"))
            plot_curve(val_loss_steps, bicubic_psnr, val_loss_steps, val_psnr, False, "PSNR", "Validation PSNR", os.path.join(pretrained_dir, "PSNR_curve.png"))
            plot_curve(val_loss_steps, bicubic_ssim, val_loss_steps, val_ssim, False, "SSIM", "Validation SSIM", os.path.join(pretrained_dir, "SSIM_curve.png"))
            plot_curve(val_loss_steps, bicubic_lpips, val_loss_steps, val_lpips, False, "LPIPS", "Validation LPIPS", os.path.join(pretrained_dir, "LPIPS_curve.png"))
            scheduler_g.step()
        print("     Pretraining completed. Saving final plots.")
        with open(os.path.join(pretrained_dir, "metrics.json"), "w") as f:
            json.dump({"steps": val_loss_steps, "psnr": val_psnr, "ssim": val_ssim, "lpips": val_lpips}, f)

    if cfg['train']['fine_tune'] == True:
        train_loss_steps = []
        train_losses_d = []
        train_losses_g = []
        train_pixel_losses_g = []
        train_perceptual_losses_g = []
        val_loss_steps = []
        val_losses_d = []
        val_losses_g = []
        val_psnr = []
        val_ssim = []
        val_lpips = []
        bicubic_psnr = []
        bicubic_ssim = []
        bicubic_lpips = []
        step = 0
        running_loss_d = running_loss_g = running_perceptual_loss = running_pixel_loss = 0.0
        running_steps = 0
    
        optimizer_g = torch.optim.AdamW(generator.parameters(), lr=cfg['train']['lr_g'], weight_decay=cfg['train']['weight_decay'])
        optimizer_d = torch.optim.AdamW(discriminator.parameters(), lr=cfg['train']['lr_d'], weight_decay=cfg['train']['weight_decay'])
        scheduler_g = ExponentialLR(optimizer_g, cfg['train']['lr_decay_g'])
        scheduler_d = ExponentialLR(optimizer_d, cfg['train']['lr_decay_d'])
        checkpoint_path = os.path.join(args.exp_path, "best_pretrained_model_g.pth")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        generator.load_state_dict(checkpoint["model"])

        finetuned_dir = os.path.join(args.exp_path, "finetuned_graphs")
        os.makedirs(finetuned_dir, exist_ok=True)

        for epoch in range(cfg['train']['num_epochs']):
            #for lr, hr in train_loader:
            for lr, hr in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['train']['num_epochs']}"):
                lr, hr = lr.to(device), hr.to(device)
                if cfg['data']['upscale_factor'] == 16:
                    lr = F.interpolate(lr, scale_factor=0.5, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
                sr = generator(lr)

                d_out = discriminator(torch.cat([hr, sr.detach()], dim=0))
                real_preds, fake_preds = d_out.chunk(2)
                loss_d = criterion(real_preds, torch.ones_like(real_preds)) + criterion(fake_preds, torch.zeros_like(fake_preds))
                optimizer_d.zero_grad()
                loss_d.backward()
                optimizer_d.step()

                fake_preds_g = discriminator(sr)
                loss_vgg = vgg_criterion(vgg_extractor(sr), vgg_extractor(hr))
                loss_adv = criterion(fake_preds_g, torch.ones_like(fake_preds_g))
                loss_pixel = pixel_criterion(sr, hr)
                loss_g = cfg['train']['adv_weight'] * loss_adv + cfg['train']['vgg_weight'] * loss_vgg + cfg['train']['pixel_weight'] * loss_pixel
                optimizer_g.zero_grad()
                loss_g.backward()
                optimizer_g.step()

                running_loss_d += loss_d.item()
                running_loss_g += loss_adv.item()
                running_perceptual_loss += loss_vgg.item()
                running_pixel_loss += loss_pixel.item()
                running_steps += 1
                if (step + 1) % cfg['train']['loss_interval'] == 0 and step != 0:
                    avg_loss_d = running_loss_d / running_steps
                    avg_loss_g = running_loss_g / running_steps
                    avg_perceptual_loss_g = running_perceptual_loss / running_steps
                    avg_pixel_loss_g = running_pixel_loss / running_steps
                    train_loss_steps.append(step)
                    train_losses_d.append(avg_loss_d)
                    train_losses_g.append(avg_loss_g)
                    train_perceptual_losses_g.append(avg_perceptual_loss_g)
                    train_pixel_losses_g.append(avg_pixel_loss_g)
                    print(f"epoch {epoch+1}/{cfg['train']['num_epochs']}  "
                        f"step={step+1}  train_loss_d={avg_loss_d:.4f}  train_loss_g={avg_loss_g:.4f} perceptual_loss_g={avg_perceptual_loss_g:.4f} pixel_loss_g={avg_pixel_loss_g:.4f}")
                    running_loss_d = running_loss_g = running_perceptual_loss = running_pixel_loss = 0.0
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
            plot_curve(train_loss_steps, train_pixel_losses_g, None, None, True, "Pixel Loss", "Fine-tuned Training pixel loss for generator", os.path.join(finetuned_dir, "pixel_loss_curve_g_finetune.png"))
            save_plots(train_loss_steps, train_losses_d, train_losses_g, train_perceptual_losses_g, val_loss_steps, val_losses_d, val_losses_g, val_psnr, val_ssim, val_lpips, bicubic_psnr, bicubic_ssim, bicubic_lpips, finetuned_dir)
            scheduler_d.step()
            scheduler_g.step()
        print("     Fine-tune Training completed. Saving final plots.")
        plot_curve(train_loss_steps, train_pixel_losses_g, None, None, True, "Pixel Loss", "Fine-tuned Training pixel loss for generator", os.path.join(finetuned_dir, "pixel_loss_curve_g_finetune.png"))
        save_plots(train_loss_steps, train_losses_d, train_losses_g, train_perceptual_losses_g, val_loss_steps, val_losses_d, val_losses_g, val_psnr, val_ssim, val_lpips, bicubic_psnr, bicubic_ssim, bicubic_lpips, finetuned_dir)
        with open(os.path.join(finetuned_dir, "metrics.json"), "w") as f:
            json.dump({"steps": val_loss_steps, "psnr": val_psnr, "ssim": val_ssim, "lpips": val_lpips}, f)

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
            filename = os.path.basename(test_loader.dataset.hr_paths[idx])
            img_name = os.path.splitext(filename)[0]
            lr, hr = lr.to(device), hr.to(device)
            if cfg['data']['upscale_factor'] == 16:
                lr = F.interpolate(lr, scale_factor=0.5, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
            if cfg['test']['sigma'] > 0.0:
                lr = add_noise(lr, cfg['test']['sigma'])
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

    #train(args, cfg)
    evaluate_test(cfg, args.exp_path)


if __name__ == "__main__":
    main()