import argparse
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ExponentialLR
from models.gan import Generator, Discriminator, count_parameters
from utils.dataloader import DIV2KDataset, get_dataloaders
from utils.metrics import compute_psnr, compute_ssim, compute_lpips
from util import (
    build_env,
    initialize_seed,
    load_config,
    save_checkpoint
)

def evaluate(generator, discriminator, val_loader, criterion, device):
    generator.eval()
    discriminator.eval()
    total_loss_d = total_loss_g = total_psnr = total_ssim = total_lpips = 0.0
    with torch.no_grad():
        for lr, hr in val_loader:
            lr, hr = lr.to(device), hr.to(device)
            sr = generator(lr)
            min_h = min(sr.shape[2], hr.shape[2])
            min_w = min(sr.shape[3], hr.shape[3])
            sr = sr[:, :, :min_h, :min_w]
            hr = hr[:, :, :min_h, :min_w]

            real_preds = discriminator(hr)
            fake_preds = discriminator(sr)
            total_loss_d += criterion(real_preds, torch.ones_like(real_preds)).item() + criterion(fake_preds, torch.zeros_like(fake_preds)).item()
            total_loss_g += criterion(fake_preds, torch.ones_like(fake_preds)).item()
            total_psnr += compute_psnr(sr, hr)
            total_ssim += compute_ssim(sr, hr)
            total_lpips += compute_lpips(sr, hr)

    return total_loss_d/len(val_loader), total_loss_g/len(val_loader), total_psnr/len(val_loader), total_ssim/len(val_loader), total_lpips/len(val_loader)

def plot_curve(train_steps, train_vals, val_steps, val_vals, ylabel, title, save_path):
    if train_steps is not None:
        plt.plot(train_steps, train_vals, label="Training")
    plt.plot(val_steps, val_vals, label="Validation")
    plt.xlabel("Training step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def train(args, cfg):
    train_loader, val_loader = get_dataloaders(data_root="data", batch_size = cfg['train']['batch_size'], patch_size = cfg['train']['patch_size'], num_workers = cfg['train']['num_workers'], augment = cfg['train']['augment'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    generator = Generator(num_features=cfg['model']['num_features'], num_residual_blocks=cfg['model']['num_residual_blocks']).to(device)
    discriminator = Discriminator().to(device)
    print(f"Generator trainable parameters: {count_parameters(generator):,}")
    print(f"Discriminator trainable parameters: {count_parameters(discriminator):,}")

    optimizer_g = torch.optim.AdamW(generator.parameters(), lr=cfg['train']['lr_g'], weight_decay=cfg['train']['weight_decay'])
    optimizer_d = torch.optim.AdamW(discriminator.parameters(), lr=cfg['train']['lr_d'], weight_decay=cfg['train']['weight_decay'])

    scheduler_g = ExponentialLR(optimizer_g, cfg['train']['lr_decay_g'])
    scheduler_d = ExponentialLR(optimizer_d, cfg['train']['lr_decay_d'])
    criterion = nn.BCEWithLogitsLoss()

    best_val_psnr = 0.0

    step = 0

    train_loss_steps = []
    train_losses_d = []
    train_losses_g = []
    val_loss_steps = []
    val_losses_d = []
    val_losses_g = []
    val_psnr = []
    val_ssim = []
    val_lpips = []
    running_loss_d = running_loss_g = 0.0
    running_steps = 0

    for epoch in range(cfg['train']['num_epochs']):
        for lr, hr in train_loader:
            lr, hr = lr.to(device), hr.to(device)

            sr = generator(lr)

            real_preds = discriminator(hr)
            fake_preds = discriminator(sr.detach())
            loss_d = criterion(real_preds, torch.ones_like(real_preds)) + criterion(fake_preds, torch.zeros_like(fake_preds))
            optimizer_d.zero_grad()
            loss_d.backward()
            optimizer_d.step()

            fake_preds_g = discriminator(sr)
            loss_g = criterion(fake_preds_g, torch.ones_like(fake_preds_g))
            optimizer_g.zero_grad()
            loss_g.backward()
            optimizer_g.step()

            running_loss_d += loss_d.item()
            running_loss_g += loss_g.item()
            running_steps += 1
            if step + 1 % cfg['train']['loss_interval'] == 0 and step != 0:
                avg_loss_d = running_loss_d / running_steps
                avg_loss_g = running_loss_g / running_steps
                train_loss_steps.append(step)
                train_losses_d.append(avg_loss_d)
                train_losses_g.append(avg_loss_g)
                print(f"epoch {epoch+1}/{cfg['train']['num_epochs']}  "
                      f"step={step}  train_loss_d={avg_loss_d:.4f}  train_loss_g={avg_loss_g:.4f}")
                running_loss_d = running_loss_g = 0.0
                running_steps = 0

            if step + 1 % cfg['train']['val_interval'] == 0 and step != 0:
                val_loss_d, val_loss_g, psnr_score, ssim_score, lpips_score = evaluate(generator, discriminator, val_loader, criterion, device)
                generator.train()
                discriminator.train()
                val_loss_steps.append(step)
                val_losses_d.append(val_loss_d)
                val_losses_g.append(val_loss_g)
                val_psnr.append(psnr_score)
                val_ssim.append(ssim_score)
                val_lpips.append(lpips_score)
                print(f"  val_loss_d={val_loss_d:.4f}  val_loss_g={val_loss_g:.4f}  "
                      f"PSNR={psnr_score:.4f}  SSIM={ssim_score:.4f}  LPIPS={lpips_score:.4f}")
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
                        os.path.join(args.exp_path, "best_model_g.pth"),
                        checkpoint_g,
                    )
                    print(f"  saved best checkpoint (psnr_score={psnr_score:.4f})")
            step += 1
        scheduler_d.step()
        scheduler_g.step()


    plot_curve(train_loss_steps, train_losses_d, val_loss_steps, val_losses_d, "Loss", "Training and validation loss for discriminator", os.path.join(args.exp_path, "loss_curve_d.png"))
    plot_curve(train_loss_steps, train_losses_g, val_loss_steps, val_losses_g, "Loss", "Training and validation loss for generator", os.path.join(args.exp_path, "loss_curve_g.png"))
    plot_curve(None, None, val_loss_steps, val_psnr, "PSNR", "Validation PSNR", os.path.join(args.exp_path, "PSNR_curve.png"))
    plot_curve(None, None, val_loss_steps, val_ssim, "SSIM", "Validation SSIM", os.path.join(args.exp_path, "SSIM_curve.png"))
    plot_curve(None, None, val_loss_steps, val_lpips, "LPIPS", "Validation LPIPS", os.path.join(args.exp_path, "LPIPS_curve.png"))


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


if __name__ == "__main__":
    main()