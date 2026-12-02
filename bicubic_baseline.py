import argparse
import os
import glob
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from utils.metrics import compute_psnr, compute_ssim, compute_lpips


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scale', type=int, default=8, choices=[8, 16])
    parser.add_argument('--output', default='bicubic_baseline')
    parser.add_argument('--sigma', type=float, default=0.0)
    parser.add_argument('--num_images', type=int, default=10)
    args = parser.parse_args()

    hr_paths = sorted(glob.glob(os.path.join("data", "HR_Valid", "*.png")))
    lr_paths = sorted(glob.glob(os.path.join("data", "LR_Valid", "*.png")))
    assert len(hr_paths) == len(lr_paths)

    num = min(args.num_images, len(hr_paths))
    os.makedirs(args.output, exist_ok=True)
    to_tensor = transforms.ToTensor()

    results_path = os.path.join(args.output, "summary.txt")
    total_psnr = total_ssim = total_lpips = 0.0

    with open(results_path, "w") as f:
        f.write(f"Bicubic baseline x{args.scale} - {num} images\n\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        for i in range(num):
            hr = to_tensor(Image.open(hr_paths[i]).convert("RGB")).unsqueeze(0).to(device)
            lr = to_tensor(Image.open(lr_paths[i]).convert("RGB")).unsqueeze(0).to(device)

            if args.scale == 16:
                lr = F.interpolate(lr, scale_factor=0.5, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)

            if args.sigma > 0.0:
                lr = (lr + torch.randn_like(lr) * args.sigma).clamp(0, 1)

            bicubic = F.interpolate(lr, size=(hr.shape[2], hr.shape[3]), mode='bicubic', align_corners=False).clamp(0, 1)

            psnr = compute_psnr(bicubic, hr)
            ssim = compute_ssim(bicubic, hr)
            lpips = compute_lpips(bicubic, hr)
            total_psnr += psnr
            total_ssim += ssim
            total_lpips += lpips

            img_name = os.path.splitext(os.path.basename(hr_paths[i]))[0]
            transforms.ToPILImage()(bicubic.squeeze(0).cpu()).save(os.path.join(args.output, f"{img_name}.png"))

            with open(results_path, "a") as f:
                f.write(f"Image: {img_name}\n")
                f.write(f"  PSNR: {psnr:.4f}  SSIM: {ssim:.4f}  LPIPS: {lpips:.4f}\n\n")

            print(f"{img_name}  PSNR={psnr:.4f}  SSIM={ssim:.4f}  LPIPS={lpips:.4f}")

    avg_psnr = total_psnr / num
    avg_ssim = total_ssim / num
    avg_lpips = total_lpips / num

    with open(results_path, "a") as f:
        f.write(f"Average PSNR: {avg_psnr:.4f}\n")
        f.write(f"Average SSIM: {avg_ssim:.4f}\n")
        f.write(f"Average LPIPS: {avg_lpips:.4f}\n")

    print(f"\nAverage  PSNR={avg_psnr:.4f}  SSIM={avg_ssim:.4f}  LPIPS={avg_lpips:.4f}")


if __name__ == "__main__":
    main()
