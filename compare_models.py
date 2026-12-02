import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True, help='Image number e.g. 0801')
    parser.add_argument('--crop_x', type=int, default=None, help='Crop top-left x (on HR image)')
    parser.add_argument('--crop_y', type=int, default=None, help='Crop top-left y (on HR image)')
    parser.add_argument('--crop_size', type=int, default=256, help='Crop size in pixels (on HR image)')
    parser.add_argument('--output', default='comparisons', help='Output folder')
    args = parser.parse_args()

    img_id = args.image

    paths = {
        "HR Ground Truth": os.path.join("data", "HR_Valid", f"{img_id}.png"),
        "Bicubic": os.path.join("bicubic_baseline_x8", f"{img_id}.png"),
        "DIP": os.path.join("exp_dip", "test11", img_id, f"{img_id}.png"),
        "SRGAN": os.path.join("exp_gan", "test14", "images", f"{img_id}.png"),
        "SwinIR": os.path.join("exp_swinir", "test1", "images", f"{img_id}.png"),
    }

    for name, path in paths.items():
        if not os.path.exists(path):
            print(f"WARNING: {name} image not found at {path}")

    images = {}
    for name, path in paths.items():
        if os.path.exists(path):
            images[name] = Image.open(path).convert("RGB")

    if not images:
        print("No images found.")
        return

    hr = images.get("HR Ground Truth")
    if hr is None:
        print("HR ground truth not found, cannot determine crop.")
        return

    w, h = hr.size
    if args.crop_x is not None and args.crop_y is not None:
        cx, cy = args.crop_x, args.crop_y
    else:
        cx = (w - args.crop_size) // 2
        cy = (h - args.crop_size) // 2

    cs = args.crop_size
    crop_box = (cx, cy, cx + cs, cy + cs)

    fig, axes = plt.subplots(1, len(images), figsize=(6 * len(images), 7))
    if len(images) == 1:
        axes = [axes]

    for ax, (name, img) in zip(axes, images.items()):
        cropped = img.crop(crop_box)
        ax.imshow(cropped, interpolation='nearest')
        ax.set_title(name, fontsize=20, fontweight='bold', pad=12)
        ax.axis('off')

    fig.tight_layout()

    os.makedirs(args.output, exist_ok=True)
    save_path = os.path.join(args.output, f"{img_id}_comparison.png")
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved to {save_path}")


if __name__ == "__main__":
    main()
