import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image

class DIV2KDataset(Dataset):
    def __init__(self, hr_dir, lr_dir, patch_size=None, augment=False):
        """
        Args:
            hr_dir: path to high-resolution images
            lr_dir: path to low-resolution images
            patch_size: if set, randomly crop patches (for training)
            augment: random flips/rotations (for training)
        """
        self.hr_paths = sorted(glob.glob(os.path.join(hr_dir, "*.png")))
        self.lr_paths = sorted(glob.glob(os.path.join(lr_dir, "*.png")))
        self.patch_size = patch_size
        self.augment = augment

        assert len(self.hr_paths) == len(self.lr_paths), \
            f"Mismatch: {len(self.hr_paths)} HR vs {len(self.lr_paths)} LR images"

    def __len__(self):
        return len(self.hr_paths)

    def __getitem__(self, idx):
        hr = Image.open(self.hr_paths[idx]).convert("RGB")
        lr = Image.open(self.lr_paths[idx]).convert("RGB")

        if self.patch_size:
            hr, lr = self._random_crop(hr, lr)

        hr = transforms.ToTensor()(hr)
        lr = transforms.ToTensor()(lr)

        if self.augment:
            hr, lr = self._augment(hr, lr)

        return lr, hr

    def _random_crop(self, hr, lr):
        # PIL uses .size == (width, height)
        lr_w, lr_h = lr.size
        scale = hr.size[1] // lr_h  # should be 8
        lr_patch = self.patch_size // scale

        top = torch.randint(0, lr_h - lr_patch + 1, (1,)).item()
        left = torch.randint(0, lr_w - lr_patch + 1, (1,)).item()

        # PIL crop box is (left, upper, right, lower)
        lr = lr.crop((left, top, left + lr_patch, top + lr_patch))
        hr = hr.crop((left * scale, top * scale,
                      (left + lr_patch) * scale, (top + lr_patch) * scale))

        return hr, lr

    def _augment(self, hr, lr):
        # Random horizontal flip
        if torch.rand(1) > 0.5:
            hr = torch.flip(hr, [2])
            lr = torch.flip(lr, [2])

        # Random vertical flip
        if torch.rand(1) > 0.5:
            hr = torch.flip(hr, [1])
            lr = torch.flip(lr, [1])

        # Random 90-degree rotation
        k = torch.randint(0, 4, (1,)).item()
        if k > 0:
            hr = torch.rot90(hr, k, [1, 2])
            lr = torch.rot90(lr, k, [1, 2])

        return hr, lr


def get_dataloaders(data_root, batch_size=16, patch_size=256, num_workers=4, augment=False, val_split=None):
    train_set = DIV2KDataset(
        hr_dir=os.path.join(data_root, "HR_Train"),
        lr_dir=os.path.join(data_root, "LR_Train"),
        patch_size=patch_size,
        augment=augment,
    )

    test_set = DIV2KDataset(
        hr_dir=os.path.join(data_root, "HR_Valid"),
        lr_dir=os.path.join(data_root, "LR_Valid"),
        patch_size=None,
        augment=False,
    )
    if val_split is not None:
        val_set = DIV2KDataset(
            hr_dir=os.path.join(data_root, "HR_Train"),
            lr_dir=os.path.join(data_root, "LR_Train"),
            patch_size=None,
            augment=False,
        )
        n = len(train_set)
        train_subset = Subset(train_set, range(0, n - val_split))
        val_subset = Subset(val_set, range(n - val_split, n))

        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
        )

        val_loader = DataLoader(
            val_subset,
            batch_size=1,  # full images at validation
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
        )

        test_loader = DataLoader(
            test_set, 
            batch_size=1, 
            shuffle=False,
            num_workers=num_workers, 
            pin_memory=True,
            persistent_workers=num_workers > 0)

        return train_loader, val_loader, test_loader
    else:
        train_loader = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
        )

        val_loader = DataLoader(
            test_set,
            batch_size=1,  # full images at validation
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
        )
        return train_loader, val_loader
