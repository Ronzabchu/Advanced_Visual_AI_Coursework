# LPIPS: Zhang et al., "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric", 2018
# arXiv:1801.03924 — https://arxiv.org/abs/1801.03924

import torch
import torch.nn as nn
import lpips
from torchmetrics.image import StructuralSimilarityIndexMeasure

_ssim_fn = None
_lpips_fn = None


def _get_ssim(device):
    global _ssim_fn
    if _ssim_fn is None or next(_ssim_fn.parameters(), torch.tensor(0)).device != device:
        _ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    return _ssim_fn


def _get_lpips(device):
    global _lpips_fn
    if _lpips_fn is None or next(_lpips_fn.parameters()).device != device:
        _lpips_fn = lpips.LPIPS(net='alex').to(device)
    return _lpips_fn


def compute_psnr(sr, hr):
    mse = nn.functional.mse_loss(sr, hr)
    return (10 * torch.log10(1.0 / mse)).item()


def compute_ssim(sr, hr):
    return _get_ssim(sr.device)(sr, hr).item()


def compute_lpips(sr, hr):
    return _get_lpips(sr.device)(sr, hr, normalize=True).item()
