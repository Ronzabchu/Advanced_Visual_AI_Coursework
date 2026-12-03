# Architecture based on SRGAN:
# Ledig et al., "Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network", 2017
# arXiv:1609.04802 — https://arxiv.org/abs/1609.04802

import math
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channels),
        )
    def forward(self, x):
        return x + self.block(x)

class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, upscale_factor: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * (upscale_factor**2), kernel_size=3, stride=1, padding=1),
            nn.PixelShuffle(upscale_factor),
            nn.ReLU()
        )
    def forward(self, x):
        return self.block(x)
    
class Generator(nn.Module):
    def __init__(self, 
                 in_channels: int = 3,
                 out_channels: int = 3,
                 num_features: int = 64,
                 num_residual_blocks: int = 16,
                 upscale_factor: int = 8
    ):
        super().__init__()

        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=9, stride=1, padding=4)
        )

        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(num_features) for _ in range(num_residual_blocks)]
        )

        num_upsample_blocks = int(math.log2(upscale_factor))
        self.upsample_blocks = nn.Sequential(
            *[UpsampleBlock(num_features, upscale_factor=2) for _ in range(num_upsample_blocks)]
        )

        self.final_conv = nn.Sequential(
            nn.Conv2d(num_features, out_channels, kernel_size=9, stride=1, padding=4)
        )


    def forward(self, x):
        x = self.initial_conv(x)
        x = x + self.residual_blocks(x)
        x = self.upsample_blocks(x)
        x = self.final_conv(x)
        return x
    
class Discriminator(nn.Module):
    def __init__(self, in_channels: int = 3, 
                 num_features: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, num_features, kernel_size=3, stride=1, padding=1)),
            nn.LeakyReLU(0.2),

            spectral_norm(nn.Conv2d(num_features, num_features, kernel_size=3, stride=2, padding=1)),
            #nn.BatchNorm2d(num_features),
            nn.LeakyReLU(0.2),

            spectral_norm(nn.Conv2d(num_features, num_features * 2, kernel_size=3, stride=1, padding=1)),
            #nn.BatchNorm2d(num_features * 2),
            nn.LeakyReLU(0.2),

            spectral_norm(nn.Conv2d(num_features * 2, num_features * 2, kernel_size=3, stride=2, padding=1)),
            #nn.BatchNorm2d(num_features * 2),
            nn.LeakyReLU(0.2),

            spectral_norm(nn.Conv2d(num_features * 2, num_features * 4, kernel_size=3, stride=1, padding=1)),
            #nn.BatchNorm2d(num_features * 4),
            nn.LeakyReLU(0.2),

            spectral_norm(nn.Conv2d(num_features * 4, num_features * 4, kernel_size=3, stride=2, padding=1)),
            #nn.BatchNorm2d(num_features * 4),
            nn.LeakyReLU(0.2),

            spectral_norm(nn.Conv2d(num_features * 4, num_features * 8, kernel_size=3, stride=1, padding=1)),
            #nn.BatchNorm2d(num_features * 8),
            nn.LeakyReLU(0.2),

            spectral_norm(nn.Conv2d(num_features * 8, num_features * 8, kernel_size=3, stride=2, padding=1)),
            #nn.BatchNorm2d(num_features * 8),
            nn.LeakyReLU(0.2),

            nn.AdaptiveAvgPool2d(1),
        )
        # Output layer: input size = 1024, output size = 1 (probability of being real or fake)
        self.classifier = spectral_norm(nn.Linear(num_features * 8, 1))

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0),-1)

        x = self.classifier(x)
        return x

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
