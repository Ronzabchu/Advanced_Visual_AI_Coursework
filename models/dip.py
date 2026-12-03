"""
Deep Image Prior model for super-resolution.

Based on: Ulyanov et al., "Deep Image Prior", 2018
arXiv:1711.10925 — https://arxiv.org/abs/1711.10925
Adapted from lab code for COMSM0160.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> LeakyReLU block with optional reflection padding."""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, pad='reflection'):
        super().__init__()
        padding = kernel_size // 2
        if pad == 'reflection' and padding > 0:
            self.block = nn.Sequential(
                nn.ReflectionPad2d(padding),
                nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=0),
                nn.BatchNorm2d(out_ch),
                nn.LeakyReLU(0.2, inplace=True),
            )
        else:
            self.block = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding),
                nn.BatchNorm2d(out_ch),
                nn.LeakyReLU(0.2, inplace=True),
            )

    def forward(self, x):
        return self.block(x)


class EncoderBlock(nn.Module):
    """Two convolutions with stride-2 downsampling on the first."""
    def __init__(self, in_ch, out_ch, pad='reflection'):
        super().__init__()
        self.block = nn.Sequential(
            ConvBlock(in_ch, out_ch, kernel_size=3, stride=2, pad=pad),
            ConvBlock(out_ch, out_ch, kernel_size=3, stride=1, pad=pad),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    """Upsample -> BatchNorm -> Conv -> Conv (with 1x1)."""
    def __init__(self, in_ch, out_ch, upsample_mode='bilinear', pad='reflection'):
        super().__init__()
        #self.upsample = nn.Upsample(scale_factor=2, mode=upsample_mode)
        self.bn = nn.BatchNorm2d(in_ch)
        self.conv1 = ConvBlock(in_ch, out_ch, kernel_size=3, pad=pad)
        self.conv2 = ConvBlock(out_ch, out_ch, kernel_size=1, pad=pad)

    def forward(self, x):
        #x = self.upsample(x)
        x = self.bn(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class SkipBlock(nn.Module):
    """1x1 convolution skip connection."""
    def __init__(self, in_ch, out_ch, pad='reflection'):
        super().__init__()
        self.block = ConvBlock(in_ch, out_ch, kernel_size=1, pad=pad)

    def forward(self, x):
        return self.block(x)


class DIPNetwork(nn.Module):
    """
    Deep Image Prior encoder-decoder with skip connections.

    Takes a noise tensor at HR resolution and outputs an RGB image.
    The architecture acts as an implicit prior over natural images.

    Args:
        input_depth: number of channels in the noise input
        output_channels: number of output channels (3 for RGB)
        num_scales: number of encoder/decoder stages
        channels_down: channels per encoder stage
        channels_up: channels per decoder stage
        channels_skip: channels per skip connection
        upsample_mode: interpolation mode for upsampling
        pad: padding mode ('reflection' or 'zero')
    """
    def __init__(self, input_depth=32, output_channels=3, num_scales=5,
                 channels_down=128, channels_up=128, channels_skip=4,
                 upsample_mode='bilinear', pad='reflection'):
        super().__init__()

        self.num_scales = num_scales

        # Allow per-scale channel counts or a single value for all
        down = [channels_down] * num_scales if isinstance(channels_down, int) else channels_down
        up = [channels_up] * num_scales if isinstance(channels_up, int) else channels_up
        skip = [channels_skip] * num_scales if isinstance(channels_skip, int) else channels_skip

        # Encoder blocks
        self.encoders = nn.ModuleList()
        in_ch = input_depth
        for i in range(num_scales):
            self.encoders.append(EncoderBlock(in_ch, down[i], pad=pad))
            in_ch = down[i]

        # Skip connection blocks
        self.skips = nn.ModuleList()
        in_ch = input_depth
        for i in range(num_scales):
            self.skips.append(SkipBlock(in_ch, skip[i], pad=pad))
            in_ch = down[i]

        # Decoder blocks
        self.decoders = nn.ModuleList()
        for i in range(num_scales - 1, -1, -1):
            # Input channels = skip channels + channels from deeper level
            from_deeper = down[i] if i == num_scales - 1 else up[i + 1]
            dec_in = skip[i] + from_deeper
            self.decoders.append(DecoderBlock(dec_in, up[i], upsample_mode=upsample_mode, pad=pad))

        # Final 1x1 conv to RGB + sigmoid
        self.output = nn.Sequential(
            nn.Conv2d(up[0], output_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Encode — save features at each scale for skip connections
        encoder_features = [x]
        h = x
        for encoder in self.encoders:
            h = encoder(h)
            encoder_features.append(h)

        # Decode — upsample and concatenate with skip features
        h = encoder_features[-1]
        for i, decoder in enumerate(self.decoders):
            skip_idx = self.num_scales - 1 - i
            skip_feat = self.skips[skip_idx](encoder_features[skip_idx])
            h = nn.functional.interpolate(h, size=skip_feat.shape[2:], mode='bilinear', align_corners=False)
            h = torch.cat([skip_feat, h], dim=1)
            h = decoder(h)

        return self.output(h)


def get_noise(depth, spatial_size, device='cuda'):
    """Generate a random noise tensor as network input."""
    return torch.randn(1, depth, spatial_size[0], spatial_size[1], device=device)