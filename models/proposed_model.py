
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1)
        )

    def forward(self, x):
        return x + 0.1 * self.block(x)


class ProposedSR(nn.Module):
    def __init__(self, scale=4, channels=32):
        super().__init__()

        self.scale = scale

        self.head = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.body = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(6)]
        )

        self.tail = nn.Conv2d(channels, 1, 3, padding=1)

        nn.init.normal_(self.tail.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x):

        baseline = F.interpolate(
            x,
            scale_factor=self.scale,
            mode="bicubic",
            align_corners=False
        )

        features = self.head(x)
        features = self.body(features) + features

        correction = self.tail(features)

        correction = F.interpolate(
            correction,
            scale_factor=self.scale,
            mode="bilinear",
            align_corners=False
        )

        return baseline + correction
