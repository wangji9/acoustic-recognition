"""Model architectures used by the historical DCASE 2026 runs."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, max(4, ch // r)),
            nn.ReLU(inplace=True),
            nn.Linear(max(4, ch // r), ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x).view(x.size(0), x.size(1), 1, 1)
        return x * w


class ConvAESE(nn.Module):
    """2D Convolutional Autoencoder with Squeeze-and-Excitation Attention."""

    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.GELU(), SEBlock(32),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.GELU(), SEBlock(64),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.GELU(), SEBlock(128),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z)


class ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x):
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        out = F.gelu(out + self.shortcut(x))
        return out


class ResNetEncoder(nn.Module):
    """ResNet-SE embedding network used by the historical benchmark."""

    def __init__(self, emb_dim: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.layer1 = ResBlock(32, 32, stride=1)
        self.layer2 = ResBlock(32, 64, stride=2)
        self.layer3 = ResBlock(64, 128, stride=2)
        self.layer4 = ResBlock(128, 256, stride=2)
        self.head = nn.Sequential(
            nn.Linear(256 * 2, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x):
        h = self.stem(x)
        h = self.layer4(self.layer3(self.layer2(self.layer1(h))))
        # Mean + Std statistics pooling (standard in SOTA ASD)
        mean = h.mean(dim=(-2, -1))
        std = h.std(dim=(-2, -1)).clamp_min(1e-5)
        emb = self.head(torch.cat([mean, std], dim=1))
        return F.normalize(emb, p=2, dim=1)


class SubClusterAdaCos(nn.Module):
    """Fixed-scale sub-cluster classification loss used by the historical benchmark."""

    def __init__(self, num_classes: int, emb_dim: int = 128, n_subclusters: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.n_subclusters = n_subclusters
        self.s = math.sqrt(2.0) * math.log(max(2, num_classes * n_subclusters - 1))
        self.W = nn.Parameter(torch.randn(num_classes * n_subclusters, emb_dim))
        nn.init.xavier_uniform_(self.W)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        W_norm = F.normalize(self.W, p=2, dim=1)
        cos = F.linear(emb, W_norm).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        # Aggregate sub-cluster logits per class via log-sum-exp
        cos_sub = cos.view(-1, self.num_classes, self.n_subclusters)
        logits = torch.logsumexp(self.s * cos_sub, dim=2)
        return F.cross_entropy(logits, labels)
