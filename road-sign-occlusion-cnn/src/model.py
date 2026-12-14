import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention to highlight unobstructed sign regions."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        weights = x.mean(dim=(2, 3))
        weights = F.relu(self.fc1(weights))
        weights = torch.sigmoid(self.fc2(weights)).view(b, c, 1, 1)
        return x * weights


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool: bool = True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(out_ch)
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.se(x)
        return self.pool(x)


class MultiTaskRoadSignCNN(nn.Module):
    """
    Multi-Task CNN Architecture for Autonomous Vehicle Sign Perception:
      - Shared Feature Extractor Backbone (3 hierarchical Conv-BN-ReLU-SE blocks)
      - Head 1 (Classification): 43-class traffic sign logits
      - Head 2 (Occlusion Detection): Binary logit predicting whether sign visibility is degraded
    """

    def __init__(self, num_classes: int = 43, dropout_rate: float = 0.30):
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBlock(3, 32, pool=True),     # 48x48 -> 24x24
            ConvBlock(32, 64, pool=True),    # 24x24 -> 12x12
            ConvBlock(64, 128, pool=True),   # 12x12 -> 6x6
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)

        # Task 1 Head: Road Sign Classification
        self.sign_classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes),
        )

        # Task 2 Head: Binary Occlusion Detection (Safety Integrity Monitor)
        self.occlusion_detector = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor):
        features = self.backbone(x)
        pooled = self.global_pool(features).flatten(1)
        shared = self.dropout(pooled)

        sign_logits = self.sign_classifier(shared)
        occlusion_logit = self.occlusion_detector(shared).squeeze(-1)
        return sign_logits, occlusion_logit
