import random
from typing import Tuple
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from torchvision.datasets import GTSRB
from src.augmentations import RealisticOcclusionAugmentor


class SyntheticTrafficSignFallback(Dataset):
    """
    Lightweight geometric traffic sign generator used when offline or running fast unit tests.
    Generates 43 distinct color/shape/symbol sign archetypes so the full pipeline runs anywhere.
    """

    def __init__(self, num_samples: int = 2000, num_classes: int = 43, img_size: int = 48, seed: int = 42):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.img_size = img_size
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[Image.Image, int]:
        label = idx % self.num_classes
        r = random.Random(idx * 997 + label)
        bg_shade = r.randint(55, 130)
        img = Image.new("RGB", (self.img_size, self.img_size), (bg_shade, bg_shade + 5, bg_shade + 10))
        draw = ImageDraw.Draw(img)

        palettes = [(215, 35, 35), (25, 85, 205), (240, 195, 25), (235, 235, 235)]
        border_col = palettes[label % len(palettes)]
        inner_col = (245, 245, 245) if label % 3 != 1 else (30, 90, 210)

        pad = r.randint(4, 7)
        shape_type = label % 3
        if shape_type == 0:  # Circular regulatory sign
            draw.ellipse([pad, pad, self.img_size - pad, self.img_size - pad], fill=inner_col, outline=border_col, width=4)
        elif shape_type == 1:  # Triangular warning sign
            pts = [(self.img_size // 2, pad), (self.img_size - pad, self.img_size - pad), (pad, self.img_size - pad)]
            draw.polygon(pts, fill=inner_col, outline=border_col)
        else:  # Diamond / Octagonal sign
            mid = self.img_size // 2
            pts = [(mid, pad), (self.img_size - pad, mid), (mid, self.img_size - pad), (pad, mid)]
            draw.polygon(pts, fill=border_col, outline=(255, 255, 255))

        # Class-specific inner glyph
        glyph_col = (25, 25, 25) if inner_col == (245, 245, 245) else (255, 255, 255)
        bar_w = (label % 5) + 2
        draw.line([(16, 24), (32, 24)], fill=glyph_col, width=bar_w)
        if label % 2 == 0:
            draw.line([(24, 16), (24, 32)], fill=glyph_col, width=bar_w)

        return img, label


class RoadSignOcclusionDataset(Dataset):
    """
    Wraps GTSRB (or SyntheticTrafficSignFallback) and applies RealisticOcclusionAugmentor
    to produce (image_tensor, sign_class_label, occlusion_binary_label).
    """

    def __init__(
        self,
        base_dataset: Dataset,
        img_size: int = 48,
        occlusion_prob: float = 0.50,
        is_train: bool = True,
        seed: int = 42,
    ):
        self.base_dataset = base_dataset
        self.img_size = img_size
        self.augmentor = RealisticOcclusionAugmentor(occlusion_prob=occlusion_prob, seed=seed)

        if is_train:
            self.tensor_transform = T.Compose([
                T.Resize((img_size, img_size)),
                T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
                T.RandomRotation(degrees=10),
                T.ToTensor(),
                T.Normalize(mean=[0.3403, 0.3121, 0.3214], std=[0.2724, 0.2608, 0.2669]),
            ])
        else:
            self.tensor_transform = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.3403, 0.3121, 0.3214], std=[0.2724, 0.2608, 0.2669]),
            ])

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        img, class_label = self.base_dataset[idx]
        img_resized = img.resize((self.img_size, self.img_size))
        occluded_img, is_occluded, _ = self.augmentor(img_resized)
        tensor_img = self.tensor_transform(occluded_img)
        return (
            tensor_img,
            torch.tensor(class_label, dtype=torch.long),
            torch.tensor(is_occluded, dtype=torch.float32),
        )


def build_datasets(data_dir: str = "./data", use_synthetic: bool = False, img_size: int = 48):
    if not use_synthetic:
        try:
            train_base = GTSRB(root=data_dir, split="train", download=True)
            test_base = GTSRB(root=data_dir, split="test", download=True)
            print(f"[Dataset] Loaded official GTSRB: train={len(train_base)}, test={len(test_base)}")
        except Exception as exc:
            print(f"[Dataset] GTSRB download unavailable ({exc}). Falling back to SyntheticTrafficSignFallback.")
            use_synthetic = True

    if use_synthetic:
        train_base = SyntheticTrafficSignFallback(num_samples=1720, num_classes=43, img_size=img_size, seed=42)
        test_base = SyntheticTrafficSignFallback(num_samples=430, num_classes=43, img_size=img_size, seed=99)
        print(f"[Dataset] Loaded Synthetic Traffic Sign Dataset: train={len(train_base)}, test={len(test_base)}")

    train_ds = RoadSignOcclusionDataset(train_base, img_size=img_size, occlusion_prob=0.50, is_train=True, seed=42)
    test_ds = RoadSignOcclusionDataset(test_base, img_size=img_size, occlusion_prob=0.50, is_train=False, seed=108)
    return train_ds, test_ds
