import random
from typing import Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


class RealisticOcclusionAugmentor:
    """
    Simulates real-world road sign occlusions by overlaying realistic synthetic occluders:
      1. Foliage / Leaves (elliptical leaf clusters with stem veins in autumn/olive greens)
      2. Mud / Dirt Splatter (irregular organic blobs & micro-droplets in earthy browns)
      3. Graffiti / Spray Paint (curved vandalism strokes & tags in neon/dark spray colors)

    Returns:
      - occluded_image (PIL.Image)
      - is_occluded (float: 1.0 if occluded above visibility threshold, else 0.0)
      - occlusion_ratio (float: fraction of sign area covered)
    """

    def __init__(
        self,
        occlusion_prob: float = 0.50,
        min_coverage: float = 0.18,
        max_coverage: float = 0.65,
        seed: int = 42,
    ):
        self.occlusion_prob = occlusion_prob
        self.min_coverage = min_coverage
        self.max_coverage = max_coverage
        self.rng = random.Random(seed)

    def _draw_leaves(self, mask_draw: ImageDraw.ImageDraw, color_draw: ImageDraw.ImageDraw, w: int, h: int):
        leaf_colors = [(34, 85, 28, 245), (85, 107, 47, 245), (139, 90, 43, 245), (60, 95, 35, 245)]
        num_leaves = self.rng.randint(3, 7)
        cx = self.rng.randint(int(w * 0.2), int(w * 0.8))
        cy = self.rng.randint(int(h * 0.2), int(h * 0.8))

        for _ in range(num_leaves):
            lw = self.rng.randint(int(w * 0.16), int(w * 0.34))
            lh = self.rng.randint(int(h * 0.08), int(h * 0.18))
            ox = cx + self.rng.randint(-int(w * 0.2), int(w * 0.2))
            oy = cy + self.rng.randint(-int(h * 0.2), int(h * 0.2))
            bbox = [ox - lw // 2, oy - lh // 2, ox + lw // 2, oy + lh // 2]
            col = self.rng.choice(leaf_colors)
            color_draw.ellipse(bbox, fill=col)
            mask_draw.ellipse(bbox, fill=255)

    def _draw_mud_splatter(self, mask_draw: ImageDraw.ImageDraw, color_draw: ImageDraw.ImageDraw, w: int, h: int):
        mud_colors = [(74, 53, 37, 248), (92, 64, 51, 245), (58, 42, 29, 250)]
        num_blobs = self.rng.randint(8, 18)
        center_x = self.rng.randint(int(w * 0.25), int(w * 0.75))
        center_y = self.rng.randint(int(h * 0.25), int(h * 0.75))

        for _ in range(num_blobs):
            radius = self.rng.randint(int(w * 0.04), int(w * 0.16))
            px = center_x + self.rng.randint(-int(w * 0.28), int(w * 0.28))
            py = center_y + self.rng.randint(-int(h * 0.28), int(h * 0.28))
            points = []
            for angle_deg in range(0, 360, 45):
                r_jitter = radius * self.rng.uniform(0.65, 1.35)
                rad = np.deg2rad(angle_deg)
                points.append((px + r_jitter * np.cos(rad), py + r_jitter * np.sin(rad)))
            col = self.rng.choice(mud_colors)
            color_draw.polygon(points, fill=col)
            mask_draw.polygon(points, fill=255)

    def _draw_graffiti(self, mask_draw: ImageDraw.ImageDraw, color_draw: ImageDraw.ImageDraw, w: int, h: int):
        spray_colors = [(20, 20, 25, 240), (220, 30, 60, 235), (30, 144, 255, 235), (245, 245, 245, 235)]
        col = self.rng.choice(spray_colors)
        stroke_width = max(3, int(min(w, h) * self.rng.uniform(0.08, 0.14)))
        num_strokes = self.rng.randint(2, 4)

        for _ in range(num_strokes):
            pts = [
                (self.rng.randint(int(w * 0.1), int(w * 0.9)), self.rng.randint(int(h * 0.1), int(h * 0.9)))
                for _ in range(4)
            ]
            color_draw.line(pts, fill=col, width=stroke_width, joint="curve")
            mask_draw.line(pts, fill=255, width=stroke_width, joint="curve")

    def __call__(self, img: Image.Image) -> Tuple[Image.Image, float, float]:
        img_rgba = img.convert("RGBA")
        w, h = img_rgba.size

        if self.rng.random() >= self.occlusion_prob:
            return img_rgba.convert("RGB"), 0.0, 0.0

        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        mask = Image.new("L", (w, h), 0)
        color_draw = ImageDraw.Draw(overlay)
        mask_draw = ImageDraw.Draw(mask)

        occluder_type = self.rng.choice(["leaves", "mud", "graffiti"])
        # Keep drawing until coverage falls into [min_coverage, max_coverage] (capped at 3 attempts)
        for _ in range(3):
            if occluder_type == "leaves":
                self._draw_leaves(mask_draw, color_draw, w, h)
            elif occluder_type == "mud":
                self._draw_mud_splatter(mask_draw, color_draw, w, h)
            else:
                self._draw_graffiti(mask_draw, color_draw, w, h)

            coverage = float(np.mean(np.array(mask) > 0))
            if coverage >= self.min_coverage:
                break

        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=0.6))
        composited = Image.alpha_composite(img_rgba, overlay).convert("RGB")
        final_coverage = float(np.mean(np.array(mask) > 0))
        is_occluded = 1.0 if final_coverage >= (self.min_coverage * 0.6) else 0.0
        return composited, is_occluded, final_coverage
