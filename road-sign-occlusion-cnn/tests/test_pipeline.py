import unittest
import numpy as np
from PIL import Image
import torch
from src.augmentations import RealisticOcclusionAugmentor
from src.model import MultiTaskRoadSignCNN
from src.metrics import compute_multitask_metrics


class TestRoadSignOcclusionPipeline(unittest.TestCase):
    def test_synthetic_occlusion_augmentation(self):
        img = Image.new("RGB", (48, 48), (200, 30, 30))
        aug_occ = RealisticOcclusionAugmentor(occlusion_prob=1.0, seed=1)
        out_img, label, coverage = aug_occ(img)
        self.assertEqual(out_img.size, (48, 48))
        self.assertEqual(label, 1.0)
        self.assertGreater(coverage, 0.05)

        aug_clear = RealisticOcclusionAugmentor(occlusion_prob=0.0, seed=1)
        _, label_clear, cov_clear = aug_clear(img)
        self.assertEqual(label_clear, 0.0)
        self.assertEqual(cov_clear, 0.0)

    def test_multitask_cnn_dual_head_output_shapes(self):
        model = MultiTaskRoadSignCNN(num_classes=43)
        dummy_batch = torch.randn(8, 3, 48, 48)
        sign_logits, occ_logits = model(dummy_batch)
        self.assertEqual(sign_logits.shape, (8, 43))
        self.assertEqual(occ_logits.shape, (8,))

    def test_safety_metrics_precision_and_recall(self):
        sign_preds = np.array([0, 1, 2, 3])
        sign_targets = np.array([0, 1, 2, 0])
        occ_probs = np.array([0.9, 0.8, 0.2, 0.1])
        occ_targets = np.array([1, 0, 1, 0])

        metrics = compute_multitask_metrics(sign_preds, sign_targets, occ_probs, occ_targets, occ_threshold=0.5)
        self.assertEqual(metrics["occlusion_precision"], 0.5)
        self.assertEqual(metrics["occlusion_recall"], 0.5)
        self.assertEqual(metrics["sign_accuracy_overall"], 0.75)


if __name__ == "__main__":
    unittest.main()
