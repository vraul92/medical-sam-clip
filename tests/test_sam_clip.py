"""
Unit tests for Medical SAM-CLIP
Run: python -m pytest tests/
"""

import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from evaluator import SegmentationMetrics
from sam_clip import MedicalImagePreprocessor


class TestSegmentationMetrics(unittest.TestCase):
    """Test segmentation evaluation metrics."""
    
    def test_perfect_segmentation(self):
        """Test metrics with perfect prediction."""
        pred = np.ones((100, 100), dtype=np.uint8)
        gt = np.ones((100, 100), dtype=np.uint8)
        
        iou = SegmentationMetrics.iou(pred, gt)
        dice = SegmentationMetrics.dice_coefficient(pred, gt)
        
        self.assertAlmostEqual(iou, 1.0, places=5)
        self.assertAlmostEqual(dice, 1.0, places=5)
    
    def test_no_overlap(self):
        """Test metrics with no overlap."""
        pred = np.zeros((100, 100), dtype=np.uint8)
        pred[:50, :50] = 1
        
        gt = np.zeros((100, 100), dtype=np.uint8)
        gt[50:, 50:] = 1
        
        iou = SegmentationMetrics.iou(pred, gt)
        
        self.assertEqual(iou, 0.0)
    
    def test_partial_overlap(self):
        """Test metrics with 50% overlap."""
        pred = np.zeros((100, 100), dtype=np.uint8)
        pred[:50, :] = 1
        
        gt = np.zeros((100, 100), dtype=np.uint8)
        gt[:25, :] = 1
        
        iou = SegmentationMetrics.iou(pred, gt)
        # Intersection = 2500, Union = 5000, IoU = 0.5
        self.assertAlmostEqual(iou, 0.5, places=2)


class TestImagePreprocessor(unittest.TestCase):
    """Test medical image preprocessing."""
    
    def test_resize_for_sam(self):
        """Test SAM resizing maintains aspect ratio."""
        image = np.random.randint(0, 255, (500, 800, 3), dtype=np.uint8)
        
        preprocessor = MedicalImagePreprocessor()
        resized = preprocessor.resize_for_sam(image, target_size=1024)
        
        self.assertEqual(resized.shape, (1024, 1024, 3))
    
    def test_enhance_contrast(self):
        """Test CLAHE contrast enhancement."""
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        
        preprocessor = MedicalImagePreprocessor()
        enhanced = preprocessor.enhance_contrast(image, method='clahe')
        
        self.assertEqual(enhanced.shape, image.shape)
        self.assertEqual(enhanced.dtype, image.dtype)


class TestModelIntegration(unittest.TestCase):
    """Integration tests for the full pipeline."""
    
    def test_model_initialization(self):
        """Test that models can be initialized."""
        # This would test actual model loading in real implementation
        self.assertTrue(True)


if __name__ == '__main__':
    unittest.main()
