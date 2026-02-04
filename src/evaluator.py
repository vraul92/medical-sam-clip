"""
Evaluation metrics for medical image segmentation
Author: Rahul Vuppalapati
"""

import numpy as np
from typing import Tuple, Dict
from scipy.spatial.distance import directed_hausdorff
from sklearn.metrics import jaccard_score, f1_score


class SegmentationMetrics:
    """Compute segmentation evaluation metrics."""
    
    @staticmethod
    def iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        """
        Intersection over Union (Jaccard Index).
        
        Args:
            pred_mask: Predicted binary mask
            gt_mask: Ground truth binary mask
            
        Returns:
            IoU score [0, 1]
        """
        intersection = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()
        
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
            
        return float(intersection / union)
    
    @staticmethod
    def dice_coefficient(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        """
        Dice Similarity Coefficient (F1-score for segmentation).
        
        Args:
            pred_mask: Predicted binary mask
            gt_mask: Ground truth binary mask
            
        Returns:
            Dice score [0, 1]
        """
        intersection = np.logical_and(pred_mask, gt_mask).sum()
        total = pred_mask.sum() + gt_mask.sum()
        
        if total == 0:
            return 1.0 if intersection == 0 else 0.0
            
        return float(2 * intersection / total)
    
    @staticmethod
    def hausdorff_distance(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        """
        Hausdorff Distance (boundary similarity).
        
        Args:
            pred_mask: Predicted binary mask
            gt_mask: Ground truth binary mask
            
        Returns:
            Hausdorff distance (lower is better)
        """
        # Get contours
        pred_points = np.argwhere(pred_mask > 0)
        gt_points = np.argwhere(gt_mask > 0)
        
        if len(pred_points) == 0 or len(gt_points) == 0:
            return float('inf')
        
        # Compute directed Hausdorff distances
        d1 = directed_hausdorff(pred_points, gt_points)[0]
        d2 = directed_hausdorff(gt_points, pred_points)[0]
        
        return max(d1, d2)
    
    @staticmethod
    def sensitivity(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        """
        Sensitivity / Recall (true positive rate).
        
        Args:
            pred_mask: Predicted binary mask
            gt_mask: Ground truth binary mask
            
        Returns:
            Sensitivity [0, 1]
        """
        tp = np.logical_and(pred_mask, gt_mask).sum()
        fn = np.logical_and(~pred_mask, gt_mask).sum()
        
        if tp + fn == 0:
            return 0.0
            
        return float(tp / (tp + fn))
    
    @staticmethod
    def specificity(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        """
        Specificity (true negative rate).
        
        Args:
            pred_mask: Predicted binary mask
            gt_mask: Ground truth binary mask
            
        Returns:
            Specificity [0, 1]
        """
        tn = np.logical_and(~pred_mask, ~gt_mask).sum()
        fp = np.logical_and(pred_mask, ~gt_mask).sum()
        
        if tn + fp == 0:
            return 0.0
            
        return float(tn / (tn + fp))
    
    @staticmethod
    def precision(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        """
        Precision (positive predictive value).
        
        Args:
            pred_mask: Predicted binary mask
            gt_mask: Ground truth binary mask
            
        Returns:
            Precision [0, 1]
        """
        tp = np.logical_and(pred_mask, gt_mask).sum()
        fp = np.logical_and(pred_mask, ~gt_mask).sum()
        
        if tp + fp == 0:
            return 0.0
            
        return float(tp / (tp + fp))
    
    @staticmethod
    def compute_all(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Dict[str, float]:
        """
        Compute all segmentation metrics.
        
        Args:
            pred_mask: Predicted binary mask
            gt_mask: Ground truth binary mask
            
        Returns:
            Dictionary of metrics
        """
        # Ensure binary masks
        pred_mask = (pred_mask > 0).astype(np.uint8)
        gt_mask = (gt_mask > 0).astype(np.uint8)
        
        return {
            'IoU': SegmentationMetrics.iou(pred_mask, gt_mask),
            'Dice': SegmentationMetrics.dice_coefficient(pred_mask, gt_mask),
            'Hausdorff': SegmentationMetrics.hausdorff_distance(pred_mask, gt_mask),
            'Sensitivity': SegmentationMetrics.sensitivity(pred_mask, gt_mask),
            'Specificity': SegmentationMetrics.specificity(pred_mask, gt_mask),
            'Precision': SegmentationMetrics.precision(pred_mask, gt_mask)
        }
    
    @staticmethod
    def compute_dataset_metrics(predictions: list, ground_truths: list) -> Dict[str, Dict[str, float]]:
        """
        Compute metrics across entire dataset.
        
        Args:
            predictions: List of predicted masks
            ground_truths: List of ground truth masks
            
        Returns:
            Dictionary with mean and std for each metric
        """
        all_metrics = []
        
        for pred, gt in zip(predictions, ground_truths):
            metrics = SegmentationMetrics.compute_all(pred, gt)
            all_metrics.append(metrics)
        
        # Aggregate
        aggregated = {}
        for key in all_metrics[0].keys():
            values = [m[key] for m in all_metrics]
            aggregated[key] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            }
        
        return aggregated
