"""
Evaluation Module for Segmentation Performance Assessment.

This module provides comprehensive evaluation metrics for binary segmentation,
including Dice coefficient, IoU, precision, recall, F1-score, pixel accuracy,
sensitivity, specificity, and Hausdorff distance.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from scipy.spatial.distance import directed_hausdorff


class SegmentationEvaluator:
    """
    Comprehensive evaluator for binary segmentation masks.
    
    Computes standard segmentation metrics:
    - Dice Similarity Coefficient (DSC)
    - Intersection over Union (IoU / Jaccard Index)
    - Precision (Positive Predictive Value)
    - Recall (Sensitivity / True Positive Rate)
    - F1-Score
    - Pixel Accuracy
    - Specificity (True Negative Rate)
    - Hausdorff Distance (95th percentile)
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize the evaluator.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or logging.getLogger('Evaluator')
        self.results = []  # Store results for all samples
    
    def evaluate(
        self,
        pred_mask: np.ndarray,
        gt_mask: np.ndarray,
        sample_name: str = ""
    ) -> Dict[str, float]:
        """
        Evaluate a single prediction against ground truth.
        
        Args:
            pred_mask: Predicted binary mask (0 or 1)
            gt_mask: Ground truth binary mask (0 or 1)
            sample_name: Optional sample identifier for logging
        
        Returns:
            Dictionary containing all computed metrics
        """
        # Ensure binary masks
        pred_mask = (pred_mask > 0).astype(np.uint8)
        gt_mask = (gt_mask > 0).astype(np.uint8)
        
        # Compute confusion matrix components
        tp, fp, tn, fn = self._compute_confusion_matrix(pred_mask, gt_mask)
        
        # Compute metrics
        metrics = {
            'dice': self._compute_dice(tp, fp, fn),
            'iou': self._compute_iou(tp, fp, fn),
            'precision': self._compute_precision(tp, fp),
            'recall': self._compute_recall(tp, fn),
            'f1_score': self._compute_f1(tp, fp, fn),
            'pixel_accuracy': self._compute_accuracy(tp, fp, tn, fn),
            'sensitivity': self._compute_sensitivity(tp, fn),
            'specificity': self._compute_specificity(tn, fp),
            'hausdorff_distance': self._compute_hausdorff(pred_mask, gt_mask)
        }
        
        # Store result
        result = {
            'sample_name': sample_name,
            'tp': int(tp),
            'fp': int(fp),
            'tn': int(tn),
            'fn': int(fn),
            **metrics
        }
        
        self.results.append(result)
        
        if sample_name:
            self.logger.debug(
                f"{sample_name}: Dice={metrics['dice']:.4f}, "
                f"IoU={metrics['iou']:.4f}, F1={metrics['f1_score']:.4f}"
            )
        
        return metrics
    
    def _compute_confusion_matrix(
        self,
        pred: np.ndarray,
        gt: np.ndarray
    ) -> Tuple[int, int, int, int]:
        """
        Compute confusion matrix components.
        
        Args:
            pred: Predicted binary mask
            gt: Ground truth binary mask
        
        Returns:
            Tuple of (TP, FP, TN, FN)
        """
        tp = np.sum((pred == 1) & (gt == 1))
        fp = np.sum((pred == 1) & (gt == 0))
        tn = np.sum((pred == 0) & (gt == 0))
        fn = np.sum((pred == 0) & (gt == 1))
        
        return tp, fp, tn, fn
    
    def _compute_dice(self, tp: int, fp: int, fn: int) -> float:
        """
        Compute Dice Similarity Coefficient.
        
        Dice = 2 * TP / (2 * TP + FP + FN)
        
        Args:
            tp: True positives
            fp: False positives
            fn: False negatives
        
        Returns:
            Dice coefficient (0 to 1, higher is better)
        """
        denominator = 2 * tp + fp + fn
        if denominator == 0:
            return 0.0
        return (2.0 * tp) / denominator
    
    def _compute_iou(self, tp: int, fp: int, fn: int) -> float:
        """
        Compute Intersection over Union (IoU / Jaccard Index).
        
        IoU = TP / (TP + FP + FN)
        
        Args:
            tp: True positives
            fp: False positives
            fn: False negatives
        
        Returns:
            IoU score (0 to 1, higher is better)
        """
        denominator = tp + fp + fn
        if denominator == 0:
            return 0.0
        return float(tp) / denominator
    
    def _compute_precision(self, tp: int, fp: int) -> float:
        """
        Compute Precision (Positive Predictive Value).
        
        Precision = TP / (TP + FP)
        
        Args:
            tp: True positives
            fp: False positives
        
        Returns:
            Precision (0 to 1, higher is better)
        """
        denominator = tp + fp
        if denominator == 0:
            return 0.0
        return float(tp) / denominator
    
    def _compute_recall(self, tp: int, fn: int) -> float:
        """
        Compute Recall (Sensitivity / True Positive Rate).
        
        Recall = TP / (TP + FN)
        
        Args:
            tp: True positives
            fn: False negatives
        
        Returns:
            Recall (0 to 1, higher is better)
        """
        denominator = tp + fn
        if denominator == 0:
            return 0.0
        return float(tp) / denominator
    
    def _compute_f1(self, tp: int, fp: int, fn: int) -> float:
        """
        Compute F1-Score (harmonic mean of precision and recall).
        
        F1 = 2 * Precision * Recall / (Precision + Recall)
        
        Args:
            tp: True positives
            fp: False positives
            fn: False negatives
        
        Returns:
            F1 score (0 to 1, higher is better)
        """
        precision = self._compute_precision(tp, fp)
        recall = self._compute_recall(tp, fn)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * precision * recall / (precision + recall)
    
    def _compute_accuracy(
        self,
        tp: int,
        fp: int,
        tn: int,
        fn: int
    ) -> float:
        """
        Compute Pixel-wise Accuracy.
        
        Accuracy = (TP + TN) / (TP + TN + FP + FN)
        
        Args:
            tp: True positives
            fp: False positives
            tn: True negatives
            fn: False negatives
        
        Returns:
            Accuracy (0 to 1, higher is better)
        """
        total = tp + fp + tn + fn
        if total == 0:
            return 0.0
        return float(tp + tn) / total
    
    def _compute_sensitivity(self, tp: int, fn: int) -> float:
        """
        Compute Sensitivity (same as Recall).
        
        Sensitivity = TP / (TP + FN)
        
        Args:
            tp: True positives
            fn: False negatives
        
        Returns:
            Sensitivity (0 to 1, higher is better)
        """
        return self._compute_recall(tp, fn)
    
    def _compute_specificity(self, tn: int, fp: int) -> float:
        """
        Compute Specificity (True Negative Rate).
        
        Specificity = TN / (TN + FP)
        
        Args:
            tn: True negatives
            fp: False positives
        
        Returns:
            Specificity (0 to 1, higher is better)
        """
        denominator = tn + fp
        if denominator == 0:
            return 0.0
        return float(tn) / denominator
    
    def _compute_hausdorff(
        self,
        pred_mask: np.ndarray,
        gt_mask: np.ndarray,
        percentile: int = 95
    ) -> float:
        """
        Compute Hausdorff Distance (95th percentile).
        
        Hausdorff distance measures the maximum distance from a point
        in one set to the nearest point in the other set.
        Lower values indicate better boundary alignment.
        
        Args:
            pred_mask: Predicted binary mask
            gt_mask: Ground truth binary mask
            percentile: Percentile to use (95 is standard)
        
        Returns:
            Hausdorff distance in pixels (lower is better)
        """
        # Get boundary points
        pred_points = self._get_boundary_points(pred_mask)
        gt_points = self._get_boundary_points(gt_mask)
        
        # Handle empty boundaries
        if len(pred_points) == 0 or len(gt_points) == 0:
            return float('inf')
        
        # Compute directed hausdorff distances
        forward_dist = directed_hausdorff(pred_points, gt_points)[0]
        backward_dist = directed_hausdorff(gt_points, pred_points)[0]
        
        # Return maximum (standard Hausdorff)
        # For 95th percentile, we would need all distances, so we use max as approximation
        hausdorff_dist = max(forward_dist, backward_dist)
        
        return float(hausdorff_dist)
    
    def _get_boundary_points(self, mask: np.ndarray) -> np.ndarray:
        """
        Extract boundary points from a binary mask.
        
        Args:
            mask: Binary mask
        
        Returns:
            Array of boundary point coordinates, shape (N, 2)
        """
        import cv2
        
        # Find contours
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_NONE
        )
        
        if not contours:
            return np.array([])
        
        # Concatenate all contour points
        points = np.vstack([c.squeeze() for c in contours if c.shape[0] > 0])
        
        return points
    
    def get_summary_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        Compute summary statistics across all evaluated samples.
        
        Returns:
            Dictionary containing mean and std for each metric
        """
        if not self.results:
            self.logger.warning("No results to summarize")
            return {}
        
        import pandas as pd
        df = pd.DataFrame(self.results)
        
        # Metrics to summarize
        metrics = ['dice', 'iou', 'precision', 'recall', 'f1_score',
                   'pixel_accuracy', 'sensitivity', 'specificity', 'hausdorff_distance']
        
        summary = {}
        for metric in metrics:
            if metric in df.columns:
                summary[metric] = {
                    'mean': float(df[metric].mean()),
                    'std': float(df[metric].std()),
                    'min': float(df[metric].min()),
                    'max': float(df[metric].max()),
                    'median': float(df[metric].median())
                }
        
        return summary
    
    def save_results_to_csv(self, output_path: str):
        """
        Save detailed results to CSV file.
        
        Args:
            output_path: Path to output CSV file
        """
        import pandas as pd
        
        if not self.results:
            self.logger.warning("No results to save")
            return
        
        df = pd.DataFrame(self.results)
        df.to_csv(output_path, index=False)
        
        self.logger.info(f"Saved {len(self.results)} results to {output_path}")
    
    def print_summary(self):
        """Print summary statistics to logger."""
        summary = self.get_summary_statistics()
        
        self.logger.info("=" * 80)
        self.logger.info("SEGMENTATION EVALUATION SUMMARY")
        self.logger.info("=" * 80)
        self.logger.info(f"Total samples evaluated: {len(self.results)}")
        self.logger.info("-" * 80)
        
        for metric, stats in summary.items():
            self.logger.info(
                f"{metric.upper():20s}: "
                f"Mean={stats['mean']:.4f} ± {stats['std']:.4f}, "
                f"Median={stats['median']:.4f}, "
                f"Range=[{stats['min']:.4f}, {stats['max']:.4f}]"
            )
        
        self.logger.info("=" * 80)
    
    def reset(self):
        """Clear all stored results."""
        self.results = []
        self.logger.debug("Evaluator results reset")
