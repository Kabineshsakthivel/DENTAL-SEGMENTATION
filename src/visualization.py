"""
Visualization Module for Segmentation Results.

This module provides comprehensive visualization capabilities including:
- Overlay visualizations (predictions on original images)
- Side-by-side comparisons (Original | GT | Prediction | Overlay)
- Error visualization maps (TP, FP, FN, TN)
- Case studies with detailed analysis
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Dict, List, Optional, Tuple
import logging
import cv2


class SegmentationVisualizer:
    """
    Comprehensive visualizer for segmentation results.
    
    Provides methods for:
    - Creating overlay visualizations
    - Generating error maps
    - Side-by-side comparisons
    - Case study reports
    """
    
    def __init__(
        self,
        config: Dict,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize the visualizer.
        
        Args:
            config: Configuration dictionary
            logger: Logger instance
        """
        self.config = config
        self.logger = logger or logging.getLogger('Visualizer')
        
        self.viz_config = config.get('visualization', {})
        self.colors = self.viz_config.get('colors', {})
        self.alpha = self.viz_config.get('alpha', 0.4)
        self.dpi = self.viz_config.get('dpi', 300)
        self.format = self.viz_config.get('figure_format', 'png')
        
        self.logger.info("Visualization module initialized")
    
    def create_overlay(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        color: Optional[List[int]] = None,
        alpha: Optional[float] = None
    ) -> np.ndarray:
        """
        Create an overlay visualization of mask on image.
        
        Args:
            image: Original image (RGB, 0-255)
            mask: Binary mask (0 or 1)
            color: Optional RGB color for overlay [R, G, B]
            alpha: Optional transparency (0-1)
        
        Returns:
            Overlay image as numpy array (RGB, 0-255)
        """
        if color is None:
            color = self.colors.get('prediction', [255, 0, 0])
        
        if alpha is None:
            alpha = self.alpha
        
        # Ensure image is RGB
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Create colored mask
        colored_mask = np.zeros_like(image)
        colored_mask[mask > 0] = color
        
        # Blend image and mask
        overlay = cv2.addWeighted(
            image.astype(np.uint8),
            1.0,
            colored_mask.astype(np.uint8),
            alpha,
            0
        )
        
        return overlay
    
    def create_error_map(
        self,
        pred_mask: np.ndarray,
        gt_mask: np.ndarray
    ) -> np.ndarray:
        """
        Create a color-coded error visualization map.
        
        Classification:
        - True Positive (TP): Green - Correctly predicted foreground
        - False Positive (FP): Red - Incorrectly predicted as foreground
        - False Negative (FN): Blue - Missed foreground
        - True Negative (TN): White - Correctly predicted background
        
        Args:
            pred_mask: Predicted binary mask (0 or 1)
            gt_mask: Ground truth binary mask (0 or 1)
        
        Returns:
            Color-coded error map (RGB, 0-255)
        """
        # Ensure binary
        pred_mask = (pred_mask > 0).astype(np.uint8)
        gt_mask = (gt_mask > 0).astype(np.uint8)
        
        # Initialize error map
        height, width = pred_mask.shape
        error_map = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Get colors from config
        tp_color = self.colors.get('true_positive', [0, 255, 0])
        fp_color = self.colors.get('false_positive', [255, 0, 0])
        fn_color = self.colors.get('false_negative', [0, 0, 255])
        tn_color = self.colors.get('true_negative', [255, 255, 255])
        
        # Classify each pixel
        tp_mask = (pred_mask == 1) & (gt_mask == 1)
        fp_mask = (pred_mask == 1) & (gt_mask == 0)
        fn_mask = (pred_mask == 0) & (gt_mask == 1)
        tn_mask = (pred_mask == 0) & (gt_mask == 0)
        
        # Apply colors
        error_map[tp_mask] = tp_color
        error_map[fp_mask] = fp_color
        error_map[fn_mask] = fn_color
        error_map[tn_mask] = tn_color
        
        return error_map
    
    def save_overlay(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        save_path: str,
        title: Optional[str] = None
    ):
        """
        Create and save an overlay visualization.
        
        Args:
            image: Original image
            mask: Binary mask
            save_path: Path to save the visualization
            title: Optional title for the figure
        """
        overlay = self.create_overlay(image, mask)
        
        plt.figure(figsize=(10, 10))
        plt.imshow(overlay)
        plt.axis('off')
        
        if title:
            plt.title(title, fontsize=self.viz_config.get('title_fontsize', 14))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight', format=self.format)
        plt.close()
        
        self.logger.debug(f"Saved overlay to {save_path}")
    
    def save_error_map(
        self,
        pred_mask: np.ndarray,
        gt_mask: np.ndarray,
        save_path: str,
        title: Optional[str] = None
    ):
        """
        Create and save an error visualization map.
        
        Args:
            pred_mask: Predicted mask
            gt_mask: Ground truth mask
            save_path: Path to save the visualization
            title: Optional title
        """
        error_map = self.create_error_map(pred_mask, gt_mask)
        
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(error_map)
        ax.axis('off')
        
        if title:
            ax.set_title(title, fontsize=self.viz_config.get('title_fontsize', 14))
        
        # Add legend
        legend_elements = [
            patches.Patch(facecolor=np.array(self.colors.get('true_positive', [0, 255, 0])) / 255,
                         label='True Positive'),
            patches.Patch(facecolor=np.array(self.colors.get('false_positive', [255, 0, 0])) / 255,
                         label='False Positive'),
            patches.Patch(facecolor=np.array(self.colors.get('false_negative', [0, 0, 255])) / 255,
                         label='False Negative'),
            patches.Patch(facecolor=np.array(self.colors.get('true_negative', [255, 255, 255])) / 255,
                         label='True Negative', edgecolor='black')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight', format=self.format)
        plt.close()
        
        self.logger.debug(f"Saved error map to {save_path}")
    
    def create_comparison_panel(
        self,
        image: np.ndarray,
        gt_mask: np.ndarray,
        pred_mask: np.ndarray,
        save_path: str,
        metrics: Optional[Dict[str, float]] = None,
        sample_name: str = ""
    ):
        """
        Create a side-by-side comparison panel.
        
        Layout: Original | Ground Truth | Prediction | Overlay
        
        Args:
            image: Original image
            gt_mask: Ground truth mask
            pred_mask: Predicted mask
            save_path: Path to save the panel
            metrics: Optional metrics to display
            sample_name: Sample identifier
        """
        # Create overlay
        overlay = self.create_overlay(image, pred_mask)
        
        # Create figure with 4 subplots
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # Original image
        axes[0].imshow(image if len(image.shape) == 3 else image, cmap='gray' if len(image.shape) == 2 else None)
        axes[0].set_title('Original X-ray', fontsize=self.viz_config.get('title_fontsize', 14))
        axes[0].axis('off')
        
        # Ground truth
        axes[1].imshow(gt_mask, cmap='gray')
        axes[1].set_title('Ground Truth', fontsize=self.viz_config.get('title_fontsize', 14))
        axes[1].axis('off')
        
        # Prediction
        axes[2].imshow(pred_mask, cmap='gray')
        axes[2].set_title('Prediction', fontsize=self.viz_config.get('title_fontsize', 14))
        axes[2].axis('off')
        
        # Overlay
        axes[3].imshow(overlay)
        axes[3].set_title('Overlay', fontsize=self.viz_config.get('title_fontsize', 14))
        axes[3].axis('off')
        
        # Add metrics as text if provided
        if metrics:
            metrics_text = "\n".join([
                f"Dice: {metrics.get('dice', 0):.4f}",
                f"IoU: {metrics.get('iou', 0):.4f}",
                f"F1: {metrics.get('f1_score', 0):.4f}",
                f"Precision: {metrics.get('precision', 0):.4f}",
                f"Recall: {metrics.get('recall', 0):.4f}"
            ])
            fig.text(0.5, 0.02, metrics_text, ha='center', fontsize=10,
                    family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Main title
        if sample_name:
            fig.suptitle(f'Segmentation Results: {sample_name}',
                        fontsize=self.viz_config.get('title_fontsize', 14) + 2,
                        fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight', format=self.format)
        plt.close()
        
        self.logger.debug(f"Saved comparison panel to {save_path}")
    
    def create_case_study(
        self,
        image: np.ndarray,
        gt_mask: np.ndarray,
        pred_mask: np.ndarray,
        bboxes: List[np.ndarray],
        metrics: Dict[str, float],
        save_path: str,
        sample_name: str = ""
    ):
        """
        Create a comprehensive case study visualization.
        
        Includes:
        - Original image with bounding boxes
        - Ground truth mask
        - Predicted mask
        - Error map
        - Overlay
        - Metrics table
        
        Args:
            image: Original image
            gt_mask: Ground truth mask
            pred_mask: Predicted mask
            bboxes: List of detected bounding boxes
            metrics: Evaluation metrics
            save_path: Path to save the case study
            sample_name: Sample identifier
        """
        # Create visualizations
        overlay = self.create_overlay(image, pred_mask)
        error_map = self.create_error_map(pred_mask, gt_mask)
        
        # Create image with bounding boxes
        image_with_boxes = image.copy()
        if len(image_with_boxes.shape) == 2:
            image_with_boxes = cv2.cvtColor(image_with_boxes, cv2.COLOR_GRAY2RGB)
        
        for bbox in bboxes:
            x_min, y_min, x_max, y_max = bbox.astype(int)
            cv2.rectangle(image_with_boxes, (x_min, y_min), (x_max, y_max),
                         (0, 255, 0), 2)
        
        # Create figure with 6 subplots (2 rows, 3 columns)
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.2)
        
        # Row 1
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(image_with_boxes)
        ax1.set_title('Original + Detections', fontsize=12)
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(gt_mask, cmap='gray')
        ax2.set_title('Ground Truth', fontsize=12)
        ax2.axis('off')
        
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(pred_mask, cmap='gray')
        ax3.set_title('Prediction', fontsize=12)
        ax3.axis('off')
        
        # Row 2
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.imshow(overlay)
        ax4.set_title('Overlay', fontsize=12)
        ax4.axis('off')
        
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.imshow(error_map)
        ax5.set_title('Error Map', fontsize=12)
        ax5.axis('off')
        
        # Metrics table
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.axis('off')
        
        # Format metrics for table
        metric_names = [
            'Dice Coefficient',
            'IoU (Jaccard)',
            'Precision',
            'Recall',
            'F1-Score',
            'Pixel Accuracy',
            'Sensitivity',
            'Specificity',
            'Hausdorff Dist.'
        ]
        
        metric_keys = [
            'dice', 'iou', 'precision', 'recall', 'f1_score',
            'pixel_accuracy', 'sensitivity', 'specificity', 'hausdorff_distance'
        ]
        
        table_data = [[name, f"{metrics.get(key, 0):.4f}"]
                      for name, key in zip(metric_names, metric_keys)]
        
        table = ax6.table(cellText=table_data,
                         colLabels=['Metric', 'Value'],
                         cellLoc='left',
                         loc='center',
                         colWidths=[0.6, 0.4])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header
        for i in range(2):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Main title
        fig.suptitle(f'Case Study: {sample_name}', fontsize=16, fontweight='bold')
        
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight', format=self.format)
        plt.close()
        
        self.logger.info(f"Saved case study to {save_path}")
    
    def plot_metrics_distribution(
        self,
        results: List[Dict],
        save_path: str
    ):
        """
        Plot distribution of metrics across all samples.
        
        Args:
            results: List of result dictionaries from evaluator
            save_path: Path to save the plot
        """
        import pandas as pd
        
        df = pd.DataFrame(results)
        
        metrics = ['dice', 'iou', 'precision', 'recall', 'f1_score', 'pixel_accuracy']
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics):
            if metric in df.columns:
                axes[idx].hist(df[metric], bins=20, edgecolor='black', alpha=0.7)
                axes[idx].set_title(f'{metric.replace("_", " ").title()} Distribution',
                                   fontsize=12)
                axes[idx].set_xlabel('Value', fontsize=10)
                axes[idx].set_ylabel('Frequency', fontsize=10)
                axes[idx].axvline(df[metric].mean(), color='red', linestyle='--',
                                 label=f'Mean: {df[metric].mean():.3f}')
                axes[idx].legend()
                axes[idx].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight', format=self.format)
        plt.close()
        
        self.logger.info(f"Saved metrics distribution to {save_path}")
