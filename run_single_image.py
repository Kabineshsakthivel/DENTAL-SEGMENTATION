#!/usr/bin/env python3
"""
Single Image Inference Script
Runs the dental segmentation pipeline on a single input image.
"""

import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from utils import setup_logging, load_config, get_device
from grounding_dino_inference import GroundingDINODetector
from sam_segmentation import SAMSegmentor
from visualization import SegmentationVisualizer


def run_single_image_inference(image_path: str, output_dir: str = "single_image_results"):
    """
    Run inference on a single dental X-ray image.
    
    Args:
        image_path: Path to input image
        output_dir: Directory to save results
    """
    # Setup
    config = load_config("config/config.yaml")
    logger = setup_logging("single_image_inference", config)
    device = get_device(config)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info("="*80)
    logger.info("SINGLE IMAGE INFERENCE - DENTAL SEGMENTATION")
    logger.info("="*80)
    logger.info(f"Input image: {image_path}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Device: {device}")
    
    # Load image
    logger.info("\nLoading image...")
    image = cv2.imread(image_path)
    if image is None:
        logger.error(f"Failed to load image: {image_path}")
        return
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    logger.info(f"Image size: {w}x{h} pixels")
    
    # Initialize models
    logger.info("\nInitializing models...")
    detector = GroundingDINODetector(config, logger)
    segmentor = SAMSegmentor(config, logger)
    visualizer = SegmentationVisualizer(config, logger)
    
    # Load models
    logger.info("Loading Grounding DINO...")
    detector.load_model()
    
    logger.info("Loading SAM-3...")
    segmentor.load_model()
    
    # Run detection
    logger.info("\n" + "="*80)
    logger.info("STAGE 1: OBJECT DETECTION (Grounding DINO)")
    logger.info("="*80)
    
    text_prompts = config['grounding_dino']['text_prompts']
    logger.info(f"Text prompts: {text_prompts}")
    
    boxes, scores, labels = detector.detect(image_rgb)
    
    logger.info(f"Detected {len(boxes)} bounding boxes")
    if len(boxes) > 0:
        logger.info(f"Detection scores: {scores}")
        logger.info(f"Labels: {labels}")
    
    # Run segmentation
    logger.info("\n" + "="*80)
    logger.info("STAGE 2: SEGMENTATION (SAM-3)")
    logger.info("="*80)
    
    if len(boxes) > 0:
        logger.info(f"Running SAM-3 with {len(boxes)} box prompts...")
        pred_mask = segmentor.segment_from_boxes(image_rgb, boxes)
        logger.info(f"Generated segmentation mask: {pred_mask.shape}")
        logger.info(f"Predicted pixels: {np.sum(pred_mask)} / {pred_mask.size}")
    else:
        logger.warning("No detections found. Creating empty mask.")
        pred_mask = np.zeros((h, w), dtype=np.uint8)
    
    # Save outputs
    logger.info("\n" + "="*80)
    logger.info("SAVING RESULTS")
    logger.info("="*80)
    
    # 1. Save predicted mask
    mask_path = os.path.join(output_dir, "predicted_mask.png")
    cv2.imwrite(mask_path, pred_mask * 255)
    logger.info(f"✓ Saved predicted mask: {mask_path}")
    
    # 2. Save overlay
    overlay_path = os.path.join(output_dir, "overlay.png")
    overlay = visualizer.create_overlay(image_rgb, pred_mask)
    cv2.imwrite(overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    logger.info(f"✓ Saved overlay visualization: {overlay_path}")
    
    # 3. Save detection visualization (boxes)
    if len(boxes) > 0:
        detection_vis = image_rgb.copy()
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(detection_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(detection_vis, f"{label}: {score:.2f}", 
                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (0, 255, 0), 2)
        
        detection_path = os.path.join(output_dir, "detections.png")
        cv2.imwrite(detection_path, cv2.cvtColor(detection_vis, cv2.COLOR_RGB2BGR))
        logger.info(f"✓ Saved detection visualization: {detection_path}")
    
    # 4. Create comprehensive visualization
    logger.info("\nCreating comprehensive visualization...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Original image
    axes[0, 0].imshow(image_rgb, cmap='gray')
    axes[0, 0].set_title('Original Dental X-ray', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Detections (if any)
    if len(boxes) > 0:
        axes[0, 1].imshow(detection_vis)
        axes[0, 1].set_title(f'Detected Regions ({len(boxes)} boxes)', 
                            fontsize=14, fontweight='bold')
    else:
        axes[0, 1].imshow(image_rgb, cmap='gray')
        axes[0, 1].set_title('No Detections', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Predicted mask
    axes[1, 0].imshow(pred_mask, cmap='hot')
    axes[1, 0].set_title('Predicted Segmentation Mask', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')
    
    # Overlay
    axes[1, 1].imshow(overlay)
    axes[1, 1].set_title('Overlay (Mask on Image)', fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    comprehensive_path = os.path.join(output_dir, "comprehensive_result.png")
    plt.savefig(comprehensive_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"✓ Saved comprehensive visualization: {comprehensive_path}")
    
    # Summary statistics
    logger.info("\n" + "="*80)
    logger.info("SUMMARY")
    logger.info("="*80)
    logger.info(f"Input image size: {w}x{h}")
    logger.info(f"Detections: {len(boxes)}")
    logger.info(f"Segmented pixels: {np.sum(pred_mask)} ({100*np.sum(pred_mask)/pred_mask.size:.2f}%)")
    logger.info(f"\nAll results saved to: {output_dir}/")
    logger.info("="*80)
    
    return {
        'mask': pred_mask,
        'boxes': boxes,
        'scores': scores,
        'labels': labels,
        'overlay': overlay
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run dental segmentation on a single image')
    parser.add_argument('--input', '-i', type=str, required=True,
                       help='Path to input dental X-ray image')
    parser.add_argument('--output', '-o', type=str, default='single_image_results',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input image not found: {args.input}")
        sys.exit(1)
    
    run_single_image_inference(args.input, args.output)
