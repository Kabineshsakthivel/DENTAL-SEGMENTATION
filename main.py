"""
Main Pipeline for Automated Dental Segmentation.

This script orchestrates the complete two-stage segmentation pipeline:
1. Grounding DINO: Detects and localizes dental structures and carious regions
2. SAM-3: Generates pixel-level segmentation masks from spatial prompts

Usage:
    python main.py --config config/config.yaml --mode inference
    python main.py --config config/config.yaml --mode train  # Optional weak supervision
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.utils import (
    load_config,
    setup_logging,
    create_output_directories,
    load_image,
    load_mask,
    save_mask,
    get_device,
    print_system_info
)
from src.data_loader import DentalDataset, create_data_splits
from src.grounding_dino_inference import GroundingDINODetector
from src.sam_segmentation import SAMSegmentor
from src.evaluation import SegmentationEvaluator
from src.visualization import SegmentationVisualizer


class DentalSegmentationPipeline:
    """
    Main pipeline for automated dental segmentation.
    
    This class orchestrates the complete workflow:
    - Data loading and splitting
    - Optional weak supervision training
    - Inference on test set
    - Evaluation and visualization
    """
    
    def __init__(self, config_path: str):
        """
        Initialize the pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.config = load_config(config_path)
        
        # Setup logging
        self.logger = setup_logging(self.config)
        self.logger.info("Initializing Dental Segmentation Pipeline")
        
        # Create output directories
        create_output_directories(self.config)
        
        # Print system information
        print_system_info(self.logger, self.config)
        
        # Initialize components
        self.detector = GroundingDINODetector(self.config, self.logger)
        self.segmentor = SAMSegmentor(self.config, self.logger)
        self.evaluator = SegmentationEvaluator(self.logger)
        self.visualizer = SegmentationVisualizer(self.config, self.logger)
        
        # Data splits
        self.train_list = None
        self.val_list = None
        self.test_list = None
        
        self.logger.info("Pipeline initialization complete")
    
    def prepare_data(self):
        """
        Prepare dataset by creating train/val/test splits.
        """
        self.logger.info("=" * 80)
        self.logger.info("PREPARING DATASET")
        self.logger.info("=" * 80)
        
        dataset_config = self.config.get('dataset', {})
        
        self.train_list, self.val_list, self.test_list = create_data_splits(
            root_dir=dataset_config.get('root_dir'),
            caries_dir=dataset_config.get('caries_dir', 'Carries'),
            normal_dir=dataset_config.get('normal_dir', 'Normal'),
            train_ratio=dataset_config.get('train_ratio', 0.70),
            val_ratio=dataset_config.get('val_ratio', 0.15),
            test_ratio=dataset_config.get('test_ratio', 0.15),
            random_seed=dataset_config.get('random_seed', 42),
            image_extensions=dataset_config.get('image_extensions'),
            logger=self.logger
        )
        
        self.logger.info("Dataset preparation complete")
    
    def load_models(self):
        """
        Load pre-trained Grounding DINO and SAM-3 models.
        """
        self.logger.info("=" * 80)
        self.logger.info("LOADING PRE-TRAINED MODELS")
        self.logger.info("=" * 80)
        
        self.logger.info("Loading Grounding DINO...")
        self.detector.load_model()
        
        self.logger.info("Loading SAM-3...")
        self.segmentor.load_model()
        
        self.logger.info("Models loaded successfully")
    
    def train_weak_supervision(self):
        """
        Optional: Train Grounding DINO with weak supervision.
        
        This adapts Grounding DINO to the dental domain using
        bounding boxes derived from ground truth masks.
        SAM-3 is NOT trained.
        """
        training_config = self.config.get('training', {})
        
        if not training_config.get('enable_weak_supervision', False):
            self.logger.info("Weak supervision disabled. Skipping training.")
            return
        
        self.logger.info("=" * 80)
        self.logger.info("WEAK SUPERVISION TRAINING")
        self.logger.info("=" * 80)
        
        # Create datasets
        train_dataset = DentalDataset(
            root_dir=self.config['dataset']['root_dir'],
            image_list=self.train_list,
            logger=self.logger
        )
        
        val_dataset = DentalDataset(
            root_dir=self.config['dataset']['root_dir'],
            image_list=self.val_list,
            logger=self.logger
        )
        
        # Train with weak supervision
        self.detector.train_with_weak_supervision(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            num_epochs=training_config.get('epochs', 50),
            batch_size=training_config.get('batch_size', 8)
        )
        
        self.logger.info("Weak supervision training complete")
    
    def run_inference(self):
        """
        Run inference on the test set and generate predictions.
        """
        self.logger.info("=" * 80)
        self.logger.info("RUNNING INFERENCE ON TEST SET")
        self.logger.info("=" * 80)
        
        eval_config = self.config.get('evaluation', {})
        
        # Output directories
        pred_dir = eval_config.get('predictions_dir', 'results/predictions')
        overlay_dir = eval_config.get('overlays_dir', 'results/overlays')
        error_map_dir = eval_config.get('error_maps_dir', 'results/error_maps')
        case_study_dir = eval_config.get('case_studies_dir', 'results/case_studies')
        
        # Reset evaluator
        self.evaluator.reset()
        
        # Process each test sample
        for idx, (image_path, mask_path, label) in enumerate(tqdm(self.test_list, desc="Processing")):
            sample_name = os.path.basename(image_path)
            
            try:
                # Load image and ground truth
                image = load_image(image_path, rgb=True)
                gt_mask = load_mask(mask_path)
                
                # Stage 1: Grounding DINO detection
                bboxes = self.detector.detect(image)
                
                # Stage 2: SAM-3 segmentation
                pred_mask = self.segmentor.segment_from_boxes(image, bboxes)
                
                # Post-process mask
                pred_mask = self.segmentor.post_process_mask(pred_mask)
                
                # Evaluate
                metrics = self.evaluator.evaluate(pred_mask, gt_mask, sample_name)
                
                # Save prediction
                if eval_config.get('save_predictions', True):
                    save_path = os.path.join(pred_dir, f"pred_{sample_name}")
                    save_mask(pred_mask, save_path)
                
                # Save overlay
                if eval_config.get('save_overlays', True):
                    save_path = os.path.join(overlay_dir, f"overlay_{sample_name}")
                    self.visualizer.save_overlay(image, pred_mask, save_path,
                                                title=f"Overlay: {sample_name}")
                
                # Save error map
                if eval_config.get('save_error_maps', True):
                    save_path = os.path.join(error_map_dir, f"error_{sample_name}")
                    self.visualizer.save_error_map(pred_mask, gt_mask, save_path,
                                                  title=f"Error Map: {sample_name}")
                
                # Save selected case studies (first 5 samples)
                if idx < 5:
                    save_path = os.path.join(case_study_dir, f"case_study_{idx+1}_{sample_name}")
                    self.visualizer.create_case_study(
                        image, gt_mask, pred_mask, bboxes, metrics,
                        save_path, sample_name
                    )
                
            except Exception as e:
                self.logger.error(f"Error processing {sample_name}: {str(e)}")
                continue
        
        self.logger.info(f"Inference complete. Processed {len(self.test_list)} samples.")
    
    def evaluate_and_report(self):
        """
        Generate evaluation report and summary statistics.
        """
        self.logger.info("=" * 80)
        self.logger.info("GENERATING EVALUATION REPORT")
        self.logger.info("=" * 80)
        
        eval_config = self.config.get('evaluation', {})
        
        # Print summary
        self.evaluator.print_summary()
        
        # Save detailed results to CSV
        if eval_config.get('save_metrics_csv', True):
            csv_path = os.path.join(
                eval_config.get('output_dir', 'results'),
                'evaluation_metrics.csv'
            )
            self.evaluator.save_results_to_csv(csv_path)
        
        # Plot metrics distribution
        results_dir = eval_config.get('output_dir', 'results')
        self.visualizer.plot_metrics_distribution(
            self.evaluator.results,
            os.path.join(results_dir, 'metrics_distribution.png')
        )
        
        self.logger.info("Evaluation report complete")
    
    def run(self, mode: str = 'inference'):
        """
        Run the complete pipeline.
        
        Args:
            mode: Pipeline mode ('inference' or 'train')
        """
        self.logger.info("=" * 80)
        self.logger.info(f"STARTING PIPELINE IN {mode.upper()} MODE")
        self.logger.info("=" * 80)
        
        # Step 1: Prepare data
        self.prepare_data()
        
        # Step 2: Load models
        self.load_models()
        
        # Step 3: Optional training
        if mode == 'train':
            self.train_weak_supervision()
        
        # Step 4: Inference
        self.run_inference()
        
        # Step 5: Evaluation and reporting
        self.evaluate_and_report()
        
        self.logger.info("=" * 80)
        self.logger.info("PIPELINE EXECUTION COMPLETE")
        self.logger.info("=" * 80)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Automated Dental Segmentation Pipeline'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        default='inference',
        choices=['inference', 'train'],
        help='Pipeline mode: inference (default) or train (with weak supervision)'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Initialize and run pipeline
    pipeline = DentalSegmentationPipeline(args.config)
    pipeline.run(mode=args.mode)


if __name__ == '__main__':
    main()
