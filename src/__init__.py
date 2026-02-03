"""
Automated Dental Segmentation System
Using Grounding DINO and SAM-3 Foundation Models

This package provides a modular pipeline for automated segmentation
of dental structures and carious lesions in dental X-ray images.
"""

__version__ = "1.0.0"
__author__ = "Dental Segmentation Research Team"

from .data_loader import DentalDataset, create_data_splits
from .grounding_dino_inference import GroundingDINODetector
from .sam_segmentation import SAMSegmentor
from .evaluation import SegmentationEvaluator
from .visualization import SegmentationVisualizer

__all__ = [
    "DentalDataset",
    "create_data_splits",
    "GroundingDINODetector",
    "SAMSegmentor",
    "SegmentationEvaluator",
    "SegmentationVisualizer",
]
