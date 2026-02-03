"""
Utility functions for the dental segmentation pipeline.
Provides common helper functions for file I/O, configuration loading, and preprocessing.
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch
from PIL import Image
import cv2


def setup_logging(name: str = "DentalSegmentation", config: Optional[Dict] = None) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        name: Logger name
        config: Optional configuration dictionary
        
    Returns:
        Configured logger instance
    """
    # Get logging config if provided
    log_config = {}
    if config is not None:
        log_config = config.get('logging', {})
    log_level = getattr(logging, log_config.get('level', 'INFO'))
    log_file = log_config.get('log_file', 'logs/pipeline.log')
    
    # Create log directory if it doesn't exist
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler() if log_config.get('console_output', True) else logging.NullHandler()
        ]
    )
    
    logger = logging.getLogger('DentalSegmentation')
    return logger


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_output_directories(config: Dict[str, Any]) -> None:
    """
    Create all necessary output directories based on configuration.
    
    Args:
        config: Configuration dictionary
    """
    eval_config = config.get('evaluation', {})
    
    directories = [
        eval_config.get('output_dir', 'results'),
        eval_config.get('predictions_dir', 'results/predictions'),
        eval_config.get('overlays_dir', 'results/overlays'),
        eval_config.get('error_maps_dir', 'results/error_maps'),
        eval_config.get('case_studies_dir', 'results/case_studies'),
        config.get('training', {}).get('checkpoint_dir', 'checkpoints'),
        'logs'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def load_image(image_path: str, rgb: bool = True) -> np.ndarray:
    """
    Load an image from file.
    
    Args:
        image_path: Path to image file
        rgb: If True, convert to RGB; otherwise keep as grayscale
        
    Returns:
        Image as numpy array
    """
    image = Image.open(image_path)
    
    if rgb and image.mode != 'RGB':
        image = image.convert('RGB')
    elif not rgb and image.mode != 'L':
        image = image.convert('L')
    
    return np.array(image)


def load_mask(mask_path: str) -> np.ndarray:
    """
    Load a binary segmentation mask from file.
    
    Args:
        mask_path: Path to mask file
        
    Returns:
        Binary mask as numpy array (0 or 1)
    """
    mask = Image.open(mask_path).convert('L')
    mask = np.array(mask)
    
    # Ensure binary mask (0 or 1)
    mask = (mask > 127).astype(np.uint8)
    
    return mask


def save_mask(mask: np.ndarray, save_path: str) -> None:
    """
    Save a binary segmentation mask to file.
    
    Args:
        mask: Binary mask as numpy array
        save_path: Path to save mask
    """
    # Ensure binary and scale to 0-255
    mask_uint8 = (mask > 0).astype(np.uint8) * 255
    Image.fromarray(mask_uint8).save(save_path)


def mask_to_bounding_boxes(mask: np.ndarray, min_area: int = 100) -> List[List[int]]:
    """
    Extract bounding boxes from a binary segmentation mask.
    This is used to derive weak supervision for Grounding DINO.
    
    Args:
        mask: Binary segmentation mask
        min_area: Minimum area for valid bounding boxes
        
    Returns:
        List of bounding boxes in [x_min, y_min, x_max, y_max] format
    """
    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    
    bounding_boxes = []
    
    # Skip background (label 0)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        
        if area >= min_area:
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            
            bounding_boxes.append([x, y, x + w, y + h])
    
    return bounding_boxes


def bounding_box_to_points(bbox: List[int], mode: str = 'center') -> List[int]:
    """
    Convert bounding box to point prompts for SAM.
    
    Args:
        bbox: Bounding box in [x_min, y_min, x_max, y_max] format
        mode: Point extraction mode ('center', 'corners', or 'centroid')
        
    Returns:
        Point coordinates [x, y]
    """
    x_min, y_min, x_max, y_max = bbox
    
    if mode == 'center':
        # Return center point
        x_center = (x_min + x_max) // 2
        y_center = (y_min + y_max) // 2
        return [x_center, y_center]
    elif mode == 'corners':
        # Return all four corners
        return [
            [x_min, y_min],
            [x_max, y_min],
            [x_min, y_max],
            [x_max, y_max]
        ]
    elif mode == 'centroid':
        # Same as center for bounding boxes
        return bounding_box_to_points(bbox, mode='center')
    else:
        raise ValueError(f"Unknown mode: {mode}")


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize image to [0, 1] range.
    
    Args:
        image: Input image
        
    Returns:
        Normalized image
    """
    return image.astype(np.float32) / 255.0


def resize_image_and_mask(
    image: np.ndarray,
    mask: np.ndarray,
    target_size: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resize image and mask to target size.
    
    Args:
        image: Input image
        mask: Binary mask
        target_size: Target size as (height, width)
        
    Returns:
        Tuple of (resized_image, resized_mask)
    """
    image_resized = cv2.resize(image, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)
    mask_resized = cv2.resize(mask, (target_size[1], target_size[0]), interpolation=cv2.INTER_NEAREST)
    
    return image_resized, mask_resized


def get_device(config: Dict[str, Any]) -> torch.device:
    """
    Get PyTorch device based on configuration and availability.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        PyTorch device
    """
    system_config = config.get('system', {})
    use_gpu = system_config.get('use_gpu', True)
    
    if use_gpu and torch.cuda.is_available():
        gpu_id = system_config.get('gpu_id', 0)
        device = torch.device(f'cuda:{gpu_id}')
    else:
        device = torch.device('cpu')
    
    return device


def calculate_dataset_statistics(images: List[np.ndarray]) -> Dict[str, Any]:
    """
    Calculate mean and standard deviation of dataset for normalization.
    
    Args:
        images: List of images as numpy arrays
        
    Returns:
        Dictionary containing mean and std for each channel
    """
    all_pixels = []
    
    for image in images:
        if len(image.shape) == 3:
            # RGB image
            all_pixels.append(image.reshape(-1, image.shape[-1]))
        else:
            # Grayscale image
            all_pixels.append(image.reshape(-1, 1))
    
    all_pixels = np.vstack(all_pixels)
    
    mean = np.mean(all_pixels, axis=0)
    std = np.std(all_pixels, axis=0)
    
    return {
        'mean': mean.tolist(),
        'std': std.tolist()
    }


def print_system_info(logger: logging.Logger, config: Dict[str, Any]) -> None:
    """
    Print system and configuration information.
    
    Args:
        logger: Logger instance
        config: Configuration dictionary
    """
    logger.info("=" * 80)
    logger.info("DENTAL SEGMENTATION PIPELINE - SYSTEM INFORMATION")
    logger.info("=" * 80)
    logger.info(f"PyTorch Version: {torch.__version__}")
    logger.info(f"CUDA Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        logger.info(f"CUDA Version: {torch.version.cuda}")
        logger.info(f"Number of GPUs: {torch.cuda.device_count()}")
        logger.info(f"Current GPU: {torch.cuda.get_device_name(0)}")
    
    logger.info(f"Device: {get_device(config)}")
    logger.info("=" * 80)
