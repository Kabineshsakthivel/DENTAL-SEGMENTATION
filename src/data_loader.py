"""
Data loader module for the Dental Dataset.
Handles loading images and masks, creating train/val/test splits, and batch processing.
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from torch.utils.data import Dataset
import logging

from .utils import load_image, load_mask


class DentalDataset(Dataset):
    """
    PyTorch Dataset for dental X-ray images and segmentation masks.
    
    This dataset handles:
    - Loading images from Carries and Normal folders
    - Loading corresponding binary segmentation masks
    - Balanced sampling from both classes
    - Data augmentation (optional)
    """
    
    def __init__(
        self,
        root_dir: str,
        image_list: List[Tuple[str, str, str]],
        transform=None,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize the dataset.
        
        Args:
            root_dir: Root directory of the dataset
            image_list: List of tuples (image_path, mask_path, label)
            transform: Optional transformations to apply
            logger: Logger instance
        """
        self.root_dir = root_dir
        self.image_list = image_list
        self.transform = transform
        self.logger = logger or logging.getLogger('DentalDataset')
        
        self.logger.info(f"Initialized dataset with {len(self.image_list)} samples")
    
    def __len__(self) -> int:
        """Return the total number of samples."""
        return len(self.image_list)
    
    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Dictionary containing:
                - 'image': RGB image as numpy array
                - 'mask': Binary mask as numpy array
                - 'label': Class label ('caries' or 'normal')
                - 'image_path': Path to the image file
                - 'mask_path': Path to the mask file
        """
        image_path, mask_path, label = self.image_list[idx]
        
        # Load image and mask
        image = load_image(image_path, rgb=True)
        mask = load_mask(mask_path)
        
        # Apply transformations if specified
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        
        return {
            'image': image,
            'mask': mask,
            'label': label,
            'image_path': image_path,
            'mask_path': mask_path,
            'image_name': os.path.basename(image_path)
        }
    
    def get_class_distribution(self) -> Dict[str, int]:
        """
        Get the distribution of classes in the dataset.
        
        Returns:
            Dictionary with class names as keys and counts as values
        """
        distribution = {'caries': 0, 'normal': 0}
        
        for _, _, label in self.image_list:
            distribution[label] += 1
        
        return distribution


def create_data_splits(
    root_dir: str,
    caries_dir: str,
    normal_dir: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    image_extensions: List[str] = None,
    logger: Optional[logging.Logger] = None
) -> Tuple[List, List, List]:
    """
    Create train/validation/test splits from the Dental Dataset.
    
    The dataset structure is expected to be:
    root_dir/
        ├── Carries/
        │   ├── image1.jpg
        │   ├── image1_mask.png
        │   └── ...
        └── Normal/
            ├── image2.jpg
            ├── image2_mask.png
            └── ...
    
    Args:
        root_dir: Root directory containing Carries and Normal folders
        caries_dir: Name of the caries folder
        normal_dir: Name of the normal folder
        train_ratio: Proportion of data for training
        val_ratio: Proportion of data for validation
        test_ratio: Proportion of data for testing
        random_seed: Random seed for reproducibility
        image_extensions: List of valid image extensions
        logger: Logger instance
        
    Returns:
        Tuple of (train_list, val_list, test_list)
        Each list contains tuples of (image_path, mask_path, label)
    """
    if logger is None:
        logger = logging.getLogger('DataSplits')
    
    if image_extensions is None:
        image_extensions = ['.jpg', '.png', '.jpeg', '.bmp']
    
    # Validate split ratios
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Split ratios must sum to 1.0"
    
    # Set random seed
    random.seed(random_seed)
    
    # Get subdirectory names from config (with defaults)
    images_subdir = "images"  # Default
    masks_subdir = "masks"    # Default
    
    # Collect caries samples
    caries_path = os.path.join(root_dir, caries_dir)
    caries_samples = _collect_samples(
        caries_path, 'caries', image_extensions, logger,
        images_subdir, masks_subdir
    )
    
    # Collect normal samples
    normal_path = os.path.join(root_dir, normal_dir)
    normal_samples = _collect_samples(
        normal_path, 'normal', image_extensions, logger,
        images_subdir, masks_subdir
    )
    
    logger.info(f"Total caries samples: {len(caries_samples)}")
    logger.info(f"Total normal samples: {len(normal_samples)}")
    
    # Shuffle samples
    random.shuffle(caries_samples)
    random.shuffle(normal_samples)
    
    # Split caries samples
    caries_train, caries_val, caries_test = _split_samples(
        caries_samples, train_ratio, val_ratio, test_ratio
    )
    
    # Split normal samples
    normal_train, normal_val, normal_test = _split_samples(
        normal_samples, train_ratio, val_ratio, test_ratio
    )
    
    # Combine and shuffle
    train_list = caries_train + normal_train
    val_list = caries_val + normal_val
    test_list = caries_test + normal_test
    
    random.shuffle(train_list)
    random.shuffle(val_list)
    random.shuffle(test_list)
    
    logger.info(f"Data split complete:")
    logger.info(f"  Training samples: {len(train_list)} "
                f"(caries: {len(caries_train)}, normal: {len(normal_train)})")
    logger.info(f"  Validation samples: {len(val_list)} "
                f"(caries: {len(caries_val)}, normal: {len(normal_val)})")
    logger.info(f"  Test samples: {len(test_list)} "
                f"(caries: {len(caries_test)}, normal: {len(normal_test)})")
    
    return train_list, val_list, test_list


def _collect_samples(
    folder_path: str,
    label: str,
    image_extensions: List[str],
    logger: logging.Logger,
    images_subdir: str = "images",
    masks_subdir: str = "masks"
) -> List[Tuple[str, str, str]]:
    """
    Collect image-mask pairs from a folder with separate images/ and masks/ subdirectories.
    
    Args:
        folder_path: Path to folder containing images and masks subdirectories
        label: Class label for these samples
        image_extensions: Valid image extensions
        logger: Logger instance
        images_subdir: Name of subdirectory containing images
        masks_subdir: Name of subdirectory containing masks
        
    Returns:
        List of tuples (image_path, mask_path, label)
    """
    samples = []
    
    images_path = os.path.join(folder_path, images_subdir)
    masks_path = os.path.join(folder_path, masks_subdir)
    
    if not os.path.exists(images_path):
        logger.warning(f"Images folder not found: {images_path}")
        return samples
    
    if not os.path.exists(masks_path):
        logger.warning(f"Masks folder not found: {masks_path}")
        return samples
    
    # Get all image files
    all_files = os.listdir(images_path)
    
    # Filter image files
    image_files = [
        f for f in all_files
        if any(f.lower().endswith(ext) for ext in image_extensions)
    ]
    
    for image_file in image_files:
        image_path = os.path.join(images_path, image_file)
        
        # Try to find corresponding mask
        mask_path = _find_mask_for_image(
            masks_path, image_file, image_extensions
        )
        
        if mask_path and os.path.exists(mask_path):
            samples.append((image_path, mask_path, label))
        else:
            logger.warning(f"Mask not found for image: {image_file}")
    
    return samples


def _find_mask_for_image(
    folder_path: str,
    image_file: str,
    image_extensions: List[str]
) -> Optional[str]:
    """
    Find the corresponding mask file for an image.
    
    Tries several common naming conventions:
    - image.png -> image-mask.png (primary pattern)
    - image.jpg -> image-mask.png
    - image.jpg -> image-mask.jpg
    
    Args:
        folder_path: Folder containing the mask files
        image_file: Image filename
        image_extensions: Valid image extensions
        
    Returns:
        Path to mask file or None if not found
    """
    # Get base name without extension
    base_name = os.path.splitext(image_file)[0]
    
    # Try different mask naming conventions
    # Pattern 1: basename-mask.ext (e.g., benign-1.png -> benign-1-mask.png)
    for ext in image_extensions:
        mask_name = f"{base_name}-mask{ext}"
        mask_path = os.path.join(folder_path, mask_name)
        if os.path.exists(mask_path):
            return mask_path
    
    # Pattern 2: basename_mask.ext (e.g., image.png -> image_mask.png)
    for ext in image_extensions:
        mask_name = f"{base_name}_mask{ext}"
        mask_path = os.path.join(folder_path, mask_name)
        if os.path.exists(mask_path):
            return mask_path
    
    # Pattern 3: same name with different extension
    for ext in image_extensions:
        if ext != os.path.splitext(image_file)[1]:
            mask_name = f"{base_name}{ext}"
            mask_path = os.path.join(folder_path, mask_name)
            if os.path.exists(mask_path):
                return mask_path
    
    return None


def _split_samples(
    samples: List,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float
) -> Tuple[List, List, List]:
    """
    Split samples into train/val/test sets.
    
    Args:
        samples: List of samples to split
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        
    Returns:
        Tuple of (train_samples, val_samples, test_samples)
    """
    n_samples = len(samples)
    
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    
    train_samples = samples[:n_train]
    val_samples = samples[n_train:n_train + n_val]
    test_samples = samples[n_train + n_val:]
    
    return train_samples, val_samples, test_samples
