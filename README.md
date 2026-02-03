<<<<<<< HEAD
# DENTAL-SEGMENTATION
=======
# Automated Dental Segmentation System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A modular, foundation-model-based pipeline for automated segmentation of dental structures and carious lesions in dental X-ray images using Grounding DINO and SAM-3.

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Usage](#usage)
- [Configuration](#configuration)
- [Output](#output)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)

## 🔍 Overview

This project implements an automated segmentation system for dental X-ray images using a two-stage foundation model pipeline:

1. **Grounding DINO**: Pre-trained object detection model for localizing dental structures and carious regions
2. **SAM-3**: Pre-trained Segment Anything Model for generating precise pixel-level segmentation masks

The system addresses key challenges in dental radiograph analysis including low contrast, noise, overlapping anatomical structures, and morphological variability.

### Problem Statement

Dental X-ray images are critical for diagnosing oral diseases such as dental caries. Accurate segmentation is challenging due to:
- Low contrast between tissue types
- Image noise and artifacts
- Overlapping anatomical structures
- Variability in tooth morphology

Manual annotation is time-consuming and subject to inter-observer variability. This system provides an automated, reliable solution for precise delineation of dental structures and carious lesions.

## 🏗️ Architecture

```
Dental X-ray Image
        ↓
┌──────────────────────┐
│  Grounding DINO      │ → Object Detection & Localization
│  (Pre-trained)       │   Generates bounding box coordinates
└──────────────────────┘
        ↓
Bounding Box Coordinates
        ↓
┌──────────────────────┐
│  SAM-3               │ → Prompt-based Segmentation
│  (Pre-trained)       │   Generates pixel-level masks
└──────────────────────┘
        ↓
Segmentation Mask
```

**Key Characteristics:**
- Both models are pre-trained foundation models
- Grounding DINO used ONLY for localization (not fine-tuned)
- SAM-3 used ONLY for segmentation (inference mode only)
- No end-to-end training
- Optional weak supervision for Grounding DINO using bounding boxes derived from masks

## ✨ Features

### Core Capabilities
- **Automated Segmentation**: Two-stage pipeline for dental structure and caries segmentation
- **Modular Design**: Clean separation of detection, segmentation, evaluation, and visualization
- **Pre-trained Models**: Leverages state-of-the-art foundation models without extensive training
- **Weak Supervision**: Optional domain adaptation using bounding boxes derived from masks

### Evaluation & Visualization
- **Comprehensive Metrics**: Dice, IoU, Precision, Recall, F1, Accuracy, Sensitivity, Specificity, Hausdorff Distance
- **Rich Visualizations**: 
  - Overlay visualizations (predictions on original images)
  - Error maps (TP/FP/FN/TN classification)
  - Side-by-side comparisons
  - Detailed case studies
  - Metrics distribution plots

### Outputs
- Predicted segmentation masks
- Overlay visualizations
- Error visualization maps
- Quantitative metrics (CSV reports)
- Case study reports with detailed analysis

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- 16GB RAM minimum

### Step 1: Clone or Download Repository

```bash
cd "/Users/kabinesh/Desktop/dental segmentation"
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate  # On Windows
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download Pre-trained Models

#### Grounding DINO
1. Download from: [Grounding DINO Repository](https://github.com/IDEA-Research/GroundingDINO)
2. Place checkpoint in `models/groundingdino_swint_ogc.pth`
3. Place config in `models/GroundingDINO_SwinT_OGC.py`

#### SAM-3
1. Download from: [Segment Anything Repository](https://github.com/facebookresearch/segment-anything)
2. Place checkpoint in `models/sam_vit_h_4b8939.pth`

**Note**: Update paths in `config/config.yaml` if using different locations.

## 📂 Dataset Setup

### Expected Structure

```
Dental_Dataset/
├── Carries/
│   ├── caries_001.jpg
│   ├── caries_001_mask.png
│   ├── caries_002.jpg
│   ├── caries_002_mask.png
│   └── ...
└── Normal/
    ├── normal_001.jpg
    ├── normal_001_mask.png
    ├── normal_002.jpg
    ├── normal_002_mask.png
    └── ...
```

### Requirements
- **Total Images**: 1,132 (566 caries, 566 normal)
- **Image Format**: JPG, PNG, JPEG, or BMP
- **Mask Format**: Binary PNG (0 = background, 255 = foreground)
- **Naming Convention**: Masks should have `_mask` suffix or same name with different extension

### Data Split
- Training: 70% (793 images)
- Validation: 15% (170 images)
- Testing: 15% (169 images)

Splits are created automatically with balanced class distribution.

## 🚀 Usage

### Basic Inference (Recommended)

Run the pipeline with pre-trained models in inference mode:

```bash
python main.py --config config/config.yaml --mode inference
```

### Training with Weak Supervision (Optional)

Adapt Grounding DINO to the dental domain using bounding boxes derived from masks:

1. Edit `config/config.yaml`:
```yaml
training:
  enable_weak_supervision: true
```

2. Run:
```bash
python main.py --config config/config.yaml --mode train
```

**Important**: Only Grounding DINO is adapted. SAM-3 remains in inference mode.

### Custom Configuration

```bash
python main.py --config path/to/custom_config.yaml --mode inference
```

## ⚙️ Configuration

Edit `config/config.yaml` to customize the pipeline. Key sections:

### Dataset Configuration
```yaml
dataset:
  root_dir: "Dental_Dataset"
  caries_dir: "Carries"
  normal_dir: "Normal"
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15
  random_seed: 42
```

### Model Configuration
```yaml
grounding_dino:
  checkpoint_path: "models/groundingdino_swint_ogc.pth"
  box_threshold: 0.35
  text_prompts:
    - "tooth"
    - "dental caries"
    - "cavity"

sam:
  checkpoint_path: "models/sam_vit_h_4b8939.pth"
  model_type: "vit_h"
  min_mask_region_area: 100
```

### Evaluation Configuration
```yaml
evaluation:
  save_predictions: true
  save_overlays: true
  save_error_maps: true
  output_dir: "results"
```

## 📊 Output

### Directory Structure

```
results/
├── predictions/           # Binary segmentation masks
├── overlays/             # Overlay visualizations
├── error_maps/           # Error visualization maps
├── case_studies/         # Detailed case studies
├── evaluation_metrics.csv  # Quantitative results
└── metrics_distribution.png  # Metrics distribution plot
```

### Evaluation Metrics

All metrics are computed pixel-wise:

- **Dice Similarity Coefficient (DSC)**: Overlap between prediction and ground truth
- **Intersection over Union (IoU)**: Jaccard index for segmentation quality
- **Precision**: Proportion of correct positive predictions
- **Recall**: Proportion of actual positives detected
- **F1-Score**: Harmonic mean of precision and recall
- **Pixel Accuracy**: Overall correctness
- **Sensitivity**: True positive rate
- **Specificity**: True negative rate
- **Hausdorff Distance**: Boundary alignment quality (lower is better)

## 📁 Project Structure

```
dental-segmentation/
├── config/
│   └── config.yaml          # Configuration file
├── src/
│   ├── __init__.py          # Package initialization
│   ├── data_loader.py       # Dataset loading and splitting
│   ├── grounding_dino_inference.py  # Grounding DINO wrapper
│   ├── sam_segmentation.py  # SAM-3 wrapper
│   ├── evaluation.py        # Metrics computation
│   ├── visualization.py     # Visualization utilities
│   └── utils.py             # Helper functions
├── models/                  # Pre-trained model checkpoints
├── logs/                    # Execution logs
├── results/                 # Output directory
├── main.py                  # Main pipeline script
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 📖 Methodology

### Stage 1: Localization (Grounding DINO)

Grounding DINO identifies and localizes regions of interest within dental X-ray images:
- Processes input image using transformer-based architecture
- Outputs bounding box coordinates for detected regions
- Can be adapted using weak supervision (bounding boxes from masks)
- Robust to low contrast and noise

### Stage 2: Segmentation (SAM-3)

SAM-3 generates precise pixel-level masks from spatial prompts:
- Receives bounding boxes from Grounding DINO
- Produces binary segmentation masks
- Used in inference mode only (no training)
- Handles morphological variability and overlapping structures

### Ground Truth Mask Usage

Masks are used for:
1. **Weak Supervision** (optional): Deriving bounding boxes for Grounding DINO adaptation
2. **Evaluation**: Computing quantitative metrics on test set

**Not used for**: Pixel-level training or SAM-3 fine-tuning

## 📈 Evaluation Metrics

### Pixel-wise Metrics

**Dice Coefficient**:
```
Dice = 2 × |Prediction ∩ GroundTruth| / (|Prediction| + |GroundTruth|)
```

**IoU (Jaccard Index)**:
```
IoU = |Prediction ∩ GroundTruth| / |Prediction ∪ GroundTruth|
```

**Precision & Recall**:
```
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
```

**F1-Score**:
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

### Boundary Metrics

**Hausdorff Distance**: Measures maximum distance between predicted and ground truth boundaries. Lower values indicate better boundary alignment.

## 🔧 Troubleshooting

### Common Issues

**1. Model checkpoint not found**
- Download models from official repositories
- Update paths in `config/config.yaml`

**2. CUDA out of memory**
- Reduce batch size in config
- Use smaller SAM model (`vit_b` instead of `vit_h`)
- Process images in smaller batches

**3. Dataset structure error**
- Verify folder names match config
- Ensure masks have correct naming convention
- Check image and mask formats

**4. Import errors**
- Install all requirements: `pip install -r requirements.txt`
- Verify Python version >= 3.8

### Performance Optimization

**For faster inference**:
- Use GPU if available
- Enable mixed precision in config
- Reduce SAM points_per_side parameter

**For better accuracy**:
- Increase box_threshold for Grounding DINO
- Enable weak supervision training
- Adjust text prompts for domain specificity

## 📝 Citation

If you use this code in your research, please cite:

```
@misc{dental_segmentation_2026,
  title={Automated Segmentation of Dental Structures and Carious Lesions Using Foundation Models},
  author={Your Name},
  year={2026},
  howpublished={\url{https://github.com/yourusername/dental-segmentation}}
}
```

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) - Object detection foundation model
- [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything) - Segmentation foundation model
- Dental Dataset contributors

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact [your.email@example.com].

---

**Note**: This is an academic research project for automated dental segmentation. Results should be validated by clinical experts before deployment in medical settings.
>>>>>>> 2ca96f1 (Add sample test images for demo)
