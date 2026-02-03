#!/bin/bash

# Model Download Script for Dental Segmentation Pipeline
# This script downloads Grounding DINO and SAM-3 pre-trained models

set -e  # Exit on error

echo "=========================================="
echo "Dental Segmentation - Model Downloader"
echo "=========================================="
echo ""

# Navigate to models directory
cd "/Users/kabinesh/Desktop/dental segmentation/models"

echo "Current directory: $(pwd)"
echo ""

# Download Grounding DINO
echo "📥 Downloading Grounding DINO model (~660 MB)..."
echo "URL: https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
curl -L -o groundingdino_swint_ogc.pth \
  https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth

echo "✅ Grounding DINO checkpoint downloaded"
echo ""

# Download Grounding DINO config
echo "📥 Downloading Grounding DINO config file..."
curl -o GroundingDINO_SwinT_OGC.py \
  https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py

echo "✅ Grounding DINO config downloaded"
echo ""

# Download SAM-3
echo "📥 Downloading SAM ViT-H model (~2.4 GB)..."
echo "This may take several minutes depending on your connection..."
echo "URL: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
curl -L -o sam_vit_h_4b8939.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

echo "✅ SAM ViT-H checkpoint downloaded"
echo ""

# Verify downloads
echo "=========================================="
echo "Verifying downloaded files..."
echo "=========================================="
echo ""

ls -lh

echo ""
echo "=========================================="
echo "✅ All models downloaded successfully!"
echo "=========================================="
echo ""
echo "Downloaded files:"
echo "  - groundingdino_swint_ogc.pth (~660 MB)"
echo "  - GroundingDINO_SwinT_OGC.py (~5 KB)"
echo "  - sam_vit_h_4b8939.pth (~2.4 GB)"
echo ""
echo "Total size: ~3.1 GB"
echo ""
echo "Next steps:"
echo "1. Run the pipeline:"
echo "   cd '/Users/kabinesh/Desktop/dental segmentation'"
echo "   ./venv/bin/python main.py --config config/config.yaml --mode inference"
echo ""
echo "2. Check results in the 'results/' directory"
echo ""
