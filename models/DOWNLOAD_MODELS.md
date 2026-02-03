# Pre-trained Model Download Guide

## Required Models for Dental Segmentation Pipeline

You need to download two pre-trained models to run the pipeline:

---

## 1. Grounding DINO Model

### Official Repository
**GitHub**: https://github.com/IDEA-Research/GroundingDINO

### Direct Download Links

**Model Checkpoint** (SwinT-OGC version):
```
https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
```

**Config File**:
```
https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py
```

### Download Instructions

**Option 1: Using wget**
```bash
cd "/Users/kabinesh/Desktop/dental segmentation/models"

# Download checkpoint
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth

# Download config
wget https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py
```

**Option 2: Using curl**
```bash
cd "/Users/kabinesh/Desktop/dental segmentation/models"

# Download checkpoint
curl -L -o groundingdino_swint_ogc.pth https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth

# Download config
curl -o GroundingDINO_SwinT_OGC.py https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py
```

**Option 3: Manual Download**
1. Visit: https://github.com/IDEA-Research/GroundingDINO/releases/tag/v0.1.0-alpha
2. Download `groundingdino_swint_ogc.pth`
3. Visit: https://github.com/IDEA-Research/GroundingDINO/blob/main/groundingdino/config/GroundingDINO_SwinT_OGC.py
4. Download the config file
5. Place both files in: `/Users/kabinesh/Desktop/dental segmentation/models/`

---

## 2. SAM-3 (Segment Anything Model)

### Official Repository
**GitHub**: https://github.com/facebookresearch/segment-anything

### Direct Download Links

**Model Checkpoint** (ViT-H version - highest quality):
```
https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

**Alternative Models** (if you need smaller/faster versions):
- ViT-L (Large): `https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth`
- ViT-B (Base): `https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth`

### Download Instructions

**Option 1: Using wget**
```bash
cd "/Users/kabinesh/Desktop/dental segmentation/models"

# Download SAM ViT-H checkpoint (recommended)
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

**Option 2: Using curl**
```bash
cd "/Users/kabinesh/Desktop/dental segmentation/models"

# Download SAM ViT-H checkpoint
curl -L -o sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

**Option 3: Manual Download**
1. Visit: https://github.com/facebookresearch/segment-anything#model-checkpoints
2. Click on the ViT-H model download link
3. Save as `sam_vit_h_4b8939.pth`
4. Place in: `/Users/kabinesh/Desktop/dental segmentation/models/`

---

## Quick Download Script

Save this as `download_models.sh` and run it:

```bash
#!/bin/bash

cd "/Users/kabinesh/Desktop/dental segmentation/models"

echo "Downloading Grounding DINO..."
curl -L -o groundingdino_swint_ogc.pth https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth

echo "Downloading Grounding DINO config..."
curl -o GroundingDINO_SwinT_OGC.py https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py

echo "Downloading SAM ViT-H..."
curl -L -o sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

echo "Download complete!"
ls -lh
```

**To use:**
```bash
chmod +x download_models.sh
./download_models.sh
```

---

## File Sizes (Approximate)

- **groundingdino_swint_ogc.pth**: ~660 MB
- **GroundingDINO_SwinT_OGC.py**: ~5 KB
- **sam_vit_h_4b8939.pth**: ~2.4 GB

**Total**: ~3.1 GB

Make sure you have sufficient disk space and a stable internet connection.

---

## Verification

After downloading, verify the files are in the correct location:

```bash
ls -lh "/Users/kabinesh/Desktop/dental segmentation/models/"
```

You should see:
```
groundingdino_swint_ogc.pth
GroundingDINO_SwinT_OGC.py
sam_vit_h_4b8939.pth
```

---

## Troubleshooting

**If downloads fail:**
1. Check your internet connection
2. Try using a different download method (wget vs curl)
3. Download manually from the GitHub release pages
4. Check if you have enough disk space (~3.1 GB needed)

**If you get SSL errors:**
```bash
# For wget
wget --no-check-certificate [URL]

# For curl
curl -k [URL]
```

---

## Next Steps

Once models are downloaded:
1. Verify they're in the `models/` directory
2. Update `config/config.yaml` if you used different model versions
3. Run the pipeline: `./venv/bin/python main.py --config config/config.yaml --mode inference`
