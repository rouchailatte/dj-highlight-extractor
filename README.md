# DJ Video Highlight Extractor

State-of-the-art multimodal temporal action localization system for extracting highlight snippets from DJ/live music performance videos.

## Overview

This system automatically identifies musically and visually interesting 60-second segments from hour-long DJ performance videos, trained on 1,029 human-annotated highlights across 399 videos from byyb.radio.

**Architecture**: Moment-DETR + PseudoFormer Hybrid with multimodal fusion

**Key Features**:
- Multimodal analysis (video + audio)
- Transformer-based temporal localization
- DJ-specific audio features (beat detection, EQ manipulation, drop detection)
- Integer-aware evaluation metrics
- 60-second bias prior for natural highlight length
- BF16 mixed precision training for RTX 5070

## Requirements

**Hardware**:
- NVIDIA RTX 5070 (12GB VRAM) or equivalent
- Intel i9 Ultra 285K or equivalent
- 16GB+ RAM
- 100GB+ disk space for features and checkpoints

**Software**:
- Python 3.13+
- CUDA 12.8+
- PyTorch 2.7.0+ with CUDA 12.8
- ffmpeg with NVDEC/NVENC support

## Installation

```bash
# Create virtual environment
python3 -m venv highlight
source highlight/bin/activate

# Install PyTorch with CUDA 12.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install dependencies
pip install -r requirements.txt
```

## Project Structure

```
highlight_trainer/
├── data/
│   ├── django_loader.py      # Load data from byyb Django database
│   ├── video_features.py     # Video feature extraction (50 FPS → 2 FPS)
│   ├── audio_features.py     # Audio feature extraction with DJ-specific features
│   └── dataset.py            # PyTorch Dataset with sliding windows
├── models/
│   ├── fusion.py             # Multimodal fusion (6-layer Transformer)
│   ├── detection_head.py     # DETR-style detection head
│   └── full_model.py         # Complete model
├── training/
│   └── train.py              # Training script (BF16, gradient clipping, early stopping)
├── evaluation/
│   └── metrics.py            # Integer-aware mAP, Recall@K, IoU
├── inference/
│   └── predict.py            # Production inference API
├── scripts/
├── tests/
└── README.md
```

## Data Specifications

**Source Videos**:
- Codec: H.264, 1920x1080, 50 FPS, 48kHz stereo audio
- Duration: ~60 minutes per video
- Format: file:///mnt/byyb_data/Processed/events/...

**Annotations**:
- 1,029 highlights across 399 videos
- 86.3% are exactly 60 seconds
- Mean: 2.56 highlights per video
- Integer timestamps (±1 second precision)

## Usage

### Training

```bash
# Activate environment
source highlight/bin/activate

# Start training
cd training
python train.py

# Training will:
# - Load data from Django database
# - Create event-stratified train/val/test splits
# - Train with BF16 mixed precision
# - Save best model to checkpoints/best_model.pth
# - Log to tensorboard (logs/)
```

Monitor training with TensorBoard:
```bash
tensorboard --logdir logs
```

### Inference

```bash
# Extract highlights from a video
python inference/predict.py \
  --video /path/to/video.mp4 \
  --checkpoint checkpoints/best_model.pth \
  --top_n 6 \
  --threshold 0.3

# Output: video_highlights.json
```

**Output Format**:
```json
[
  {
    "start_time": 160,
    "end_time": 220,
    "confidence": 0.92,
    "rank": 1
  },
  ...
]
```

## Model Architecture

```
Input (60-min video @ 50 FPS + 48kHz audio)
    ↓
Video Feature Extractor (50 FPS → 2 FPS sampling)
    → [T_v=1800, D_v=768]
    ↓
Audio Feature Extractor (librosa + DJ-specific)
    → [T_a=1800, D_a=128]
    ↓
Multimodal Fusion (6-layer Transformer)
    → [T=1800, D=512]
    ↓
Detection Head (DETR-style with 10 queries)
    ↓
Output: Top-N ranked highlights
```

## Performance Targets

**Minimum Viable Performance (MVP)**:
- mAP@IoU=0.5: ≥ 0.40
- Recall@5, IoU=0.5: ≥ 0.70
- Duration MAE: ≤ 5.0 seconds
- Inference: < 2 minutes per 60-min video

**Production Target**:
- mAP@IoU=0.5: ≥ 0.60
- Recall@5, IoU=0.5: ≥ 0.85
- Duration MAE: ≤ 3.0 seconds
- Human acceptance: ≥ 0.80

## Training Strategy

**Stage 1** (Frozen backbone, 10 epochs):
- Freeze video/audio encoders
- Train only fusion + detection head
- Learning rate: 1e-4

**Stage 2** (End-to-end, 40-90 epochs):
- Unfreeze all layers
- Fine-tune entire model
- Learning rate: 1e-5
- Early stopping with patience=10

## Loss Function

```python
L_total = (
    2.0 * L_localization +    # L1 loss on (center, width)
    1.0 * L_saliency +        # Focal loss for confidence
    1.0 * L_boundary +        # GIoU loss for temporal overlap
    0.5 * L_uncertainty +     # Weak supervision handling
    0.3 * L_width_prior       # Bias towards 60s segments
)
```

## Evaluation

```bash
# Evaluate on test set
python scripts/evaluate.py \
  --checkpoint checkpoints/best_model.pth \
  --split test
```

Metrics:
- mAP@IoU=0.5, mAP@IoU=0.7
- Recall@K (K=1,3,5)
- Duration MAE
- Boundary tolerance (±2 seconds)

## Hardware Optimization

**RTX 5070 (Blackwell)**:
- BF16 mixed precision (native support)
- CUDA 12.8+ required
- TensorRT 10.8 for inference optimization
- Expected inference: ~1-2s per 60-min video

**Memory Usage**:
- Training: ~4-6GB VRAM (batch size 4)
- Inference: ~2-4GB VRAM
- Plenty of headroom on 12GB card

## Development Roadmap

**Week 1**: Environment setup, data pipeline, feature extraction
**Week 2**: Model implementation (fusion + detection head)
**Week 3**: Training and evaluation
**Week 4**: Deployment and optimization

## Troubleshooting

**PyTorch not detecting GPU**:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```
If False, reinstall PyTorch with CUDA 12.8.

**Out of memory**:
- Reduce batch size in `training/train.py`
- Enable feature caching in dataset
- Reduce segment duration (default 180s)

**Slow feature extraction**:
- Use ffmpeg method (faster than OpenCV)
- Enable feature caching
- Parallelize with num_workers in DataLoader

## Citation

Based on research from:
- Moment-DETR (NeurIPS 2021): https://arxiv.org/abs/2107.09609
- PseudoFormer (2025): https://arxiv.org/abs/2504.14860

## License

Internal use for byyb.radio. Not for redistribution.

## Contact

For issues or questions, contact the byyb.radio development team.
