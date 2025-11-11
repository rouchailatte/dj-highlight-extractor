# Quick Start Guide

## Setup (5 minutes)

```bash
cd /home/yb/Documents/highlight_trainer

# Activate environment
source highlight/bin/activate

# Install missing dependencies (Django + celery for byyb integration)
pip install Django celery
```

## Test Components (1 minute)

```bash
# Test model components
python models/fusion.py
python models/detection_head.py

# Test metrics
python -c "from evaluation.metrics import calculate_iou; print('✓ Metrics work')"
```

## Test Full Pipeline (2-3 minutes)

```bash
# This will test data loading, dataset creation, and model forward/backward passes
python tests/test_pipeline.py
```

**Note**: If video files are not accessible, the test will skip dataset loading but still test the model components.

## Start Training

```bash
# Make sure you're in the project root
cd /home/yb/Documents/highlight_trainer

# Start training (will run for ~2-5 hours on RTX 5070)
source highlight/bin/activate
python training/train.py
```

Training will:
- Load 399 videos with 1,029 annotations from Django database
- Create train/val/test splits (event-stratified)
- Train with BF16 mixed precision
- Save best model to `checkpoints/best_model.pth`
- Log metrics to TensorBoard (`logs/`)

Monitor training:
```bash
tensorboard --logdir logs
```

## Inference on New Video

```bash
python inference/predict.py \
  --video /path/to/video.mp4 \
  --checkpoint checkpoints/best_model.pth \
  --top_n 6 \
  --threshold 0.3
```

Output: `video_highlights.json` with timestamps and confidence scores.

## Expected Timeline

**Week 1** (Current - Setup & Testing):
- ✅ Environment setup
- ✅ Implementation complete
- 🔄 Pipeline testing
- ⏳ First training run

**Week 2-3** (Training & Validation):
- Stage 1: Frozen backbone (10 epochs, ~2-3 hours)
- Stage 2: End-to-end fine-tuning (40-90 epochs, ~1-2 days)
- Validation: mAP@0.5 ≥ 0.40 target

**Week 4** (Optimization & Deployment):
- TensorRT optimization
- Integration with processing-server
- Production deployment

## Hardware Requirements

**Verified Working**:
- ✅ RTX 5070 (12GB VRAM)
- ✅ CUDA 12.8
- ✅ PyTorch 2.9.1+cu128
- ✅ BF16 mixed precision support

**Memory Usage**:
- Training: ~4-6GB VRAM (batch size 4)
- Inference: ~2-4GB VRAM
- Feature cache: ~10-20GB disk space

## Troubleshooting

**Django import error**:
```bash
pip install Django celery redis  # Install byyb dependencies
```

**CUDA out of memory**:
- Reduce batch size in `training/train.py` (line ~200)
- Enable feature caching to reduce memory
- Reduce segment_duration from 180 to 120

**Slow feature extraction**:
- Make sure ffmpeg method is enabled (faster than OpenCV)
- Enable feature caching in dataset
- Use `num_workers=4` in DataLoader

**Video files not found**:
- Check video paths in Django database
- Videos should be at: `/mnt/byyb_data/Processed/events/...`
- Run with `verify_files=True` in `load_training_data()`

## Next Steps

1. **Test Pipeline**: Run `python tests/test_pipeline.py`
2. **First Training Run**: Start training with default settings
3. **Monitor Progress**: Use TensorBoard to track metrics
4. **Evaluate**: Check if mAP@0.5 ≥ 0.40 on test set
5. **Optimize**: If needed, tune hyperparameters or add more data

## Support

For issues or questions:
- Check README.md for detailed documentation
- Review model architecture in `models/`
- Check training logs in `logs/`
- Review code comments in source files
