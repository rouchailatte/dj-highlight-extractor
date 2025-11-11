"""
Test complete pipeline on a sample video
"""

import torch
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.django_loader import load_training_data
from data.dataset import DJHighlightDataset
from models.full_model import DJHighlightModel
from models.detection_head import compute_detection_loss
from evaluation.metrics import evaluate_batch

def test_data_loading():
    """Test data loading from Django"""
    print("\n" + "="*60)
    print("TEST 1: Data Loading")
    print("="*60)

    data = load_training_data(verify_files=False, verify_specs=False)

    assert len(data) > 0, "No data loaded"
    print(f"✓ Loaded {len(data)} videos")

    # Check first entry
    sample = data[0]
    assert 'video_path' in sample
    assert 'duration' in sample
    assert 'annotations' in sample
    assert len(sample['annotations']) > 0

    print(f"✓ Sample data structure valid")
    print(f"  Video: {sample['video_path']}")
    print(f"  Duration: {sample['duration']:.1f}s")
    print(f"  Annotations: {len(sample['annotations'])}")

    return data


def test_dataset_creation(data):
    """Test PyTorch dataset creation"""
    print("\n" + "="*60)
    print("TEST 2: Dataset Creation")
    print("="*60)

    # Use only first video
    test_data = data[:1]

    dataset = DJHighlightDataset(
        test_data,
        segment_duration=180,
        segment_overlap=60,
        cache_features=False
    )

    print(f"✓ Created dataset with {len(dataset)} segments")

    # Try to load first sample
    print("\nLoading first sample (this may take a minute)...")
    try:
        sample = dataset[0]

        assert 'video' in sample
        assert 'audio' in sample
        assert 'targets' in sample

        print(f"✓ Sample loaded successfully")
        print(f"  Video: {sample['video'].shape}")
        print(f"  Audio: {sample['audio'].shape}")
        print(f"  Highlights: {sample['targets']['num_highlights']}")

        return sample
    except Exception as e:
        print(f"✗ Failed to load sample: {e}")
        return None


def test_model_forward(sample):
    """Test model forward pass"""
    print("\n" + "="*60)
    print("TEST 3: Model Forward Pass")
    print("="*60)

    # Create model
    model = DJHighlightModel(
        video_dim=768,
        audio_dim=128,
        fusion_dim=512,
        num_queries=10,
        use_video_encoder=True
    )

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    print(f"Model device: {device}")

    # Add batch dimension
    video = sample['video'].unsqueeze(0).to(device)
    audio = sample['audio'].unsqueeze(0).to(device)

    print(f"Input shapes:")
    print(f"  Video: {video.shape}")
    print(f"  Audio: {audio.shape}")

    # Forward pass
    try:
        with torch.no_grad():
            predictions = model(video, audio)

        print(f"\n✓ Forward pass successful")
        print(f"  Centers: {predictions['centers'].shape}")
        print(f"  Widths: {predictions['widths'].shape}")
        print(f"  Confidences: {predictions['confidences'].shape}")

        # Test loss computation
        targets = [sample['targets']]
        loss, loss_dict = compute_detection_loss(predictions, targets)

        print(f"\n✓ Loss computation successful")
        print(f"  Total loss: {loss.item():.4f}")
        for key, value in loss_dict.items():
            if key != 'total':
                print(f"  {key}: {value:.4f}")

        # Test evaluation
        batch_metrics = evaluate_batch(predictions, targets)

        print(f"\n✓ Evaluation successful")
        for key, value in batch_metrics.items():
            print(f"  {key}: {value:.4f}")

        return True

    except Exception as e:
        print(f"\n✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_backward_pass(sample):
    """Test backward pass and gradient flow"""
    print("\n" + "="*60)
    print("TEST 4: Backward Pass")
    print("="*60)

    model = DJHighlightModel(
        video_dim=768,
        audio_dim=128,
        fusion_dim=512,
        num_queries=10,
        use_video_encoder=True
    )

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.train()

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Prepare batch
    video = sample['video'].unsqueeze(0).to(device)
    audio = sample['audio'].unsqueeze(0).to(device)
    targets = [sample['targets']]

    try:
        # Forward pass
        predictions = model(video, audio)
        loss, loss_dict = compute_detection_loss(predictions, targets)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Check gradients
        has_gradients = False
        max_grad = 0.0

        for name, param in model.named_parameters():
            if param.grad is not None:
                has_gradients = True
                grad_norm = param.grad.norm().item()
                max_grad = max(max_grad, grad_norm)

        assert has_gradients, "No gradients computed"

        print(f"✓ Backward pass successful")
        print(f"  Max gradient norm: {max_grad:.6f}")

        # Optimizer step
        optimizer.step()

        print(f"✓ Optimizer step successful")

        return True

    except Exception as e:
        print(f"\n✗ Backward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gpu_memory():
    """Test GPU memory usage"""
    print("\n" + "="*60)
    print("TEST 5: GPU Memory")
    print("="*60)

    if not torch.cuda.is_available():
        print("CUDA not available, skipping GPU test")
        return True

    # Get GPU info
    device_name = torch.cuda.get_device_name(0)
    total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    cached = torch.cuda.memory_reserved(0) / 1024**3

    print(f"Device: {device_name}")
    print(f"Total memory: {total_memory:.2f} GB")
    print(f"Allocated: {allocated:.2f} GB")
    print(f"Cached: {cached:.2f} GB")

    # Test BF16 support
    try:
        bf16_supported = torch.cuda.is_bf16_supported()
        print(f"\nBF16 supported: {bf16_supported}")

        if bf16_supported:
            print("✓ BF16 mixed precision available")
        else:
            print("⚠ BF16 not supported on this GPU")

    except:
        print("⚠ Could not check BF16 support")

    return True


def main():
    """Run all tests"""
    print("\n" + "="*70)
    print(" "*15 + "DJ HIGHLIGHT EXTRACTOR - PIPELINE TEST")
    print("="*70)

    success = True

    try:
        # Test 1: Data loading
        data = test_data_loading()
        if len(data) == 0:
            print("\n✗ No data available, cannot continue tests")
            return False

        # Test 2: Dataset creation
        sample = test_dataset_creation(data)
        if sample is None:
            print("\n⚠ Dataset loading failed, skipping model tests")
            print("  This is expected if video files are not accessible")
            return False

        # Test 3: Model forward pass
        forward_ok = test_model_forward(sample)
        if not forward_ok:
            success = False

        # Test 4: Backward pass
        backward_ok = test_backward_pass(sample)
        if not backward_ok:
            success = False

        # Test 5: GPU memory
        gpu_ok = test_gpu_memory()
        if not gpu_ok:
            success = False

    except Exception as e:
        print(f"\n✗ Test suite failed with error: {e}")
        import traceback
        traceback.print_exc()
        success = False

    # Summary
    print("\n" + "="*70)
    if success:
        print(" "*20 + "✓ ALL TESTS PASSED")
    else:
        print(" "*20 + "✗ SOME TESTS FAILED")
    print("="*70 + "\n")

    return success


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
