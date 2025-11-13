"""
Test video and audio extraction separately to identify the crash source
"""
import sys
sys.path.insert(0, '/home/yb/Documents/highlight_trainer')

import os
os.chdir('/home/yb/Documents/highlight_trainer')

from data.django_loader import load_training_data
from data.video_features import extract_frames_opencv
from data.audio_features import extract_full_audio_features
import traceback

# Load data
print("Loading data...")
data = load_training_data(verify_files=False, verify_specs=False)
print(f"Loaded {len(data)} videos\n")

# Test first video
test_video = data[0]
video_path = test_video['video_path']
print(f"Testing video: {os.path.basename(video_path)}")
print(f"Video path: {video_path}")
print()

# Test 1: Video extraction (first 10 seconds only)
print("="*60)
print("TEST 1: Video Frame Extraction")
print("="*60)
try:
    print("Extracting video frames (0-10s)...")
    frames = extract_frames_opencv(
        video_path,
        target_fps=2.0,
        resize=(224, 224),
        start_sec=0,
        duration_sec=10
    )
    print(f"✓ Success! Extracted {frames.shape[0]} frames")
    print(f"  Shape: {frames.shape}")
except Exception as e:
    print(f"✗ FAILED: {type(e).__name__}: {str(e)}")
    traceback.print_exc()

print()

# Test 2: Audio extraction (first 10 seconds only)
print("="*60)
print("TEST 2: Audio Feature Extraction")
print("="*60)
try:
    print("Extracting audio features (0-10s)...")
    audio_features = extract_full_audio_features(
        video_path,
        start_sec=0,
        duration_sec=10,
        target_fps=1.0,
        feature_dim=128
    )
    print(f"✓ Success! Extracted {audio_features.shape[0]} frames")
    print(f"  Shape: {audio_features.shape}")
except Exception as e:
    print(f"✗ FAILED: {type(e).__name__}: {str(e)}")
    traceback.print_exc()

print()
print("="*60)
print("BASIC EXTRACTION TESTS COMPLETE")
print("="*60)
