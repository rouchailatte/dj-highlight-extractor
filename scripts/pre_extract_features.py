"""
Pre-extract and cache all features to identify problematic videos
"""
import sys
sys.path.insert(0, '/home/yb/Documents/highlight_trainer')

import os
os.chdir('/home/yb/Documents/highlight_trainer')

from data.django_loader import load_training_data
from data.dataset import DJHighlightDataset
import traceback

# Load data
print("Loading data...")
data = load_training_data(verify_files=False, verify_specs=False)
print(f"Loaded {len(data)} videos")

# Create dataset with caching
print("\nCreating dataset...")
dataset = DJHighlightDataset(
    data_list=data,
    segment_duration=180,
    segment_overlap=60,
    augment=False,  # No augmentation for pre-extraction
    cache_features=True,
    cache_dir='cache/train'
)

print(f"\nDataset has {len(dataset)} segments")
print("\nStarting feature extraction...")
print("This will take a while...")

# Extract features one by one
failed_videos = []
for idx in range(len(dataset)):
    try:
        if idx % 100 == 0:
            print(f"Progress: {idx}/{len(dataset)} ({100*idx/len(dataset):.1f}%)")

        # Try to load this segment
        _ = dataset[idx]

    except Exception as e:
        video_path = dataset.segments[idx]['video_path']
        print(f"\nERROR at segment {idx} (video: {os.path.basename(video_path)}):")
        print(f"  {type(e).__name__}: {str(e)}")
        failed_videos.append((idx, video_path, str(e)))
        traceback.print_exc()

print("\n" + "="*60)
print("FEATURE EXTRACTION COMPLETE")
print("="*60)
print(f"Successful: {len(dataset) - len(failed_videos)}/{len(dataset)}")
print(f"Failed: {len(failed_videos)}/{len(dataset)}")

if failed_videos:
    print("\nFailed videos:")
    for idx, path, error in failed_videos:
        print(f"  {idx}: {os.path.basename(path)}")
        print(f"     {error}")
