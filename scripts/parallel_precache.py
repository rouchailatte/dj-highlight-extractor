#!/usr/bin/env python
"""
Parallel pre-caching script for DJ Highlight Extractor
Uses multiprocessing to extract and cache features in parallel
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multiprocessing import Pool, Manager, cpu_count
from tqdm import tqdm
import time

from data.django_loader import load_training_data, create_splits
from data.dataset import DJHighlightDataset


def cache_segment(args):
    """Worker function to cache a single segment"""
    dataset, idx, progress_dict = args

    try:
        # Load segment (this will cache it if not already cached)
        _ = dataset[idx]

        # Update progress
        with progress_dict['lock']:
            progress_dict['completed'] += 1

        return (idx, True, None)
    except Exception as e:
        return (idx, False, str(e))


def check_cache_status(dataset):
    """Check which segments are already cached"""
    cached = []
    uncached = []

    print("Checking cache status...")
    for idx in range(len(dataset)):
        segment = dataset.segments[idx]

        # Check if both video and audio are cached
        video_cache = dataset._get_cache_path(idx, 'video')
        audio_cache = dataset._get_cache_path(idx, 'audio')

        if video_cache and audio_cache:
            if os.path.exists(video_cache) and os.path.exists(audio_cache):
                cached.append(idx)
            else:
                uncached.append(idx)
        else:
            uncached.append(idx)

    return cached, uncached


def main():
    print("=" * 60)
    print("PARALLEL PRE-CACHING FOR DJ HIGHLIGHT EXTRACTOR")
    print("=" * 60)

    # Configuration
    num_workers = 20  # Use 20 parallel workers

    print(f"\nConfiguration:")
    print(f"  Workers: {num_workers}")
    print(f"  Available CPUs: {cpu_count()}")

    # Load data
    print("\nLoading training data...")
    data = load_training_data(verify_files=False)

    if len(data) == 0:
        print("ERROR: No data loaded")
        return 1

    # Create splits
    print("Creating train/val/test splits...")
    train_data, val_data, test_data = create_splits(data)

    print(f"\nData splits:")
    print(f"  Train: {len(train_data)} videos")
    print(f"  Val: {len(val_data)} videos")

    # Create datasets with caching enabled
    print("\nInitializing datasets...")

    train_dataset = DJHighlightDataset(
        train_data,
        segment_duration=180,
        segment_overlap=60,
        target_video_fps=2.0,
        target_audio_fps=1.0,
        cache_features=True,
        cache_dir='cache/train'
    )

    val_dataset = DJHighlightDataset(
        val_data,
        segment_duration=180,
        segment_overlap=60,
        target_video_fps=2.0,
        target_audio_fps=1.0,
        cache_features=True,
        cache_dir='cache/val'
    )

    # Process train dataset
    print("\n" + "=" * 60)
    print("CACHING TRAIN DATASET")
    print("=" * 60)

    train_cached, train_uncached = check_cache_status(train_dataset)
    print(f"\nTrain dataset status:")
    print(f"  Total segments: {len(train_dataset)}")
    print(f"  Already cached: {len(train_cached)}")
    print(f"  Need to cache: {len(train_uncached)}")

    if len(train_uncached) > 0:
        # Create progress tracking
        manager = Manager()
        progress_dict = manager.dict()
        progress_dict['completed'] = 0
        progress_dict['lock'] = manager.Lock()

        # Prepare arguments for parallel processing
        args = [(train_dataset, idx, progress_dict) for idx in train_uncached]

        print(f"\nStarting parallel caching with {num_workers} workers...")
        start_time = time.time()

        # Create pool and process
        with Pool(processes=num_workers) as pool:
            results = []
            with tqdm(total=len(train_uncached), desc="Caching train", unit="segment") as pbar:
                for result in pool.imap_unordered(cache_segment, args):
                    results.append(result)
                    pbar.update(1)

        elapsed = time.time() - start_time

        # Count successes and failures
        successes = sum(1 for _, success, _ in results if success)
        failures = sum(1 for _, success, _ in results if not success)

        print(f"\nTrain caching complete:")
        print(f"  Successful: {successes}")
        print(f"  Failed: {failures}")
        print(f"  Time: {elapsed/60:.1f} minutes")
        print(f"  Speed: {successes/(elapsed/60):.1f} segments/min")
    else:
        print("\nAll train segments already cached!")

    # Process val dataset
    print("\n" + "=" * 60)
    print("CACHING VAL DATASET")
    print("=" * 60)

    val_cached, val_uncached = check_cache_status(val_dataset)
    print(f"\nVal dataset status:")
    print(f"  Total segments: {len(val_dataset)}")
    print(f"  Already cached: {len(val_cached)}")
    print(f"  Need to cache: {len(val_uncached)}")

    if len(val_uncached) > 0:
        # Create progress tracking
        manager = Manager()
        progress_dict = manager.dict()
        progress_dict['completed'] = 0
        progress_dict['lock'] = manager.Lock()

        # Prepare arguments
        args = [(val_dataset, idx, progress_dict) for idx in val_uncached]

        print(f"\nStarting parallel caching with {num_workers} workers...")
        start_time = time.time()

        # Create pool and process
        with Pool(processes=num_workers) as pool:
            results = []
            with tqdm(total=len(val_uncached), desc="Caching val", unit="segment") as pbar:
                for result in pool.imap_unordered(cache_segment, args):
                    results.append(result)
                    pbar.update(1)

        elapsed = time.time() - start_time

        # Count successes and failures
        successes = sum(1 for _, success, _ in results if success)
        failures = sum(1 for _, success, _ in results if not success)

        print(f"\nVal caching complete:")
        print(f"  Successful: {successes}")
        print(f"  Failed: {failures}")
        print(f"  Time: {elapsed/60:.1f} minutes")
        print(f"  Speed: {successes/(elapsed/60):.1f} segments/min")
    else:
        print("\nAll val segments already cached!")

    print("\n" + "=" * 60)
    print("PRE-CACHING COMPLETE!")
    print("=" * 60)
    print("\nYou can now start training with:")
    print("  python training/train.py")

    return 0


if __name__ == '__main__':
    sys.exit(main())
