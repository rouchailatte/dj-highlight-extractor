"""
Django data loader for DJ highlight extraction
Loads data from byyb Django database with deduplication and validation
"""

import os
import sys
import django
import subprocess
import json
from typing import List, Dict, Tuple

# Setup Django
sys.path.append('/home/yb/Documents/byyb')
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'byyb.settings.base')
django.setup()

from booking.models import ProcessedVideo, HighlightSnippet, Performance


def deduplicate_highlights(highlights):
    """
    Remove duplicate (start_time, end_time) pairs

    Args:
        highlights: QuerySet or list of HighlightSnippet objects

    Returns:
        list: Unique highlights
    """
    seen = set()
    unique = []
    duplicates = []

    for hl in highlights:
        key = (hl.start_time, hl.end_time)
        if key not in seen:
            seen.add(key)
            unique.append(hl)
        else:
            duplicates.append((hl.performance_id, hl.start_time, hl.end_time))

    if duplicates:
        print(f"WARNING: Removed {len(duplicates)} duplicate highlights")
        for perf_id, start, end in duplicates[:10]:
            print(f"  - Performance {perf_id}: [{start}, {end}]")

    return unique


def get_video_duration(video_path):
    """
    Get video duration using ffprobe

    Args:
        video_path: Path to video file

    Returns:
        float: Duration in seconds
    """
    cmd = [
        'ffprobe', '-v', 'quiet', '-print_format', 'json',
        '-show_format', video_path
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        data = json.loads(result.stdout)
        return float(data['format']['duration'])
    except Exception as e:
        print(f"ERROR getting duration for {video_path}: {e}")
        return None


def verify_video_specs(video_path):
    """
    Verify video meets expected specifications (50 FPS, 48kHz audio)

    Args:
        video_path: Path to video file

    Returns:
        dict: Video specs or None if invalid
    """
    cmd = [
        'ffprobe', '-v', 'quiet', '-print_format', 'json',
        '-show_streams', video_path
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        data = json.loads(result.stdout)

        video_stream = None
        audio_stream = None

        for stream in data.get('streams', []):
            if stream['codec_type'] == 'video' and not video_stream:
                video_stream = stream
            elif stream['codec_type'] == 'audio' and not audio_stream:
                audio_stream = stream

        if not video_stream or not audio_stream:
            return None

        # Parse frame rate (can be fraction like "50/1")
        fps_str = video_stream.get('r_frame_rate', '0/1')
        fps_num, fps_den = map(int, fps_str.split('/'))
        fps = fps_num / fps_den if fps_den > 0 else 0

        specs = {
            'fps': fps,
            'width': video_stream.get('width'),
            'height': video_stream.get('height'),
            'audio_sample_rate': int(audio_stream.get('sample_rate', 0)),
            'audio_channels': audio_stream.get('channels'),
            'duration': float(video_stream.get('duration', 0))
        }

        # Validate expected specs
        if not (49 <= specs['fps'] <= 51):
            print(f"WARNING: Unexpected FPS {specs['fps']} (expected ~50)")
        if not (47000 <= specs['audio_sample_rate'] <= 49000):
            print(f"WARNING: Unexpected sample rate {specs['audio_sample_rate']} (expected ~48000)")

        return specs

    except Exception as e:
        print(f"ERROR verifying specs for {video_path}: {e}")
        return None


def load_training_data(
    min_highlights: int = 1,
    max_highlights: int = 10,
    verify_files: bool = True,
    verify_specs: bool = False  # Slow, set to True for thorough validation
) -> List[Dict]:
    """
    Load all performances with valid videos and highlights

    Args:
        min_highlights: Minimum number of highlights per video
        max_highlights: Maximum number of highlights per video
        verify_files: Check if video files exist
        verify_specs: Verify video technical specs (slow)

    Returns:
        list: Dataset with structure:
            [
                {
                    'video_path': str,
                    'duration': float,
                    'performance_id': int,
                    'event_name': str,
                    'annotations': [
                        {'start': int, 'end': int, 'duration': int, 'saliency': float},
                        ...
                    ],
                    'specs': dict (if verify_specs=True)
                },
                ...
            ]
    """
    print("\n" + "="*60)
    print("LOADING DJ HIGHLIGHT TRAINING DATA")
    print("="*60)

    # Query performances with videos and highlights
    performances = Performance.objects.filter(
        processed_video__mp4_file_url__isnull=False,
        snippets__isnull=False
    ).distinct().prefetch_related('snippets', 'processed_video')

    print(f"Found {performances.count()} performances with videos and highlights")

    dataset = []
    missing_files = []
    invalid_annotations = []
    spec_warnings = []

    for perf in performances:
        video = perf.processed_video
        video_path = video.mp4_file_url.replace('file://', '')

        # Verify file exists
        if verify_files and not os.path.exists(video_path):
            missing_files.append(video_path)
            continue

        # Get highlights
        highlights = list(perf.snippets.all())

        # Deduplicate
        unique_highlights = deduplicate_highlights(highlights)

        # Filter by count
        if not (min_highlights <= len(unique_highlights) <= max_highlights):
            continue

        # Validate annotations
        valid_annotations = []
        for hl in unique_highlights:
            # Check integer types
            if not isinstance(hl.start_time, int):
                print(f"WARNING: start_time not int for Performance {perf.id}: {type(hl.start_time)}")
                continue
            if not isinstance(hl.end_time, int):
                print(f"WARNING: end_time not int for Performance {perf.id}: {type(hl.end_time)}")
                continue

            # Check valid range
            if hl.start_time >= hl.end_time:
                invalid_annotations.append((perf.id, hl.start_time, hl.end_time))
                continue

            duration = hl.end_time - hl.start_time
            if duration < 10 or duration > 90:  # Reasonable range
                invalid_annotations.append((perf.id, hl.start_time, hl.end_time, duration))
                continue

            valid_annotations.append({
                'start': int(hl.start_time),
                'end': int(hl.end_time),
                'duration': duration,
                'saliency': 1.0,  # High confidence (human-labeled)
                'label_source': 'human'
            })

        if len(valid_annotations) == 0:
            continue

        # Get video duration
        duration = video.duration if video.duration else get_video_duration(video_path)
        if duration is None:
            continue

        # Extract event name from path
        event_name = "unknown"
        if "/events/" in video_path:
            try:
                event_name = video_path.split('/events/')[1].split('/')[0]
            except:
                pass

        # Build dataset entry
        entry = {
            'video_path': video_path,
            'duration': duration,
            'performance_id': perf.id,
            'event_name': event_name,
            'annotations': valid_annotations
        }

        # Verify technical specs if requested
        if verify_specs and verify_files:
            specs = verify_video_specs(video_path)
            if specs:
                entry['specs'] = specs
                # Check for spec warnings
                if not (49 <= specs['fps'] <= 51) or not (47000 <= specs['audio_sample_rate'] <= 49000):
                    spec_warnings.append((perf.id, specs))
            else:
                continue  # Skip if can't verify specs

        dataset.append(entry)

    # Report statistics
    print("\n" + "="*60)
    print("DATA LOADING REPORT")
    print("="*60)
    print(f"Total videos loaded: {len(dataset)}")
    print(f"Total annotations: {sum(len(d['annotations']) for d in dataset)}")
    print(f"Annotations per video: {sum(len(d['annotations']) for d in dataset) / len(dataset):.2f}")

    if missing_files:
        print(f"\nMissing files: {len(missing_files)}")
        for path in missing_files[:5]:
            print(f"  - {path}")
        if len(missing_files) > 5:
            print(f"  ... and {len(missing_files) - 5} more")

    if invalid_annotations:
        print(f"\nInvalid annotations: {len(invalid_annotations)}")
        for item in invalid_annotations[:5]:
            if len(item) == 3:
                perf_id, start, end = item
                print(f"  - Performance {perf_id}: [{start}, {end}]")
            else:
                perf_id, start, end, dur = item
                print(f"  - Performance {perf_id}: [{start}, {end}] duration={dur}s")
        if len(invalid_annotations) > 5:
            print(f"  ... and {len(invalid_annotations) - 5} more")

    if spec_warnings:
        print(f"\nSpec warnings: {len(spec_warnings)}")
        for perf_id, specs in spec_warnings[:5]:
            print(f"  - Performance {perf_id}: FPS={specs['fps']:.1f}, SR={specs['audio_sample_rate']}Hz")

    # Duration statistics
    durations = [d['duration'] for d in dataset]
    if durations:
        print(f"\nVideo duration stats:")
        print(f"  Mean: {sum(durations)/len(durations)/60:.1f} minutes")
        print(f"  Min: {min(durations)/60:.1f} minutes")
        print(f"  Max: {max(durations)/60:.1f} minutes")

    # Annotation duration statistics
    ann_durations = [ann['duration'] for d in dataset for ann in d['annotations']]
    if ann_durations:
        print(f"\nAnnotation duration stats:")
        print(f"  Mean: {sum(ann_durations)/len(ann_durations):.1f} seconds")
        print(f"  60s annotations: {sum(1 for d in ann_durations if d == 60)} ({100*sum(1 for d in ann_durations if d == 60)/len(ann_durations):.1f}%)")

    return dataset


def create_splits(
    dataset: List[Dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Create train/val/test splits stratified by event

    This prevents data leakage where performances from the same event
    appear in both training and validation sets.

    Args:
        dataset: List of dataset entries from load_training_data()
        train_ratio: Fraction for training (default 0.7)
        val_ratio: Fraction for validation (default 0.15)
        test_ratio: Fraction for test (default 0.15)
        seed: Random seed for reproducibility

    Returns:
        tuple: (train_data, val_data, test_data)
    """
    import random
    random.seed(seed)

    # Group by event
    event_groups = {}
    for item in dataset:
        event = item['event_name']
        if event not in event_groups:
            event_groups[event] = []
        event_groups[event].append(item)

    print(f"\nFound {len(event_groups)} unique events")

    # Shuffle events
    events = list(event_groups.keys())
    random.shuffle(events)

    # Split events
    num_events = len(events)
    train_end = int(num_events * train_ratio)
    val_end = train_end + int(num_events * val_ratio)

    train_events = events[:train_end]
    val_events = events[train_end:val_end]
    test_events = events[val_end:]

    # Collect samples
    train_data = []
    val_data = []
    test_data = []

    for event in train_events:
        train_data.extend(event_groups[event])
    for event in val_events:
        val_data.extend(event_groups[event])
    for event in test_events:
        test_data.extend(event_groups[event])

    print("\n" + "="*60)
    print("DATA SPLIT STATISTICS")
    print("="*60)
    print(f"Train: {len(train_data)} videos ({len(train_events)} events), {sum(len(d['annotations']) for d in train_data)} annotations")
    print(f"Val:   {len(val_data)} videos ({len(val_events)} events), {sum(len(d['annotations']) for d in val_data)} annotations")
    print(f"Test:  {len(test_data)} videos ({len(test_events)} events), {sum(len(d['annotations']) for d in test_data)} annotations")

    return train_data, val_data, test_data


if __name__ == '__main__':
    # Test data loading
    print("Testing Django data loader...")

    data = load_training_data(verify_files=False, verify_specs=False)

    if len(data) > 0:
        print(f"\n✓ Successfully loaded {len(data)} videos")
        print(f"\nExample entry:")
        print(f"  Video: {data[0]['video_path']}")
        print(f"  Duration: {data[0]['duration']:.1f}s")
        print(f"  Annotations: {len(data[0]['annotations'])}")
        for i, ann in enumerate(data[0]['annotations']):
            print(f"    {i+1}. {ann['start']}s - {ann['end']}s ({ann['duration']}s)")

        # Test splits
        train, val, test = create_splits(data)
        print(f"\n✓ Successfully created splits")
    else:
        print("\n✗ No data loaded")
