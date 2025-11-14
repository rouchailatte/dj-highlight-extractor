"""
PyTorch Dataset for DJ highlight extraction
Implements sliding window segments with multimodal features
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Dict, Optional
import os

from .video_features import extract_segment_features, normalize_frames
from .audio_features import extract_full_audio_features


class DJHighlightDataset(Dataset):
    """PyTorch dataset for DJ highlight extraction"""

    def __init__(
        self,
        data_list: List[Dict],
        segment_duration: int = 180,
        segment_overlap: int = 60,
        target_video_fps: float = 2.0,
        target_audio_fps: float = 1.0,
        video_size: tuple = (224, 224),
        audio_dim: int = 128,
        augment: bool = False,
        cache_features: bool = False,
        cache_dir: Optional[str] = None,
        center_crop_video: bool = True
    ):
        """
        Args:
            data_list: List of dicts from django_loader.load_training_data()
            segment_duration: Segment length in seconds (default 180 = 3 min)
            segment_overlap: Overlap between segments (default 60 = 1 min)
            target_video_fps: Target FPS for video features (default 2)
            target_audio_fps: Target FPS for audio features (default 1)
            video_size: Resize video frames to (width, height)
            audio_dim: Audio feature dimensionality
            augment: Enable data augmentation
            cache_features: Cache extracted features to disk
            cache_dir: Directory for cached features
        """
        self.data_list = data_list
        self.segment_duration = segment_duration
        self.segment_overlap = segment_overlap
        self.target_video_fps = target_video_fps
        self.target_audio_fps = target_audio_fps
        self.video_size = video_size
        self.audio_dim = audio_dim
        self.augment = augment
        self.cache_features = cache_features
        self.cache_dir = cache_dir
        self.center_crop = center_crop_video

        if cache_features and cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        # Create segment index
        self.segments = self._create_segments()

        print(f"Dataset initialized: {len(self.segments)} segments from {len(data_list)} videos")

    def _create_segments(self) -> List[Dict]:
        """
        Create sliding window segments from full videos

        Returns:
            list: Segment metadata
        """
        segments = []
        stride = self.segment_duration - self.segment_overlap

        for item in self.data_list:
            duration = item['duration']
            video_path = item['video_path']

            # Calculate number of segments
            num_segments = max(1, int((duration - self.segment_duration) / stride) + 1)

            for i in range(num_segments):
                start_time = i * stride
                end_time = min(start_time + self.segment_duration, duration)

                # Adjust last segment to exactly segment_duration if possible
                if end_time - start_time < self.segment_duration and i > 0:
                    start_time = max(0, end_time - self.segment_duration)

                segment_duration = end_time - start_time

                # Find annotations within this segment
                segment_annotations = []
                for ann in item['annotations']:
                    # Check if annotation overlaps with segment
                    ann_start = ann['start']
                    ann_end = ann['end']

                    if not (ann_end <= start_time or ann_start >= end_time):
                        # Adjust annotation times relative to segment start
                        rel_start = max(0, ann_start - start_time)
                        rel_end = min(segment_duration, ann_end - start_time)

                        # Only include if substantial overlap (>50% of annotation)
                        overlap_duration = rel_end - rel_start
                        original_duration = ann_end - ann_start
                        if overlap_duration / original_duration >= 0.5:
                            segment_annotations.append({
                                'start': rel_start,
                                'end': rel_end,
                                'duration': overlap_duration,
                                'saliency': ann['saliency'],
                                'original_start': ann_start,
                                'original_end': ann_end
                            })

                segments.append({
                    'video_path': video_path,
                    'segment_start': start_time,
                    'segment_end': end_time,
                    'segment_duration': segment_duration,
                    'annotations': segment_annotations,
                    'performance_id': item['performance_id'],
                    'event_name': item.get('event_name', 'unknown')
                })

        return segments

    def __len__(self) -> int:
        return len(self.segments)

    def _get_cache_path(self, idx: int, feature_type: str) -> Optional[str]:
        """Get path for cached features"""
        if not self.cache_features or not self.cache_dir:
            return None

        segment = self.segments[idx]
        perf_id = segment['performance_id']
        start = int(segment['segment_start'])

        cache_file = f"{perf_id}_{start}_{feature_type}.npy"
        return os.path.join(self.cache_dir, cache_file)

    def _load_video_features(self, segment: Dict) -> np.ndarray:
        """
        Load video features for a segment

        Returns:
            np.ndarray: [T, H, W, C] normalized frames
        """
        video_path = segment['video_path']
        start_sec = segment['segment_start']
        duration = segment['segment_duration']

        try:
            frames = extract_segment_features(
                video_path,
                segment_start=start_sec,
                segment_duration=duration,
                target_fps=self.target_video_fps,
                resize=self.video_size,
                method='ffmpeg',
                center_crop=self.center_crop
            )

            # Normalize to [0, 1]
            frames_norm = normalize_frames(frames)

            # Pad if needed (to exactly segment_duration * target_fps frames)
            expected_frames = int(self.segment_duration * self.target_video_fps)
            actual_frames = frames_norm.shape[0]

            # Check if frames are empty
            if actual_frames == 0:
                print(f"WARNING: Empty video frames for {video_path}, returning zeros")
                return np.zeros((expected_frames, *self.video_size, 3), dtype=np.float32)

            if actual_frames < expected_frames:
                # Pad with last frame
                padding = np.repeat(
                    frames_norm[-1:],
                    expected_frames - actual_frames,
                    axis=0
                )
                frames_norm = np.concatenate([frames_norm, padding], axis=0)
            elif actual_frames > expected_frames:
                # Truncate
                frames_norm = frames_norm[:expected_frames]

            return frames_norm

        except Exception as e:
            print(f"ERROR loading video features for {video_path}: {e}")
            # Return zero features as fallback
            expected_frames = int(self.segment_duration * self.target_video_fps)
            return np.zeros((expected_frames, *self.video_size, 3), dtype=np.float32)

    def _load_audio_features(self, segment: Dict) -> np.ndarray:
        """
        Load audio features for a segment

        Returns:
            np.ndarray: [T, D] audio features
        """
        video_path = segment['video_path']
        start_sec = segment['segment_start']
        duration = segment['segment_duration']

        try:
            features = extract_full_audio_features(
                video_path,
                start_sec=start_sec,
                duration_sec=duration,
                target_fps=self.target_audio_fps,
                feature_dim=self.audio_dim
            )

            # Pad if needed
            expected_frames = int(self.segment_duration * self.target_audio_fps)
            actual_frames = features.shape[0]

            if actual_frames < expected_frames:
                padding = np.zeros((expected_frames - actual_frames, self.audio_dim))
                features = np.concatenate([features, padding], axis=0)
            elif actual_frames > expected_frames:
                features = features[:expected_frames]

            return features

        except Exception as e:
            print(f"ERROR loading audio features for {video_path}: {e}")
            # Return zero features as fallback
            expected_frames = int(self.segment_duration * self.target_audio_fps)
            return np.zeros((expected_frames, self.audio_dim), dtype=np.float32)

    def _create_targets(self, annotations: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Create target tensors for training

        Args:
            annotations: List of annotation dicts

        Returns:
            dict: Target tensors
        """
        if len(annotations) == 0:
            # No highlights in this segment (negative sample)
            return {
                'centers': torch.zeros(0, dtype=torch.float32),
                'widths': torch.zeros(0, dtype=torch.float32),
                'labels': torch.zeros(0, dtype=torch.float32),
                'num_highlights': 0
            }

        centers = []
        widths = []
        labels = []

        for ann in annotations:
            center = (ann['start'] + ann['end']) / 2.0
            width = ann['end'] - ann['start']

            centers.append(center)
            widths.append(width)
            labels.append(ann['saliency'])

        return {
            'centers': torch.tensor(centers, dtype=torch.float32),
            'widths': torch.tensor(widths, dtype=torch.float32),
            'labels': torch.tensor(labels, dtype=torch.float32),
            'num_highlights': len(annotations)
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a training sample

        Returns:
            dict: {
                'video': Tensor [T_v, H, W, C],
                'audio': Tensor [T_a, D],
                'targets': dict with centers, widths, labels,
                'metadata': dict with segment info
            }
        """
        segment = self.segments[idx]

        # Try loading from cache
        video_cache = self._get_cache_path(idx, 'video')
        audio_cache = self._get_cache_path(idx, 'audio')

        # Expected shapes
        expected_video_frames = int(self.segment_duration * self.target_video_fps)
        expected_audio_frames = int(self.segment_duration * self.target_audio_fps)

        if video_cache and os.path.exists(video_cache):
            video_feats = np.load(video_cache)
            # Validate shape - re-extract if invalid
            if video_feats.shape[0] != expected_video_frames:
                print(f"WARNING: Cached video has wrong shape {video_feats.shape}, re-extracting...")
                video_feats = self._load_video_features(segment)
                np.save(video_cache, video_feats)
        else:
            video_feats = self._load_video_features(segment)
            if video_cache:
                np.save(video_cache, video_feats)

        if audio_cache and os.path.exists(audio_cache):
            audio_feats = np.load(audio_cache)
            # Validate shape - re-extract if invalid
            if audio_feats.shape[0] != expected_audio_frames:
                print(f"WARNING: Cached audio has wrong shape {audio_feats.shape}, re-extracting...")
                audio_feats = self._load_audio_features(segment)
                np.save(audio_cache, audio_feats)
        else:
            audio_feats = self._load_audio_features(segment)
            if audio_cache:
                np.save(audio_cache, audio_feats)

        # Convert to tensors
        video_tensor = torch.from_numpy(video_feats).float()
        audio_tensor = torch.from_numpy(audio_feats).float()

        # Create targets
        targets = self._create_targets(segment['annotations'])

        # Add metadata
        metadata = {
            'performance_id': segment['performance_id'],
            'segment_start': segment['segment_start'],
            'segment_duration': segment['segment_duration'],
            'event_name': segment['event_name']
        }

        return {
            'video': video_tensor,
            'audio': audio_tensor,
            'targets': targets,
            'metadata': metadata
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """
    Custom collate function for batching

    Args:
        batch: List of samples from __getitem__

    Returns:
        dict: Batched data
    """
    # Stack video and audio features
    videos = torch.stack([item['video'] for item in batch])
    audios = torch.stack([item['audio'] for item in batch])

    # Targets need special handling (variable length)
    targets = []
    for item in batch:
        targets.append(item['targets'])

    # Metadata
    metadata = [item['metadata'] for item in batch]

    return {
        'video': videos,
        'audio': audios,
        'targets': targets,
        'metadata': metadata
    }


if __name__ == '__main__':
    print("Testing DJ Highlight Dataset...")

    # Load sample data
    import sys
    sys.path.append('/home/yb/Documents/highlight_trainer')

    from data.django_loader import load_training_data, create_splits

    print("\nLoading data...")
    data = load_training_data(verify_files=False)

    if len(data) == 0:
        print("No data loaded, exiting")
        sys.exit(1)

    # Use only first video for testing
    test_data = data[:1]

    print(f"\nCreating dataset with {len(test_data)} videos...")
    dataset = DJHighlightDataset(
        test_data,
        segment_duration=180,
        segment_overlap=60,
        cache_features=False
    )

    print(f"Dataset size: {len(dataset)} segments")

    # Test loading first sample
    print("\nLoading first sample...")
    sample = dataset[0]

    print(f"\n✓ Sample loaded successfully:")
    print(f"  Video shape: {sample['video'].shape}")
    print(f"  Audio shape: {sample['audio'].shape}")
    print(f"  Num highlights: {sample['targets']['num_highlights']}")
    if sample['targets']['num_highlights'] > 0:
        print(f"  Centers: {sample['targets']['centers']}")
        print(f"  Widths: {sample['targets']['widths']}")

    # Test dataloader
    print("\nTesting DataLoader...")
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    batch = next(iter(loader))
    print(f"\n✓ Batch loaded successfully:")
    print(f"  Video batch shape: {batch['video'].shape}")
    print(f"  Audio batch shape: {batch['audio'].shape}")
    print(f"  Batch size: {len(batch['targets'])}")
