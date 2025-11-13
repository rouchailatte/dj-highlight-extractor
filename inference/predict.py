"""
Production Inference API for DJ Highlight Extraction
"""

import torch
import numpy as np
import os
import sys
from typing import List, Dict, Optional

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.full_model import DJHighlightModel
from data.video_features import extract_segment_features, normalize_frames
from data.audio_features import extract_full_audio_features


class HighlightExtractor:
    """
    Production inference API for DJ highlight extraction

    Args:
        checkpoint_path: Path to trained model checkpoint (.pth)
        device: 'cuda' or 'cpu'
        video_dim: Video feature dimension
        audio_dim: Audio feature dimension
        fusion_dim: Fusion dimension
        num_queries: Number of detection queries
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str = 'cuda',
        video_dim: int = 768,
        audio_dim: int = 128,
        fusion_dim: int = 512,
        num_queries: int = 10
    ):
        self.device = device if torch.cuda.is_available() and device == 'cuda' else 'cpu'

        # Load model
        self.model = self._load_model(
            checkpoint_path,
            video_dim=video_dim,
            audio_dim=audio_dim,
            fusion_dim=fusion_dim,
            num_queries=num_queries
        )
        self.model.eval()

        print(f"✓ Model loaded on {self.device}")

    def _load_model(
        self,
        checkpoint_path: str,
        video_dim: int,
        audio_dim: int,
        fusion_dim: int,
        num_queries: int
    ) -> torch.nn.Module:
        """Load trained model from checkpoint"""

        # Create model
        model = DJHighlightModel(
            video_dim=video_dim,
            audio_dim=audio_dim,
            fusion_dim=fusion_dim,
            num_queries=num_queries,
            use_video_encoder=True
        )

        # Load checkpoint
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)

            print(f"✓ Loaded checkpoint: {checkpoint_path}")
        else:
            print(f"WARNING: Checkpoint not found: {checkpoint_path}")
            print("  Using randomly initialized model")

        model.to(self.device)

        return model

    def extract_features(
        self,
        video_path: str,
        start_sec: float = 0,
        duration_sec: Optional[float] = None,
        target_video_fps: float = 2.0,
        target_audio_fps: float = 1.0
    ) -> tuple:
        """
        Extract video and audio features from a video file

        Args:
            video_path: Path to video file
            start_sec: Start time in seconds
            duration_sec: Duration in seconds (None for full video)
            target_video_fps: Target FPS for video
            target_audio_fps: Target FPS for audio

        Returns:
            tuple: (video_features, audio_features)
        """
        # Extract video frames
        video_frames = extract_segment_features(
            video_path,
            segment_start=start_sec,
            segment_duration=duration_sec if duration_sec else 3600,  # Max 1 hour
            target_fps=target_video_fps,
            resize=(224, 224),
            method='ffmpeg'
        )

        # Normalize frames
        video_frames_norm = normalize_frames(video_frames)

        # Extract audio features
        audio_features = extract_full_audio_features(
            video_path,
            start_sec=start_sec,
            duration_sec=duration_sec,
            target_fps=target_audio_fps,
            feature_dim=128
        )

        return video_frames_norm, audio_features

    @torch.no_grad()
    def predict_highlights(
        self,
        video_path: str,
        top_n: int = 6,
        confidence_threshold: float = 0.3,
        nms_iou_threshold: float = 0.4,
        segment_duration: int = 180,
        segment_overlap: int = 60
    ) -> List[Dict]:
        """
        Predict highlight moments in a DJ performance video

        Args:
            video_path: Path to input video file (local path or file:// URL)
            top_n: Number of highlights to return (2-6)
            confidence_threshold: Minimum saliency score (0-1)
            nms_iou_threshold: IoU threshold for NMS
            segment_duration: Segment duration for processing
            segment_overlap: Overlap between segments

        Returns:
            list[dict]: Predicted highlights sorted by confidence (descending)
                [
                    {
                        'start_time': int,      # Start time in seconds
                        'end_time': int,        # End time in seconds
                        'confidence': float,    # Saliency score [0-1]
                        'rank': int             # 1 = highest confidence
                    },
                    ...
                ]
        """
        # Strip file:// prefix if present
        if video_path.startswith('file://'):
            video_path = video_path[7:]

        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        # Get video duration (simple estimate)
        import subprocess
        import json

        cmd = [
            'ffprobe', '-v', 'quiet', '-print_format', 'json',
            '-show_format', video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        data = json.loads(result.stdout)
        video_duration = float(data['format']['duration'])

        print(f"Processing video: {video_duration:.1f}s duration")

        # Process video in segments
        all_highlights = []
        stride = segment_duration - segment_overlap

        num_segments = max(1, int((video_duration - segment_duration) / stride) + 1)

        for i in range(num_segments):
            segment_start = i * stride
            segment_end = min(segment_start + segment_duration, video_duration)
            segment_dur = segment_end - segment_start

            print(f"  Segment {i+1}/{num_segments}: {segment_start:.1f}s - {segment_end:.1f}s")

            try:
                # Extract features
                video_feats, audio_feats = self.extract_features(
                    video_path,
                    start_sec=segment_start,
                    duration_sec=segment_dur
                )

                # Convert to tensors
                video_tensor = torch.from_numpy(video_feats).unsqueeze(0).to(self.device).float()
                audio_tensor = torch.from_numpy(audio_feats).unsqueeze(0).to(self.device).float()

                # Predict
                predictions = self.model(video_tensor, audio_tensor)

                # Post-process predictions
                centers = predictions['centers'][0].cpu().numpy()
                widths = predictions['widths'][0].cpu().numpy()
                confidences = torch.sigmoid(predictions['confidences'][0]).cpu().numpy()  # Apply sigmoid to logits

                # Convert to seconds (predictions are in frame units)
                fps = video_feats.shape[0] / segment_dur
                centers_sec = centers / fps
                widths_sec = widths / fps

                # Add to highlights
                for j in range(len(centers)):
                    if confidences[j] < confidence_threshold:
                        continue

                    # Calculate absolute timestamps
                    center_abs = segment_start + centers_sec[j]
                    width = widths_sec[j]

                    start_time = int(max(0, center_abs - width / 2))
                    end_time = int(min(video_duration, center_abs + width / 2))

                    if end_time <= start_time:
                        continue

                    all_highlights.append({
                        'start_time': start_time,
                        'end_time': end_time,
                        'confidence': float(confidences[j]),
                        'segment_id': i
                    })

            except Exception as e:
                print(f"  ERROR processing segment {i}: {e}")
                continue

        print(f"  Found {len(all_highlights)} raw predictions")

        # Non-Maximum Suppression
        highlights = self._non_maximum_suppression(
            all_highlights,
            iou_threshold=nms_iou_threshold
        )

        print(f"  After NMS: {len(highlights)} highlights")

        # Sort by confidence
        highlights = sorted(highlights, key=lambda x: x['confidence'], reverse=True)

        # Limit to top_n
        highlights = highlights[:top_n]

        # Assign ranks
        for i, hl in enumerate(highlights):
            hl['rank'] = i + 1

        return highlights

    def _non_maximum_suppression(
        self,
        highlights: List[Dict],
        iou_threshold: float = 0.4
    ) -> List[Dict]:
        """Remove overlapping predictions using NMS"""
        if len(highlights) == 0:
            return []

        # Sort by confidence (descending)
        highlights = sorted(highlights, key=lambda x: x['confidence'], reverse=True)

        keep = []
        while highlights:
            # Take highest confidence
            current = highlights.pop(0)
            keep.append(current)

            # Remove overlapping predictions
            highlights = [
                hl for hl in highlights
                if self._calculate_iou(current, hl) < iou_threshold
            ]

        return keep

    def _calculate_iou(self, hl1: Dict, hl2: Dict) -> float:
        """Calculate IoU between two highlights"""
        start1, end1 = hl1['start_time'], hl1['end_time']
        start2, end2 = hl2['start_time'], hl2['end_time']

        intersection = max(0, min(end1, end2) - max(start1, start2))
        union = (end1 - start1) + (end2 - start2) - intersection

        return intersection / union if union > 0 else 0.0


def main():
    """CLI interface for highlight extraction"""
    import argparse

    parser = argparse.ArgumentParser(description='DJ Highlight Extractor')
    parser.add_argument('--video', required=True, help='Path to input video')
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint')
    parser.add_argument('--top_n', type=int, default=6, help='Number of highlights to extract')
    parser.add_argument('--threshold', type=float, default=0.3, help='Confidence threshold')
    parser.add_argument('--device', default='cuda', help='Device (cuda/cpu)')

    args = parser.parse_args()

    # Create extractor
    print("Initializing extractor...")
    extractor = HighlightExtractor(args.checkpoint, device=args.device)

    # Extract highlights
    print(f"\nExtracting highlights from: {args.video}")
    highlights = extractor.predict_highlights(
        args.video,
        top_n=args.top_n,
        confidence_threshold=args.threshold
    )

    # Print results
    print("\n" + "="*60)
    print(f"EXTRACTED {len(highlights)} HIGHLIGHTS")
    print("="*60)

    for hl in highlights:
        duration = hl['end_time'] - hl['start_time']
        print(f"\nRank {hl['rank']}:")
        print(f"  Time: {hl['start_time']}s - {hl['end_time']}s ({duration}s)")
        print(f"  Confidence: {hl['confidence']:.3f}")

    # Save to file
    output_file = args.video.replace('.mp4', '_highlights.json')
    import json
    with open(output_file, 'w') as f:
        json.dump(highlights, f, indent=2)

    print(f"\n✓ Saved to: {output_file}")


if __name__ == '__main__':
    main()
