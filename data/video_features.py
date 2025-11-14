"""
Video feature extraction for DJ highlight detection
Extracts visual features at 2 FPS from 50 FPS source videos
"""

import cv2
import numpy as np
from typing import Optional, List
import subprocess
import tempfile
import os


def extract_frames_opencv(
    video_path: str,
    target_fps: float = 2.0,
    resize: Optional[tuple] = (224, 224),
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    center_crop: bool = True
) -> np.ndarray:
    """
    Extract video frames using OpenCV

    Args:
        video_path: Path to video file
        target_fps: Target frame rate (default 2 FPS)
        resize: Resize frames to (width, height), None to keep original
        start_sec: Start time in seconds (None for beginning)
        end_sec: End time in seconds (None for full video)

    Returns:
        np.ndarray: Frames with shape [T, H, W, C]
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Verify expected FPS (should be ~50)
    if not (45 <= source_fps <= 55):
        print(f"WARNING: Unexpected source FPS {source_fps:.2f} (expected ~50)")

    # Calculate frame skip
    frame_skip = int(source_fps / target_fps)

    # Calculate frame range
    start_frame = 0
    end_frame = total_frames

    if start_sec is not None:
        start_frame = int(start_sec * source_fps)
    if end_sec is not None:
        end_frame = int(end_sec * source_fps)

    # Seek to start frame
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames = []
    current_frame = start_frame

    while current_frame < end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        # Extract every Nth frame
        if (current_frame - start_frame) % frame_skip == 0:
            # Resize if requested
            if center_crop:
                h, w = frame.shape[:2]
                side = min(h, w)
                x = (w - side) // 2
                y = (h - side) // 2
                frame = frame[y:y+side, x:x+side]
            if resize is not None:
                frame = cv2.resize(frame, resize)

            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)

        current_frame += 1

    cap.release()

    if len(frames) == 0:
        raise ValueError(f"No frames extracted from {video_path}")

    return np.array(frames)


def extract_frames_ffmpeg(
    video_path: str,
    target_fps: float = 2.0,
    resize: Optional[tuple] = (224, 224),
    start_sec: Optional[float] = None,
    duration_sec: Optional[float] = None,
    center_crop: bool = True
) -> np.ndarray:
    """
    Extract video frames using ffmpeg (faster than OpenCV)

    Args:
        video_path: Path to video file
        target_fps: Target frame rate (default 2 FPS)
        resize: Resize frames to (width, height), None to keep original
        start_sec: Start time in seconds (None for beginning)
        duration_sec: Duration in seconds (None for full video)

    Returns:
        np.ndarray: Frames with shape [T, H, W, C]
    """
    cmd = ['ffmpeg', '-loglevel', 'error']

    # Start time
    if start_sec is not None:
        cmd.extend(['-ss', str(start_sec)])

    # Input file
    cmd.extend(['-i', video_path])

    # Duration
    if duration_sec is not None:
        cmd.extend(['-t', str(duration_sec)])

    # Frame rate filter
    vf_filters = [f'fps={target_fps}']

    # Center crop to square before resize
    if center_crop:
        vf_filters.append('crop=ih:ih:(iw-ih)/2:(ih-ih)/2')

    # Resize filter
    if resize is not None:
        vf_filters.append(f'scale={resize[0]}:{resize[1]}')

    cmd.extend(['-vf', ','.join(vf_filters)])

    # Output format (raw RGB24 to stdout)
    cmd.extend(['-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'])

    # Run ffmpeg
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            check=True
        )
    except subprocess.CalledProcessError as e:
        raise ValueError(f"ffmpeg failed: {e.stderr.decode()}")

    # Parse raw frames
    if resize:
        width, height = resize
    else:
        # Get original dimensions
        probe_cmd = [
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height',
            '-of', 'csv=p=0', video_path
        ]
        probe_result = subprocess.run(probe_cmd, capture_output=True, text=True)
        width, height = map(int, probe_result.stdout.strip().split(','))

    # Calculate number of frames
    frame_size = width * height * 3
    num_frames = len(result.stdout) // frame_size

    # Reshape to frames
    frames = np.frombuffer(result.stdout, dtype=np.uint8)
    frames = frames.reshape(num_frames, height, width, 3)

    return frames


def get_video_metadata(video_path: str) -> dict:
    """
    Get video metadata using ffprobe

    Args:
        video_path: Path to video file

    Returns:
        dict: Metadata including fps, resolution, duration
    """
    import json

    cmd = [
        'ffprobe', '-v', 'quiet', '-print_format', 'json',
        '-show_streams', '-show_format', video_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(result.stdout)

    video_stream = None
    for stream in data.get('streams', []):
        if stream['codec_type'] == 'video':
            video_stream = stream
            break

    if not video_stream:
        raise ValueError(f"No video stream found in {video_path}")

    # Parse frame rate
    fps_str = video_stream.get('r_frame_rate', '0/1')
    fps_num, fps_den = map(int, fps_str.split('/'))
    fps = fps_num / fps_den if fps_den > 0 else 0

    metadata = {
        'fps': fps,
        'width': video_stream.get('width'),
        'height': video_stream.get('height'),
        'duration': float(video_stream.get('duration', 0)),
        'codec': video_stream.get('codec_name'),
        'pix_fmt': video_stream.get('pix_fmt')
    }

    return metadata


def extract_segment_features(
    video_path: str,
    segment_start: float,
    segment_duration: float,
    target_fps: float = 2.0,
    resize: tuple = (224, 224),
    method: str = 'ffmpeg',
    center_crop: bool = True
) -> np.ndarray:
    """
    Extract features from a video segment

    Args:
        video_path: Path to video file
        segment_start: Start time in seconds
        segment_duration: Duration in seconds
        target_fps: Target frame rate
        resize: Resize frames to (width, height)
        method: 'opencv' or 'ffmpeg'

    Returns:
        np.ndarray: Frames with shape [T, H, W, C]
    """
    if method == 'ffmpeg':
        frames = extract_frames_ffmpeg(
            video_path,
            target_fps=target_fps,
            resize=resize,
            start_sec=segment_start,
            duration_sec=segment_duration,
            center_crop=center_crop
        )
    else:
        frames = extract_frames_opencv(
            video_path,
            target_fps=target_fps,
            resize=resize,
            start_sec=segment_start,
            end_sec=segment_start + segment_duration,
            center_crop=center_crop
        )

    return frames


def normalize_frames(frames: np.ndarray) -> np.ndarray:
    """
    Normalize frames to [0, 1] range

    Args:
        frames: Input frames [T, H, W, C] with values [0, 255]

    Returns:
        np.ndarray: Normalized frames [T, H, W, C] with values [0, 1]
    """
    return frames.astype(np.float32) / 255.0


def augment_frames(
    frames: np.ndarray,
    brightness_range: tuple = (0.8, 1.2),
    contrast_range: tuple = (0.8, 1.2),
    horizontal_flip: float = 0.5,
    random_state: Optional[int] = None
) -> np.ndarray:
    """
    Apply data augmentation to video frames

    Args:
        frames: Input frames [T, H, W, C]
        brightness_range: Brightness multiplier range
        contrast_range: Contrast multiplier range
        horizontal_flip: Probability of horizontal flip
        random_state: Random seed for reproducibility

    Returns:
        np.ndarray: Augmented frames
    """
    if random_state is not None:
        np.random.seed(random_state)

    frames_aug = frames.copy().astype(np.float32)

    # Brightness adjustment
    brightness = np.random.uniform(*brightness_range)
    frames_aug = np.clip(frames_aug * brightness, 0, 255)

    # Contrast adjustment
    contrast = np.random.uniform(*contrast_range)
    mean = frames_aug.mean(axis=(1, 2, 3), keepdims=True)
    frames_aug = np.clip((frames_aug - mean) * contrast + mean, 0, 255)

    # Horizontal flip (preserve left-right DJ setup)
    if np.random.random() < horizontal_flip:
        frames_aug = np.flip(frames_aug, axis=2)  # Flip width dimension

    return frames_aug.astype(frames.dtype)


if __name__ == '__main__':
    print("Testing video feature extraction...")

    # Test with a sample video (if available)
    import sys
    if len(sys.argv) > 1:
        video_path = sys.argv[1]

        print(f"\nExtracting from: {video_path}")

        # Get metadata
        metadata = get_video_metadata(video_path)
        print(f"Metadata: {metadata}")

        # Extract first 10 seconds at 2 FPS
        frames = extract_segment_features(
            video_path,
            segment_start=0,
            segment_duration=10,
            target_fps=2.0,
            resize=(224, 224),
            method='ffmpeg'
        )

        print(f"\n✓ Extracted frames: {frames.shape}")
        print(f"  Expected: ({10 * 2}, 224, 224, 3)")
        print(f"  FPS: {frames.shape[0] / 10:.1f}")

        # Test normalization
        frames_norm = normalize_frames(frames)
        print(f"\n✓ Normalized: min={frames_norm.min():.3f}, max={frames_norm.max():.3f}")

        # Test augmentation
        frames_aug = augment_frames(frames, random_state=42)
        print(f"✓ Augmented: {frames_aug.shape}")
    else:
        print("Usage: python video_features.py <video_path>")
