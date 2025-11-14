#!/usr/bin/env python3
"""
Export the top-1 predicted highlight segment to a video file using ffmpeg.

Usage:
  python inference/export_top1.py \
    --video "/mnt/.../CRIME@byyb.radio2025-10-25.mp4" \
    --checkpoint checkpoints/best_model.pth \
    --output-dir "$HOME/Downloads" \
    --device cuda \
    --threshold 0.3
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.predict import HighlightExtractor


def main():
    parser = argparse.ArgumentParser(description='Export top-1 highlight clip')
    parser.add_argument('--video', required=True, help='Path to input video (file:// or local path)')
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint (.pth)')
    parser.add_argument('--output-dir', default=os.path.expanduser('~/Downloads'), help='Directory to save the clip')
    parser.add_argument('--device', default='cuda', help='cuda or cpu')
    parser.add_argument('--threshold', type=float, default=0.3, help='Confidence threshold')
    parser.add_argument('--top-n', type=int, default=6, help='Number of predictions to consider before picking top-1')
    args = parser.parse_args()

    video_path = args.video
    if video_path.startswith('file://'):
        video_path = video_path[7:]

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    os.makedirs(args.output_dir, exist_ok=True)

    extractor = HighlightExtractor(args.checkpoint, device=args.device)

    preds = extractor.predict_highlights(
        args.video,
        top_n=args.top_n,
        confidence_threshold=args.threshold
    )

    if not preds:
        print('No highlights above threshold.')
        return 0

    top1 = preds[0]
    start = int(top1['start_time'])
    end = int(top1['end_time'])
    duration = max(1, end - start)

    base = os.path.splitext(os.path.basename(video_path))[0]
    out_name = f"{base}_highlight_pred_{start}_{end}.mp4"
    out_path = os.path.join(args.output_dir, out_name)

    # Cut without re-encoding if possible (fast)
    cmd = [
        'ffmpeg',
        '-y',
        '-loglevel', 'error',
        '-ss', str(start),
        '-i', video_path,
        '-t', str(duration),
        '-c', 'copy',
        out_path,
    ]
    try:
        subprocess.run(cmd, check=True)
        print(f"\n✓ Saved top-1 highlight to: {out_path}")
    except subprocess.CalledProcessError:
        # Fallback to re-encode copy if stream-copy fails on some containers
        cmd = [
            'ffmpeg',
            '-y',
            '-loglevel', 'error',
            '-ss', str(start),
            '-i', video_path,
            '-t', str(duration),
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
            '-c:a', 'aac', '-b:a', '192k',
            out_path,
        ]
        subprocess.run(cmd, check=True)
        print(f"\n✓ Saved (re-encoded) top-1 highlight to: {out_path}")

    # Also save JSON for reference
    json_path = os.path.join(args.output_dir, f"{base}_highlights_pred.json")
    with open(json_path, 'w') as f:
        json.dump(preds, f, indent=2)
    print(f"✓ Saved predictions JSON to: {json_path}")

    return 0


if __name__ == '__main__':
    raise SystemExit(main())

