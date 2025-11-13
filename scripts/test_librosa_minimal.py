"""
Minimal test to isolate librosa segfault
"""
import sys
import subprocess
import tempfile
import os

print("Step 1: Test ffmpeg audio extraction...")
video_path = "/mnt/byyb_data/Processed/events/2025-11-08_wk.87_program/Slade/Slade@byyb.radio2025-11-08.mp4"

with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
    tmp_path = tmp_file.name

try:
    cmd = [
        'ffmpeg',
        '-ss', '0',
        '-i', video_path,
        '-t', '5',  # Only 5 seconds
        '-ar', '22050',
        '-ac', '1',
        '-f', 'wav',
        '-loglevel', 'error',
        '-y',
        tmp_path
    ]

    subprocess.run(cmd, check=True, capture_output=True)
    print(f"✓ ffmpeg extraction successful: {tmp_path}")
    print(f"  File size: {os.path.getsize(tmp_path)} bytes")

    print("\nStep 2: Test librosa load...")
    import librosa
    audio, sr = librosa.load(tmp_path, sr=22050, mono=True)
    print(f"✓ librosa load successful")
    print(f"  Audio shape: {audio.shape}")
    print(f"  Sample rate: {sr}")

    print("\nStep 3: Test beat tracking...")
    tempo, beats = librosa.beat.beat_track(y=audio, sr=sr)
    print(f"✓ Beat tracking successful")
    print(f"  Tempo: {tempo}")
    print(f"  Beats: {len(beats)}")

    print("\nStep 4: Test MFCC...")
    import numpy as np
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    print(f"✓ MFCC successful")
    print(f"  MFCC shape: {mfcc.shape}")

    print("\nAll tests passed!")

finally:
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
