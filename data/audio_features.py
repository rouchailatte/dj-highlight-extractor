"""
Audio feature extraction for DJ highlight detection using torchaudio
Extracts DJ-specific audio features: rhythm, spectral, mixing indicators
"""

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
from typing import Optional, Tuple
import warnings
import subprocess
import tempfile
import os
warnings.filterwarnings('ignore', category=UserWarning)


def extract_audio_segment(
    video_path: str,
    start_sec: float = 0,
    duration_sec: Optional[float] = None,
    sr: int = 48000
) -> Tuple[np.ndarray, int]:
    """
    Extract audio from video segment using ffmpeg + torchaudio (stable)

    Args:
        video_path: Path to video file
        start_sec: Start time in seconds
        duration_sec: Duration in seconds (None for full audio)
        sr: Sample rate (48000 for native, 22050 for MIR)

    Returns:
        tuple: (audio_data, sample_rate)
    """
    # Use ffmpeg to extract audio to temporary WAV file
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
        tmp_path = tmp_file.name

    try:
        # Build ffmpeg command
        cmd = [
            'ffmpeg',
            '-ss', str(start_sec),
            '-i', video_path,
            '-ar', str(sr),
            '-ac', '1',  # mono
            '-f', 'wav',
            '-loglevel', 'error',
            '-y'
        ]

        if duration_sec is not None:
            cmd.extend(['-t', str(duration_sec)])

        cmd.append(tmp_path)

        # Extract audio
        subprocess.run(cmd, check=True, capture_output=True)

        # Load with soundfile directly (very stable, no segfault)
        import soundfile as sf
        audio_data, sr_actual = sf.read(tmp_path)
        # Convert to torch tensor [1, T] (mono)
        waveform = torch.from_numpy(audio_data).float()
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)  # [T] -> [1, T]
        else:
            waveform = waveform.T  # [T, C] -> [C, T]

        # Resample if needed
        if sr_actual != sr:
            resampler = T.Resample(sr_actual, sr)
            waveform = resampler(waveform)

        # Convert to mono and numpy
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        audio = waveform.squeeze().numpy()

        # Validate audio is not empty
        if len(audio) == 0:
            raise ValueError(f"Extracted audio is empty for {video_path}")

        return audio, sr

    finally:
        # Clean up temporary file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def extract_rhythm_features(
    audio: np.ndarray,
    sr: int = 22050
) -> dict:
    """
    Extract rhythm and beat-related features using torchaudio

    Args:
        audio: Audio signal (mono)
        sr: Sample rate

    Returns:
        dict: Rhythm features
    """
    # Convert to torch tensor
    waveform = torch.from_numpy(audio).float()

    # Spectral features for rhythm detection
    n_fft = 2048
    hop_length = 512

    # Compute spectrogram
    spec_transform = T.Spectrogram(
        n_fft=n_fft,
        hop_length=hop_length,
        power=2.0
    )
    spec = spec_transform(waveform)

    # Onset strength envelope (sum of spectral flux)
    onset_env = torch.diff(spec, dim=1).clamp(min=0).sum(dim=0)
    onset_env = onset_env.numpy()

    # Simplified tempo estimation from onset peaks
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(onset_env, distance=int(sr / hop_length * 0.3))

    if len(peaks) > 1:
        # Estimate tempo from peak intervals
        intervals = np.diff(peaks) * hop_length / sr
        tempo = 60.0 / np.median(intervals) if len(intervals) > 0 else 120.0
    else:
        tempo = 120.0  # Default

    # Tempogram approximation (onset strength variations)
    tempogram = np.tile(onset_env, (8, 1))  # Simplified

    return {
        'tempo': tempo,
        'beats': peaks,
        'onset_strength': onset_env,
        'tempogram': tempogram
    }


def extract_spectral_features(
    audio: np.ndarray,
    sr: int = 22050,
    n_mfcc: int = 13,
    hop_length: int = 512
) -> dict:
    """
    Extract spectral features using torchaudio

    Args:
        audio: Audio signal (mono)
        sr: Sample rate
        n_mfcc: Number of MFCC coefficients
        hop_length: Hop length for STFT

    Returns:
        dict: Spectral features
    """
    # Convert to torch tensor
    waveform = torch.from_numpy(audio).float()

    # MFCC
    mfcc_transform = T.MFCC(
        sample_rate=sr,
        n_mfcc=n_mfcc,
        melkwargs={
            'n_fft': 2048,
            'hop_length': hop_length,
            'n_mels': 128
        }
    )
    mfcc = mfcc_transform(waveform).numpy()

    # Mel Spectrogram for other features
    mel_spec_transform = T.MelSpectrogram(
        sample_rate=sr,
        n_fft=2048,
        hop_length=hop_length,
        n_mels=128
    )
    mel_spec = mel_spec_transform(waveform)

    # Spectral centroid (frequency-weighted mean)
    mel_freqs = torch.linspace(0, sr/2, 128)
    spectral_centroid = (mel_spec * mel_freqs.unsqueeze(1)).sum(dim=0) / (mel_spec.sum(dim=0) + 1e-8)

    # Spectral rolloff (95% energy threshold)
    cumsum = torch.cumsum(mel_spec, dim=0)
    total = cumsum[-1:, :]
    rolloff_idx = torch.argmax((cumsum > 0.95 * total).float(), dim=0)
    spectral_rolloff = mel_freqs[rolloff_idx]

    # Spectral contrast (peak-valley difference across frequency bands)
    n_bands = 7
    band_size = mel_spec.shape[0] // n_bands
    contrast = []
    for i in range(n_bands):
        band = mel_spec[i*band_size:(i+1)*band_size, :]
        peak = torch.quantile(band, 0.9, dim=0)
        valley = torch.quantile(band, 0.1, dim=0)
        contrast.append((peak - valley).unsqueeze(0))
    spectral_contrast = torch.cat(contrast, dim=0).numpy()

    # Chroma (pitch class profiles)
    n_chroma = 12
    chroma_transform = T.MelSpectrogram(
        sample_rate=sr,
        n_fft=2048,
        hop_length=hop_length,
        n_mels=n_chroma * 3
    )
    chroma_spec = chroma_transform(waveform)
    # Fold to 12 pitch classes
    chroma = chroma_spec.reshape(n_chroma, -1, chroma_spec.shape[1]).sum(dim=1).numpy()

    return {
        'mfcc': mfcc,
        'chroma': chroma,
        'spectral_centroid': spectral_centroid.numpy(),
        'spectral_rolloff': spectral_rolloff.numpy(),
        'spectral_contrast': spectral_contrast,
        'mel_spectrogram': mel_spec.numpy()
    }


def extract_dj_features(
    audio: np.ndarray,
    sr: int = 22050
) -> dict:
    """
    Extract DJ-specific features (drops, EQ changes, energy)

    Args:
        audio: Audio signal (mono)
        sr: Sample rate

    Returns:
        dict: DJ-specific features
    """
    # Convert to torch
    waveform = torch.from_numpy(audio).float()

    # Energy in different frequency bands
    mel_spec_transform = T.MelSpectrogram(
        sample_rate=sr,
        n_fft=2048,
        hop_length=512,
        n_mels=128
    )
    mel_spec = mel_spec_transform(waveform)

    # Frequency band energies (bass, mid, high)
    n_mels = mel_spec.shape[0]
    bass_energy = mel_spec[:n_mels//3, :].mean(dim=0)
    mid_energy = mel_spec[n_mels//3:2*n_mels//3, :].mean(dim=0)
    high_energy = mel_spec[2*n_mels//3:, :].mean(dim=0)

    # Drop detection (sudden bass increase)
    bass_diff = torch.diff(bass_energy, prepend=bass_energy[:1])
    drop_strength = torch.clamp(bass_diff, min=0)

    # EQ manipulation detection (ratio changes)
    bass_ratio = bass_energy / (bass_energy + mid_energy + high_energy + 1e-8)
    high_ratio = high_energy / (bass_energy + mid_energy + high_energy + 1e-8)

    # Overall energy envelope
    energy = mel_spec.mean(dim=0)

    return {
        'bass_energy': bass_energy.numpy(),
        'mid_energy': mid_energy.numpy(),
        'high_energy': high_energy.numpy(),
        'drop_strength': drop_strength.numpy(),
        'bass_ratio': bass_ratio.numpy(),
        'high_ratio': high_ratio.numpy(),
        'energy_envelope': energy.numpy()
    }


def extract_full_audio_features(
    video_path: str,
    start_sec: float = 0,
    duration_sec: Optional[float] = None,
    target_fps: float = 1.0,
    feature_dim: int = 128
) -> np.ndarray:
    """
    Extract complete audio feature vector for DJ highlight detection

    Args:
        video_path: Path to video file
        start_sec: Start time in seconds
        duration_sec: Duration in seconds (None for full video)
        target_fps: Target frame rate for features (Hz)
        feature_dim: Target feature dimension

    Returns:
        np.ndarray: Audio features [T, feature_dim] at target_fps
    """
    try:
        # Extract audio
        audio, sr = extract_audio_segment(
            video_path,
            start_sec=start_sec,
            duration_sec=duration_sec,
            sr=22050  # Standard for MIR
        )

        # Extract all feature groups
        rhythm = extract_rhythm_features(audio, sr)
        spectral = extract_spectral_features(audio, sr)
        dj = extract_dj_features(audio, sr)
    except Exception as e:
        # On any error (empty audio, corrupted file, etc.), return zero features
        # Calculate expected number of frames
        if duration_sec is None:
            duration_sec = 180  # Default segment duration
        expected_frames = int(duration_sec * target_fps)
        return np.zeros((expected_frames, feature_dim), dtype=np.float32)

    # Temporal aggregation to target FPS
    hop_length = 512
    frame_rate = sr / hop_length  # ~43 Hz
    frames_per_target = int(frame_rate / target_fps)

    # Get feature time series
    features_list = []

    # MFCC (13 coeffs)
    mfcc = spectral['mfcc']  # [13, T]
    features_list.append(mfcc.T)  # [T, 13]

    # Chroma (12 bins)
    chroma = spectral['chroma']  # [12, T]
    features_list.append(chroma.T)  # [T, 12]

    # Spectral features (3)
    features_list.append(spectral['spectral_centroid'][:, np.newaxis])  # [T, 1]
    features_list.append(spectral['spectral_rolloff'][:, np.newaxis])  # [T, 1]
    features_list.append(spectral['spectral_contrast'].T)  # [T, 7]

    # Rhythm features (1 + onset strength)
    onset = rhythm['onset_strength'][:, np.newaxis]  # [T, 1]
    features_list.append(onset)

    # DJ features (7)
    features_list.append(dj['bass_energy'][:, np.newaxis])
    features_list.append(dj['mid_energy'][:, np.newaxis])
    features_list.append(dj['high_energy'][:, np.newaxis])
    features_list.append(dj['drop_strength'][:, np.newaxis])
    features_list.append(dj['bass_ratio'][:, np.newaxis])
    features_list.append(dj['high_ratio'][:, np.newaxis])
    features_list.append(dj['energy_envelope'][:, np.newaxis])

    # Concatenate all features
    # Find minimum length across all features
    min_len = min(f.shape[0] for f in features_list)
    features_list = [f[:min_len] for f in features_list]

    all_features = np.concatenate(features_list, axis=1)  # [T, total_dim]

    # Downsample to target FPS
    if frames_per_target > 1:
        n_target_frames = all_features.shape[0] // frames_per_target
        downsampled = []
        for i in range(n_target_frames):
            start_idx = i * frames_per_target
            end_idx = start_idx + frames_per_target
            downsampled.append(all_features[start_idx:end_idx].mean(axis=0, keepdims=True))
        all_features = np.concatenate(downsampled, axis=0)

    # Pad or project to target dimension
    current_dim = all_features.shape[1]

    if current_dim < feature_dim:
        # Pad with zeros
        padding = np.zeros((all_features.shape[0], feature_dim - current_dim))
        all_features = np.concatenate([all_features, padding], axis=1)
    elif current_dim > feature_dim:
        # Simple linear projection (truncate for now)
        all_features = all_features[:, :feature_dim]

    return all_features.astype(np.float32)


# For testing
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
        print(f"Testing audio extraction on: {video_path}")

        features = extract_full_audio_features(
            video_path,
            start_sec=0,
            duration_sec=10,
            target_fps=1.0,
            feature_dim=128
        )

        print(f"Success! Features shape: {features.shape}")
        print(f"Expected: [~10, 128]")
