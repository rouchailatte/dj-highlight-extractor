"""
Audio feature extraction for DJ highlight detection
Extracts DJ-specific audio features: rhythm, spectral, mixing indicators
"""

import numpy as np
import librosa
import librosa.display
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore', category=UserWarning)


def extract_audio_segment(
    video_path: str,
    start_sec: float = 0,
    duration_sec: Optional[float] = None,
    sr: int = 48000
) -> Tuple[np.ndarray, int]:
    """
    Extract audio from video segment

    Args:
        video_path: Path to video file
        start_sec: Start time in seconds
        duration_sec: Duration in seconds (None for full audio)
        sr: Sample rate (48000 for native, 22050 for MIR)

    Returns:
        tuple: (audio_data, sample_rate)
    """
    audio, sr_actual = librosa.load(
        video_path,
        sr=sr,
        offset=start_sec,
        duration=duration_sec,
        mono=False  # Keep stereo
    )

    return audio, sr_actual


def extract_rhythm_features(
    audio: np.ndarray,
    sr: int = 22050
) -> dict:
    """
    Extract rhythm and beat-related features

    Args:
        audio: Audio signal (mono)
        sr: Sample rate

    Returns:
        dict: Rhythm features
    """
    # Tempo and beat tracking
    tempo, beats = librosa.beat.beat_track(y=audio, sr=sr)

    # Beat strength
    onset_env = librosa.onset.onset_strength(y=audio, sr=sr)

    # Tempogram (tempo variation over time)
    tempogram = librosa.feature.tempogram(
        onset_envelope=onset_env,
        sr=sr
    )

    return {
        'tempo': tempo,
        'beats': beats,
        'onset_strength': onset_env,
        'tempogram': tempogram
    }


def extract_spectral_features(
    audio: np.ndarray,
    sr: int = 22050,
    n_mfcc: int = 13,
    n_chroma: int = 12
) -> dict:
    """
    Extract spectral features for timbre and harmonic analysis

    Args:
        audio: Audio signal (mono)
        sr: Sample rate
        n_mfcc: Number of MFCC coefficients
        n_chroma: Number of chroma bins

    Returns:
        dict: Spectral features
    """
    # MFCC (timbre characteristics)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)

    # Chroma (harmonic content)
    chroma_cqt = librosa.feature.chroma_cqt(y=audio, sr=sr, n_chroma=n_chroma)

    # Spectral centroid (brightness)
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)

    # Spectral rolloff (frequency content distribution)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)

    # Spectral contrast (peaks vs valleys in spectrum)
    spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)

    # Zero crossing rate (noisiness/pitch)
    zcr = librosa.feature.zero_crossing_rate(audio)

    # RMS energy
    rms = librosa.feature.rms(y=audio)

    return {
        'mfcc': mfcc,                           # [13, T]
        'chroma': chroma_cqt,                   # [12, T]
        'spectral_centroid': spectral_centroid, # [1, T]
        'spectral_rolloff': spectral_rolloff,   # [1, T]
        'spectral_contrast': spectral_contrast, # [7, T]
        'zcr': zcr,                             # [1, T]
        'rms': rms                              # [1, T]
    }


def extract_dj_mixing_features(
    audio: np.ndarray,
    sr: int = 22050
) -> dict:
    """
    Extract DJ-specific mixing indicators

    Args:
        audio: Audio signal (stereo [2, T] or mono)
        sr: Sample rate

    Returns:
        dict: DJ mixing features
    """
    # Convert to mono for processing
    if audio.ndim == 2:
        audio_mono = librosa.to_mono(audio)
    else:
        audio_mono = audio

    # Spectral novelty (track transitions)
    onset_env = librosa.onset.onset_strength(y=audio_mono, sr=sr)

    # Detect onsets (drops, kick drums)
    onsets = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        backtrack=True
    )

    # STFT for frequency analysis
    stft = librosa.stft(audio_mono)
    stft_mag = np.abs(stft)

    # Bass energy (low frequencies, typically < 250 Hz)
    # Frequency bins: freq = (bin_idx * sr) / (2 * n_fft)
    # For sr=22050, n_fft=2048: bin 23 ≈ 250 Hz
    n_fft = 2048
    bass_cutoff_bin = int(250 * n_fft / sr)
    bass_energy = np.sum(stft_mag[:bass_cutoff_bin, :], axis=0)

    # Mid energy (250 Hz - 4000 Hz)
    mid_cutoff_bin = int(4000 * n_fft / sr)
    mid_energy = np.sum(stft_mag[bass_cutoff_bin:mid_cutoff_bin, :], axis=0)

    # High energy (> 4000 Hz)
    high_energy = np.sum(stft_mag[mid_cutoff_bin:, :], axis=0)

    # EQ manipulation detection (ratio changes)
    bass_ratio = bass_energy / (bass_energy + mid_energy + high_energy + 1e-6)
    mid_ratio = mid_energy / (bass_energy + mid_energy + high_energy + 1e-6)
    high_ratio = high_energy / (bass_energy + mid_energy + high_energy + 1e-6)

    # Drop detection (sudden bass surge)
    bass_diff = np.diff(bass_energy, prepend=bass_energy[0])
    drop_candidates = bass_diff > (np.mean(bass_diff) + 2 * np.std(bass_diff))

    # Spectral flux (track change indicator)
    spectral_flux = np.sqrt(np.sum(np.diff(stft_mag, axis=1)**2, axis=0))

    return {
        'onset_strength': onset_env,       # [T]
        'onsets': onsets,                  # [N_onsets]
        'bass_energy': bass_energy,        # [T]
        'mid_energy': mid_energy,          # [T]
        'high_energy': high_energy,        # [T]
        'bass_ratio': bass_ratio,          # [T]
        'mid_ratio': mid_ratio,            # [T]
        'high_ratio': high_ratio,          # [T]
        'drop_candidates': drop_candidates, # [T]
        'spectral_flux': spectral_flux     # [T]
    }


def resample_features_to_fps(
    features: np.ndarray,
    original_sr: int,
    target_fps: float = 1.0
) -> np.ndarray:
    """
    Resample time-varying features to target FPS

    Args:
        features: Features with shape [D, T_original]
        original_sr: Original sample rate (e.g., sr / hop_length)
        target_fps: Target frames per second

    Returns:
        np.ndarray: Resampled features [D, T_target]
    """
    from scipy.interpolate import interp1d

    if features.ndim == 1:
        features = features.reshape(1, -1)

    D, T_orig = features.shape

    # Calculate target length
    # Duration = T_orig / original_sr
    duration = T_orig / original_sr
    T_target = int(duration * target_fps)

    if T_target == 0:
        T_target = 1

    # Interpolate
    x_orig = np.linspace(0, 1, T_orig)
    x_new = np.linspace(0, 1, T_target)

    features_resampled = np.zeros((D, T_target))
    for i in range(D):
        interpolator = interp1d(x_orig, features[i, :], kind='linear', fill_value='extrapolate')
        features_resampled[i, :] = interpolator(x_new)

    return features_resampled


def extract_full_audio_features(
    video_path: str,
    start_sec: float = 0,
    duration_sec: Optional[float] = None,
    target_fps: float = 1.0,
    feature_dim: int = 128
) -> np.ndarray:
    """
    Extract complete audio feature set and aggregate to target dimensionality

    Args:
        video_path: Path to video file
        start_sec: Start time in seconds
        duration_sec: Duration in seconds
        target_fps: Target frames per second for output (1 Hz = 1 per second)
        feature_dim: Target feature dimensionality (default 128)

    Returns:
        np.ndarray: Features with shape [T_seconds, feature_dim]
    """
    # Load audio at native rate
    audio_48k, _ = extract_audio_segment(
        video_path,
        start_sec=start_sec,
        duration_sec=duration_sec,
        sr=48000
    )

    # Resample to 22.05 kHz for MIR
    audio_22k = librosa.resample(audio_48k, orig_sr=48000, target_sr=22050)

    # Convert to mono
    if audio_22k.ndim == 2:
        audio_mono = librosa.to_mono(audio_22k)
    else:
        audio_mono = audio_22k

    sr = 22050

    # Extract all feature types
    spectral_feats = extract_spectral_features(audio_mono, sr=sr)
    rhythm_feats = extract_rhythm_features(audio_mono, sr=sr)
    mixing_feats = extract_dj_mixing_features(audio_22k, sr=sr)  # Can use stereo

    # Determine hop length for librosa features (default is 512)
    hop_length = 512
    feat_sr = sr / hop_length  # ~43 Hz

    # Collect all features and resample to 1 Hz
    feature_list = []

    # Spectral features (13 + 12 + 1 + 1 + 7 + 1 + 1 = 36 dim)
    for key in ['mfcc', 'chroma', 'spectral_centroid', 'spectral_rolloff',
                'spectral_contrast', 'zcr', 'rms']:
        feat = spectral_feats[key]
        feat_resampled = resample_features_to_fps(feat, original_sr=feat_sr, target_fps=target_fps)
        feature_list.append(feat_resampled)

    # Rhythm features
    # Onset strength
    onset_resampled = resample_features_to_fps(
        rhythm_feats['onset_strength'].reshape(1, -1),
        original_sr=feat_sr,
        target_fps=target_fps
    )
    feature_list.append(onset_resampled)

    # Tempogram (aggregate to mean)
    tempogram_mean = np.mean(rhythm_feats['tempogram'], axis=0).reshape(1, -1)
    tempogram_resampled = resample_features_to_fps(
        tempogram_mean,
        original_sr=feat_sr,
        target_fps=target_fps
    )
    feature_list.append(tempogram_resampled)

    # DJ mixing features
    for key in ['bass_energy', 'mid_energy', 'high_energy',
                'bass_ratio', 'mid_ratio', 'high_ratio']:
        # These are derived from STFT, need to resample from STFT frame rate
        stft_sr = sr / hop_length
        feat = mixing_feats[key].reshape(1, -1)
        feat_resampled = resample_features_to_fps(feat, original_sr=stft_sr, target_fps=target_fps)
        feature_list.append(feat_resampled)

    # Spectral flux
    flux_resampled = resample_features_to_fps(
        mixing_feats['spectral_flux'].reshape(1, -1),
        original_sr=stft_sr,
        target_fps=target_fps
    )
    feature_list.append(flux_resampled)

    # Concatenate all features
    all_features = np.concatenate(feature_list, axis=0)  # [D_total, T]

    # Pad or truncate to target dimension
    D_current = all_features.shape[0]
    T = all_features.shape[1]

    if D_current < feature_dim:
        # Pad with zeros
        padding = np.zeros((feature_dim - D_current, T))
        all_features = np.vstack([all_features, padding])
    elif D_current > feature_dim:
        # Truncate
        all_features = all_features[:feature_dim, :]

    # Transpose to [T, D]
    features_final = all_features.T

    # Z-score normalization per feature dimension
    mean = np.mean(features_final, axis=0, keepdims=True)
    std = np.std(features_final, axis=0, keepdims=True) + 1e-6
    features_normalized = (features_final - mean) / std

    return features_normalized


if __name__ == '__main__':
    print("Testing audio feature extraction...")

    import sys
    if len(sys.argv) > 1:
        video_path = sys.argv[1]

        print(f"\nExtracting from: {video_path}")

        # Extract 10 seconds at 1 Hz
        features = extract_full_audio_features(
            video_path,
            start_sec=0,
            duration_sec=10,
            target_fps=1.0,
            feature_dim=128
        )

        print(f"\n✓ Extracted features: {features.shape}")
        print(f"  Expected: (10, 128)")
        print(f"  FPS: {features.shape[0] / 10:.1f}")
        print(f"  Feature stats: mean={features.mean():.3f}, std={features.std():.3f}")
    else:
        print("Usage: python audio_features.py <video_path>")
