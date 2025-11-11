"""
Complete DJ Highlight Model
Combines video encoder, audio processing, fusion, and detection
"""

import torch
import torch.nn as nn
from typing import Dict

from .fusion import MultimodalFusion, VideoEncoder
from .detection_head import DetectionHead


class AudioEncoder(nn.Module):
    """Simple audio encoder (already extracted features, just process them)"""

    def __init__(self, input_dim: int = 128, hidden_dim: int = 128):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio: [B, T, D] audio features

        Returns:
            encoded: [B, T, D] encoded audio
        """
        return self.encoder(audio)


class DJHighlightModel(nn.Module):
    """
    Complete model for DJ highlight extraction

    Args:
        video_dim: Video feature dimension (default 768)
        audio_dim: Audio feature dimension (default 128)
        fusion_dim: Fusion dimension (default 512)
        num_queries: Number of detection queries (default 10)
        use_video_encoder: Use built-in video encoder (default True)
    """

    def __init__(
        self,
        video_dim: int = 768,
        audio_dim: int = 128,
        fusion_dim: int = 512,
        num_queries: int = 10,
        use_video_encoder: bool = True
    ):
        super().__init__()

        self.use_video_encoder = use_video_encoder
        self.video_dim = video_dim
        self.audio_dim = audio_dim

        # Video encoder (optional, can use pre-extracted features)
        if use_video_encoder:
            self.video_encoder = VideoEncoder(
                input_channels=3,
                hidden_dim=video_dim,
                frame_size=224
            )
        else:
            self.video_encoder = None

        # Audio encoder
        self.audio_encoder = AudioEncoder(
            input_dim=audio_dim,
            hidden_dim=audio_dim
        )

        # Multimodal fusion
        self.fusion = MultimodalFusion(
            video_dim=video_dim,
            audio_dim=audio_dim,
            fusion_dim=fusion_dim,
            num_layers=6,
            num_heads=8
        )

        # Detection head
        self.detection_head = DetectionHead(
            hidden_dim=fusion_dim,
            num_queries=num_queries,
            num_layers=6,
            num_heads=8
        )

    def forward(
        self,
        video: torch.Tensor,
        audio: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            video: [B, T_v, H, W, C] video frames OR [B, T_v, D_v] video features
            audio: [B, T_a, D_a] audio features

        Returns:
            dict: Predictions from detection head
        """
        # Encode video if needed
        if self.use_video_encoder and video.dim() == 5:
            # Video frames provided
            video_feats = self.video_encoder(video)
        elif video.dim() == 3:
            # Pre-extracted video features
            video_feats = video
        else:
            raise ValueError(f"Unexpected video shape: {video.shape}")

        # Encode audio
        audio_feats = self.audio_encoder(audio)

        # Fuse modalities
        fused_feats = self.fusion(video_feats, audio_feats)

        # Detect highlights
        predictions = self.detection_head(fused_feats)

        return predictions

    def freeze_backbone(self):
        """Freeze video and audio encoders for Stage 1 training"""
        if self.video_encoder:
            for param in self.video_encoder.parameters():
                param.requires_grad = False

        for param in self.audio_encoder.parameters():
            param.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze all parameters for Stage 2 end-to-end training"""
        for param in self.parameters():
            param.requires_grad = True


if __name__ == '__main__':
    print("Testing Full DJ Highlight Model...")

    # Test parameters
    batch_size = 2
    T_v = 360  # 180 seconds @ 2 FPS
    T_a = 180  # 180 seconds @ 1 Hz
    H, W, C = 224, 224, 3

    # Test with video frames
    print("\n" + "="*60)
    print("Test 1: With video frames")
    print("="*60)

    video_frames = torch.randn(batch_size, T_v, H, W, C)
    audio_feats = torch.randn(batch_size, T_a, 128)

    model = DJHighlightModel(
        video_dim=768,
        audio_dim=128,
        fusion_dim=512,
        num_queries=10,
        use_video_encoder=True
    )

    predictions = model(video_frames, audio_feats)

    print(f"\nInput shapes:")
    print(f"  Video: {video_frames.shape}")
    print(f"  Audio: {audio_feats.shape}")

    print(f"\n✓ Predictions:")
    print(f"  Centers: {predictions['centers'].shape}")
    print(f"  Widths: {predictions['widths'].shape}")
    print(f"  Confidences: {predictions['confidences'].shape}")

    # Test with pre-extracted video features
    print("\n" + "="*60)
    print("Test 2: With pre-extracted video features")
    print("="*60)

    video_feats = torch.randn(batch_size, T_v, 768)

    model_no_encoder = DJHighlightModel(
        video_dim=768,
        audio_dim=128,
        fusion_dim=512,
        num_queries=10,
        use_video_encoder=False
    )

    predictions2 = model_no_encoder(video_feats, audio_feats)

    print(f"\nInput shapes:")
    print(f"  Video features: {video_feats.shape}")
    print(f"  Audio: {audio_feats.shape}")

    print(f"\n✓ Predictions:")
    print(f"  Centers: {predictions2['centers'].shape}")
    print(f"  Widths: {predictions2['widths'].shape}")

    # Count parameters
    num_params_full = sum(p.numel() for p in model.parameters())
    num_params_no_encoder = sum(p.numel() for p in model_no_encoder.parameters())

    print(f"\n✓ Model parameters:")
    print(f"  With video encoder: {num_params_full:,}")
    print(f"  Without video encoder: {num_params_no_encoder:,}")

    # Test freezing
    print("\n" + "="*60)
    print("Test 3: Freezing backbone")
    print("="*60)

    trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.freeze_backbone()
    trainable_after = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"  Trainable params before freeze: {trainable_before:,}")
    print(f"  Trainable params after freeze: {trainable_after:,}")
    print(f"  Frozen: {trainable_before - trainable_after:,}")
