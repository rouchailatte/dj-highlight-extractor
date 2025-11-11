"""
Multimodal Fusion Module
Combines video and audio features using Transformer encoder
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal sequences"""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register as buffer (not a parameter, but part of state)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor [B, T, D]

        Returns:
            Tensor [B, T, D] with positional encoding added
        """
        x = x + self.pe[:x.size(1), :]
        return self.dropout(x)


class MultimodalFusion(nn.Module):
    """
    Fuse video and audio features using Transformer encoder

    Args:
        video_dim: Video feature dimension (e.g., 768 for VideoSwin)
        audio_dim: Audio feature dimension (e.g., 128)
        fusion_dim: Common fusion dimension (e.g., 512)
        num_layers: Number of transformer layers (default 6)
        num_heads: Number of attention heads (default 8)
        dropout: Dropout rate (default 0.1)
    """

    def __init__(
        self,
        video_dim: int = 768,
        audio_dim: int = 128,
        fusion_dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()

        self.video_dim = video_dim
        self.audio_dim = audio_dim
        self.fusion_dim = fusion_dim

        # Projection layers to common dimension
        self.video_proj = nn.Linear(video_dim, fusion_dim)
        self.audio_proj = nn.Linear(audio_dim, fusion_dim)

        # Modality embeddings (learnable tokens to distinguish video/audio)
        self.video_embed = nn.Parameter(torch.randn(1, 1, fusion_dim) * 0.02)
        self.audio_embed = nn.Parameter(torch.randn(1, 1, fusion_dim) * 0.02)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(fusion_dim, dropout=dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=num_heads,
            dim_feedforward=fusion_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-LN for better training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Layer normalization
        self.norm = nn.LayerNorm(fusion_dim)

    def forward(
        self,
        video_feats: torch.Tensor,
        audio_feats: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            video_feats: [B, T_v, D_v] video features
            audio_feats: [B, T_a, D_a] audio features

        Returns:
            fused_feats: [B, T, D] fused features (T = T_v or aligned length)
        """
        B = video_feats.size(0)
        T_v = video_feats.size(1)
        T_a = audio_feats.size(1)

        # Project to common dimension
        video_proj = self.video_proj(video_feats)  # [B, T_v, D]
        audio_proj = self.audio_proj(audio_feats)  # [B, T_a, D]

        # Temporal alignment (interpolate audio to match video length)
        if T_a != T_v:
            # Interpolate audio features to match video temporal resolution
            audio_proj = audio_proj.transpose(1, 2)  # [B, D, T_a]
            audio_proj = torch.nn.functional.interpolate(
                audio_proj,
                size=T_v,
                mode='linear',
                align_corners=False
            )
            audio_proj = audio_proj.transpose(1, 2)  # [B, T_v, D]

        # Add modality embeddings
        video_proj = video_proj + self.video_embed
        audio_proj = audio_proj + self.audio_embed

        # Early fusion: element-wise addition (can also try concatenation)
        combined = video_proj + audio_proj  # [B, T_v, D]

        # Add positional encoding
        combined = self.pos_encoding(combined)

        # Transformer encoding
        fused = self.transformer(combined)  # [B, T_v, D]

        # Final normalization
        fused = self.norm(fused)

        return fused


class VideoEncoder(nn.Module):
    """
    Simplified video encoder (placeholder for VideoSwin or other backbone)

    For now, uses conv3d to process video frames
    In production, replace with pretrained VideoSwin or similar
    """

    def __init__(
        self,
        input_channels: int = 3,
        hidden_dim: int = 768,
        frame_size: int = 224
    ):
        super().__init__()

        # Simple conv3d encoder (temporal + spatial)
        self.encoder = nn.Sequential(
            # [B, C, T, H, W] -> [B, 64, T/2, H/4, W/4]
            nn.Conv3d(input_channels, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),

            # [B, 64, T/2, H/4, W/4] -> [B, 128, T/2, H/8, W/8]
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),

            # [B, 128, T/2, H/8, W/8] -> [B, 256, T/2, H/16, W/16]
            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
        )

        # Spatial pooling and projection to hidden_dim
        # After convs: frame_size // 16 = 224 // 16 = 14
        spatial_size = frame_size // 16
        self.spatial_pool = nn.AdaptiveAvgPool3d((None, 1, 1))  # Pool spatial dims
        self.projection = nn.Linear(256, hidden_dim)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """
        Args:
            video: [B, T, H, W, C] video frames

        Returns:
            features: [B, T, D] video features
        """
        B, T, H, W, C = video.shape

        # Rearrange to [B, C, T, H, W] for conv3d
        video = video.permute(0, 4, 1, 2, 3)

        # Encode
        features = self.encoder(video)  # [B, 256, T', H', W']

        # Spatial pooling
        features = self.spatial_pool(features)  # [B, 256, T', 1, 1]
        features = features.squeeze(-1).squeeze(-1)  # [B, 256, T']

        # Transpose to [B, T', 256]
        features = features.transpose(1, 2)

        # Project to target dimension
        features = self.projection(features)  # [B, T', D]

        return features


if __name__ == '__main__':
    print("Testing Multimodal Fusion Module...")

    # Test parameters
    batch_size = 4
    T_v = 360  # 180 seconds @ 2 FPS
    T_a = 180  # 180 seconds @ 1 Hz
    video_dim = 768
    audio_dim = 128
    fusion_dim = 512

    # Create dummy features
    video_feats = torch.randn(batch_size, T_v, video_dim)
    audio_feats = torch.randn(batch_size, T_a, audio_dim)

    print(f"\nInput shapes:")
    print(f"  Video: {video_feats.shape}")
    print(f"  Audio: {audio_feats.shape}")

    # Test fusion module
    fusion = MultimodalFusion(
        video_dim=video_dim,
        audio_dim=audio_dim,
        fusion_dim=fusion_dim,
        num_layers=6,
        num_heads=8
    )

    fused = fusion(video_feats, audio_feats)

    print(f"\n✓ Fusion output shape: {fused.shape}")
    print(f"  Expected: ({batch_size}, {T_v}, {fusion_dim})")

    # Count parameters
    num_params = sum(p.numel() for p in fusion.parameters())
    print(f"\n✓ Fusion module parameters: {num_params:,}")

    # Test video encoder
    print("\n" + "="*60)
    print("Testing Video Encoder...")

    video_frames = torch.randn(batch_size, T_v, 224, 224, 3)
    encoder = VideoEncoder(hidden_dim=video_dim)

    encoded = encoder(video_frames)
    print(f"\n✓ Encoded video shape: {encoded.shape}")
    print(f"  Expected: ({batch_size}, {T_v}, {video_dim})")

    num_params = sum(p.numel() for p in encoder.parameters())
    print(f"\n✓ Video encoder parameters: {num_params:,}")
