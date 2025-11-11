"""
Detection Head for Highlight Temporal Localization
DETR-style decoder with learnable queries for moment detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class DetectionHead(nn.Module):
    """
    DETR-style detection head for temporal highlight localization

    Args:
        hidden_dim: Feature dimension (default 512)
        num_queries: Number of learnable queries (default 10)
        num_layers: Number of decoder layers (default 6)
        num_heads: Number of attention heads (default 8)
        dropout: Dropout rate (default 0.1)
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        num_queries: int = 10,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_queries = num_queries

        # Learnable object queries
        self.queries = nn.Embedding(num_queries, hidden_dim)
        nn.init.normal_(self.queries.weight, std=0.02)

        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # Prediction heads
        self.center_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.width_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()  # Ensure positive width
        )

        self.saliency_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # Output [0, 1]
        )

        # Additional classification head (highlight vs background)
        self.class_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)  # [background, highlight]
        )

    def forward(self, fused_feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            fused_feats: [B, T, D] fused multimodal features

        Returns:
            dict: Predictions with keys:
                - centers: [B, num_queries] predicted centers (in seconds)
                - widths: [B, num_queries] predicted widths (in seconds)
                - confidences: [B, num_queries] saliency scores [0, 1]
                - class_logits: [B, num_queries, 2] classification logits
        """
        B, T, D = fused_feats.shape

        # Expand queries for batch
        queries = self.queries.weight.unsqueeze(0).expand(B, -1, -1)  # [B, num_queries, D]

        # Decode (cross-attention between queries and features)
        decoded = self.decoder(queries, fused_feats)  # [B, num_queries, D]

        # Predict center, width, saliency
        centers = self.center_head(decoded).squeeze(-1)       # [B, num_queries]
        widths = self.width_head(decoded).squeeze(-1)         # [B, num_queries]
        confidences = self.saliency_head(decoded).squeeze(-1) # [B, num_queries]
        class_logits = self.class_head(decoded)               # [B, num_queries, 2]

        # Post-process centers (apply sigmoid and scale to segment duration)
        # Centers are predicted as normalized [0, 1] and then scaled
        centers = torch.sigmoid(centers) * T  # Scale to [0, T] frames

        # Widths are already positive from softplus, scale to reasonable range
        widths = widths * 2.0  # Scale factor (tunable)

        return {
            'centers': centers,
            'widths': widths,
            'confidences': confidences,
            'class_logits': class_logits
        }


def compute_giou_loss(pred_centers: torch.Tensor, pred_widths: torch.Tensor,
                      gt_centers: torch.Tensor, gt_widths: torch.Tensor) -> torch.Tensor:
    """
    Compute Generalized IoU loss for temporal segments

    Args:
        pred_centers: [N] predicted centers
        pred_widths: [N] predicted widths
        gt_centers: [N] ground truth centers
        gt_widths: [N] ground truth widths

    Returns:
        torch.Tensor: GIoU loss (scalar)
    """
    # Convert center-width to start-end
    pred_start = pred_centers - pred_widths / 2
    pred_end = pred_centers + pred_widths / 2
    gt_start = gt_centers - gt_widths / 2
    gt_end = gt_centers + gt_widths / 2

    # Intersection
    inter_start = torch.maximum(pred_start, gt_start)
    inter_end = torch.minimum(pred_end, gt_end)
    inter = torch.clamp(inter_end - inter_start, min=0)

    # Union
    union = (pred_end - pred_start) + (gt_end - gt_start) - inter

    # IoU
    iou = inter / (union + 1e-6)

    # Enclosing box
    enclose_start = torch.minimum(pred_start, gt_start)
    enclose_end = torch.maximum(pred_end, gt_end)
    enclose = enclose_end - enclose_start

    # GIoU
    giou = iou - (enclose - union) / (enclose + 1e-6)

    # GIoU loss (1 - GIoU)
    loss = 1 - giou

    return loss.mean()


def compute_width_prior_loss(pred_widths: torch.Tensor,
                              target_width: float = 60.0,
                              sigma: float = 5.0) -> torch.Tensor:
    """
    Compute width prior loss to bias predictions toward 60-second segments

    Uses Gaussian prior: p(width) ~ N(60, 5)

    Args:
        pred_widths: [N] predicted widths
        target_width: Target width (default 60 seconds)
        sigma: Standard deviation (default 5 seconds)

    Returns:
        torch.Tensor: Width prior loss (scalar)
    """
    # Negative log-likelihood of Gaussian
    loss = 0.5 * ((pred_widths - target_width) / sigma) ** 2

    return loss.mean()


def focal_loss(inputs: torch.Tensor, targets: torch.Tensor,
               alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    """
    Focal loss for addressing class imbalance

    Args:
        inputs: [N] predicted probabilities [0, 1]
        targets: [N] target labels [0, 1]
        alpha: Weighting factor (default 0.25)
        gamma: Focusing parameter (default 2.0)

    Returns:
        torch.Tensor: Focal loss (scalar)
    """
    bce = F.binary_cross_entropy(inputs, targets, reduction='none')
    pt = torch.exp(-bce)
    focal = alpha * (1 - pt) ** gamma * bce

    return focal.mean()


def compute_detection_loss(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    segment_duration: float = 180.0,
    lambda_loc: float = 2.0,
    lambda_saliency: float = 1.0,
    lambda_giou: float = 1.0,
    lambda_width_prior: float = 0.3,
    lambda_class: float = 1.0
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute total detection loss with all components

    Args:
        predictions: Model predictions dict
        targets: Ground truth targets dict (list of dicts for batch)
        segment_duration: Segment duration in seconds (for normalization)
        lambda_*: Loss weights

    Returns:
        tuple: (total_loss, loss_dict)
    """
    # Handle batched targets
    if isinstance(targets, list):
        # Flatten batch of targets
        all_pred_centers = []
        all_pred_widths = []
        all_pred_confidences = []
        all_gt_centers = []
        all_gt_widths = []
        all_gt_labels = []

        batch_size = predictions['centers'].size(0)
        num_queries = predictions['centers'].size(1)

        for i, target in enumerate(targets):
            num_gt = target['num_highlights']

            if num_gt > 0:
                # Normalize ground truth to frame units
                gt_centers_norm = target['centers'] * (predictions['centers'].size(1) / segment_duration)
                gt_widths_norm = target['widths'] * (predictions['centers'].size(1) / segment_duration)

                # Match predictions to ground truths (simple: use first N queries)
                for j in range(min(num_gt, num_queries)):
                    all_pred_centers.append(predictions['centers'][i, j])
                    all_pred_widths.append(predictions['widths'][i, j])
                    all_pred_confidences.append(predictions['confidences'][i, j])

                    all_gt_centers.append(gt_centers_norm[j] if j < num_gt else gt_centers_norm[0])
                    all_gt_widths.append(gt_widths_norm[j] if j < num_gt else gt_widths_norm[0])
                    all_gt_labels.append(target['labels'][j] if j < num_gt else 0.0)

        if len(all_pred_centers) == 0:
            # No positive samples in batch
            return torch.tensor(0.0, device=predictions['centers'].device), {'total': 0.0}

        pred_centers = torch.stack(all_pred_centers)
        pred_widths = torch.stack(all_pred_widths)
        pred_confidences = torch.stack(all_pred_confidences)
        gt_centers = torch.stack(all_gt_centers)
        gt_widths = torch.stack(all_gt_widths)
        gt_labels = torch.stack(all_gt_labels)
    else:
        # Single target
        pred_centers = predictions['centers'].flatten()
        pred_widths = predictions['widths'].flatten()
        pred_confidences = predictions['confidences'].flatten()
        gt_centers = targets['centers']
        gt_widths = targets['widths']
        gt_labels = targets['labels']

    # L1 localization loss
    loss_loc = F.l1_loss(pred_centers, gt_centers) + F.l1_loss(pred_widths, gt_widths)

    # Saliency loss (focal loss)
    loss_saliency = focal_loss(pred_confidences, gt_labels)

    # GIoU loss
    loss_giou = compute_giou_loss(pred_centers, pred_widths, gt_centers, gt_widths)

    # Width prior loss (convert back to seconds)
    pred_widths_sec = pred_widths * (segment_duration / predictions['centers'].size(1))
    loss_width_prior = compute_width_prior_loss(pred_widths_sec, target_width=60.0, sigma=5.0)

    # Classification loss (optional, for background vs highlight)
    # Skipping for now as we focus on saliency

    # Total loss
    total_loss = (
        lambda_loc * loss_loc +
        lambda_saliency * loss_saliency +
        lambda_giou * loss_giou +
        lambda_width_prior * loss_width_prior
    )

    loss_dict = {
        'total': total_loss.item(),
        'localization': loss_loc.item(),
        'saliency': loss_saliency.item(),
        'giou': loss_giou.item(),
        'width_prior': loss_width_prior.item()
    }

    return total_loss, loss_dict


if __name__ == '__main__':
    print("Testing Detection Head...")

    # Test parameters
    batch_size = 4
    T = 360  # 180 seconds @ 2 FPS
    hidden_dim = 512
    num_queries = 10

    # Create dummy fused features
    fused_feats = torch.randn(batch_size, T, hidden_dim)

    print(f"\nInput shape: {fused_feats.shape}")

    # Test detection head
    head = DetectionHead(
        hidden_dim=hidden_dim,
        num_queries=num_queries,
        num_layers=6,
        num_heads=8
    )

    predictions = head(fused_feats)

    print(f"\n✓ Detection output shapes:")
    print(f"  Centers: {predictions['centers'].shape}")
    print(f"  Widths: {predictions['widths'].shape}")
    print(f"  Confidences: {predictions['confidences'].shape}")
    print(f"  Class logits: {predictions['class_logits'].shape}")

    # Create dummy targets
    targets = [
        {
            'centers': torch.tensor([90.0, 150.0]),
            'widths': torch.tensor([60.0, 55.0]),
            'labels': torch.tensor([1.0, 1.0]),
            'num_highlights': 2
        }
        for _ in range(batch_size)
    ]

    # Test loss computation
    loss, loss_dict = compute_detection_loss(predictions, targets, segment_duration=180.0)

    print(f"\n✓ Loss computation:")
    print(f"  Total loss: {loss.item():.4f}")
    for key, value in loss_dict.items():
        if key != 'total':
            print(f"  {key}: {value:.4f}")

    # Count parameters
    num_params = sum(p.numel() for p in head.parameters())
    print(f"\n✓ Detection head parameters: {num_params:,}")
