"""
Detection Head for Highlight Temporal Localization
DETR-style decoder with learnable queries for moment detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List
try:
    from scipy.optimize import linear_sum_assignment  # type: ignore
except Exception:
    linear_sum_assignment = None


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

        # Saliency head outputs logits (no Sigmoid). Use Sigmoid only at eval time.
        self.saliency_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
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
                - centers: [B, num_queries] predicted centers (in frames 0..T)
                - widths: [B, num_queries] predicted widths (in frames)
                - confidences: [B, num_queries] saliency logits (apply Sigmoid for probs)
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
        confidences = self.saliency_head(decoded).squeeze(-1) # [B, num_queries] logits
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
               alpha: float = 0.25, gamma: float = 2.0,
               reduction: str = 'mean') -> torch.Tensor:
    """
    Focal loss for addressing class imbalance (logits version, autocast-safe)

    Args:
        inputs: [N] logits (pre-sigmoid)
        targets: [N] target labels [0, 1]
        alpha: Weighting factor (default 0.25)
        gamma: Focusing parameter (default 2.0)

    Returns:
        torch.Tensor: Focal loss (scalar)
    """
    # BCE with logits is numerically stable and autocast-safe
    bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
    p = torch.sigmoid(inputs)
    p_t = p * targets + (1 - p) * (1 - targets)
    focal = alpha * (1 - p_t).pow(gamma) * bce
    if reduction == 'none':
        return focal
    elif reduction == 'sum':
        return focal.sum()
    else:
        return focal.mean()


def compute_detection_loss(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    segment_duration: float = 180.0,
    fps: float = 2.0,
    lambda_center: float = 2.0,
    lambda_width: float = 1.0,
    lambda_saliency: float = 1.0,
    lambda_giou: float = 1.0,
    lambda_width_prior: float = 0.1,
    match_metric: str = 'iou',
    ignore_window_sec: float = 30.0
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute total detection loss with all components.

    All regression losses are computed in seconds (not frames) to
    match the target annotation units and evaluation metrics.

    Args:
        predictions: Model predictions dict
        targets: Ground truth targets dict (list of dicts for batch)
        segment_duration: Segment duration in seconds
        fps: Frames per second used for video features (frames → seconds)
        lambda_*: Loss weights

    Returns:
        tuple: (total_loss, loss_dict)
    """
    # Helper to compute pairwise IoU between predicted (centers,widths in sec) and GT
    def pairwise_iou_1d(pred_c: torch.Tensor, pred_w: torch.Tensor,
                        gt_c: torch.Tensor, gt_w: torch.Tensor) -> torch.Tensor:
        # pred_c [P], pred_w [P], gt_c [G], gt_w [G]
        ps = pred_c.unsqueeze(1) - pred_w.unsqueeze(1) / 2
        pe = pred_c.unsqueeze(1) + pred_w.unsqueeze(1) / 2
        gs = gt_c.unsqueeze(0) - gt_w.unsqueeze(0) / 2
        ge = gt_c.unsqueeze(0) + gt_w.unsqueeze(0) / 2
        inter_s = torch.maximum(ps, gs)
        inter_e = torch.minimum(pe, ge)
        inter = torch.clamp(inter_e - inter_s, min=0)
        union = (pe - ps) + (ge - gs) - inter
        return inter / (union + 1e-6)

    assert isinstance(targets, list), "Targets must be a list of per-sample dicts"

    batch_size = predictions['centers'].size(0)
    num_queries = predictions['centers'].size(1)

    pos_pred_c_sec: List[torch.Tensor] = []
    pos_pred_w_sec: List[torch.Tensor] = []
    pos_pred_conf: List[torch.Tensor] = []
    pos_gt_c: List[torch.Tensor] = []
    pos_gt_w: List[torch.Tensor] = []
    pos_gt_labels: List[torch.Tensor] = []
    neg_conf: List[torch.Tensor] = []

    for i in range(batch_size):
        centers_frames = predictions['centers'][i]  # [Q]
        widths_frames = predictions['widths'][i]    # [Q]
        conf_logits = predictions['confidences'][i] # [Q]

        # Convert to seconds
        centers_sec = centers_frames / fps
        widths_sec = widths_frames / fps

        tgt = targets[i]
        num_gt = int(tgt['num_highlights'])
        if num_gt <= 0:
            # No positives in this sample: treat all queries as negatives for saliency
            neg_conf.append(conf_logits)
            continue

        gt_centers = tgt['centers'].to(device=centers_sec.device, dtype=centers_sec.dtype)
        gt_widths = tgt['widths'].to(device=centers_sec.device, dtype=centers_sec.dtype)
        gt_labels = tgt['labels'].to(device=centers_sec.device, dtype=centers_sec.dtype)

        # Build matching cost matrix [Q, G] (lower is better)
        if match_metric == 'center':
            center_dist = torch.cdist(centers_sec.view(-1, 1), gt_centers.view(-1, 1), p=1)
            width_dist = torch.cdist(widths_sec.view(-1, 1), gt_widths.view(-1, 1), p=1)
            cost = (center_dist / 60.0) + 0.1 * (width_dist / 60.0)
        else:
            iou_mat = pairwise_iou_1d(centers_sec, widths_sec, gt_centers, gt_widths)
            center_dist = torch.cdist(centers_sec.view(-1, 1), gt_centers.view(-1, 1), p=1)
            width_dist = torch.cdist(widths_sec.view(-1, 1), gt_widths.view(-1, 1), p=1)
            cost = (1.0 - iou_mat) + 0.2 * (center_dist / 60.0) + 0.1 * (width_dist / 60.0)

        # Hungarian matching when available; fallback to greedy on cost
        matched_q = set()
        matched_g = set()
        if linear_sum_assignment is not None:
            c_np = cost.detach().cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(c_np)
            for q_i, g_i in zip(row_ind, col_ind):
                q_i = int(q_i); g_i = int(g_i)
                if q_i in matched_q or g_i in matched_g:
                    continue
                matched_q.add(q_i)
                matched_g.add(g_i)
                pos_pred_c_sec.append(centers_sec[q_i])
                pos_pred_w_sec.append(widths_sec[q_i])
                pos_pred_conf.append(conf_logits[q_i])
                pos_gt_c.append(gt_centers[g_i])
                pos_gt_w.append(gt_widths[g_i])
                pos_gt_labels.append(gt_labels[g_i])
        else:
            for _ in range(min(num_queries, num_gt)):
                mask = cost.clone()
                if matched_q:
                    idx = torch.tensor(list(matched_q), device=mask.device)
                    mask[idx, :] = float('inf')
                if matched_g:
                    idx = torch.tensor(list(matched_g), device=mask.device)
                    mask[:, idx] = float('inf')
                min_val, flat_idx = torch.min(mask.view(-1), dim=0)
                if not torch.isfinite(min_val):
                    break
                q = (flat_idx // num_gt).item()
                g = (flat_idx % num_gt).item()
                if q in matched_q or g in matched_g:
                    continue
                matched_q.add(q)
                matched_g.add(g)
                pos_pred_c_sec.append(centers_sec[q])
                pos_pred_w_sec.append(widths_sec[q])
                pos_pred_conf.append(conf_logits[q])
                pos_gt_c.append(gt_centers[g])
                pos_gt_w.append(gt_widths[g])
                pos_gt_labels.append(gt_labels[g])

        # Unmatched queries in positive sample → negatives for saliency
        all_q_idx = set(range(num_queries))
        um_idx = list(all_q_idx - matched_q)
        if len(um_idx) > 0:
            um_idx_t = torch.tensor(um_idx, device=conf_logits.device)
            um_centers = centers_sec[um_idx_t]
            # Compute distance to nearest GT center; ignore near-positives
            dists = torch.cdist(um_centers.unsqueeze(1), gt_centers.unsqueeze(1), p=1).min(dim=1).values
            keep_mask = dists > ignore_window_sec
            if torch.any(keep_mask):
                neg_conf.append(conf_logits[um_idx_t[keep_mask]])

    # Aggregate positives
    if len(pos_pred_c_sec) == 0:
        # Entire batch has no positives → background loss on all queries
        conf = predictions['confidences'].reshape(-1)
        bg = torch.zeros_like(conf, device=conf.device, dtype=conf.dtype)
        loss_neg = focal_loss(conf, bg)
        total_loss = lambda_saliency * loss_neg
        loss_dict = {
            'total': total_loss.item(),
            'localization': 0.0,
            'saliency': loss_neg.item(),
            'giou': 0.0,
            'width_prior': 0.0
        }
        return total_loss, loss_dict

    pred_c_sec = torch.stack(pos_pred_c_sec)
    pred_w_sec = torch.stack(pos_pred_w_sec)
    pred_conf = torch.stack(pos_pred_conf)
    gt_c = torch.stack(pos_gt_c)
    gt_w = torch.stack(pos_gt_w)
    gt_lbl = torch.stack(pos_gt_labels)

    # Localization losses (seconds) with IoU-based weights
    ps = pred_c_sec - pred_w_sec / 2
    pe = pred_c_sec + pred_w_sec / 2
    gs = gt_c - gt_w / 2
    ge = gt_c + gt_w / 2
    inter = torch.clamp(torch.minimum(pe, ge) - torch.maximum(ps, gs), min=0)
    union = (pe - ps) + (ge - gs) - inter
    iou_pair = inter / (union + 1e-6)
    pos_w = iou_pair.clamp(min=0.1).detach()

    l1_center = torch.abs(pred_c_sec - gt_c)
    l1_width = torch.abs(pred_w_sec - gt_w)
    loss_center = (l1_center * pos_w).sum() / (pos_w.sum() + 1e-6)
    loss_width = (l1_width * pos_w).sum() / (pos_w.sum() + 1e-6)
    loss_loc = lambda_center * loss_center + lambda_width * loss_width

    # GIoU loss on matched pairs
    loss_giou = compute_giou_loss(pred_c_sec, pred_w_sec, gt_c, gt_w)

    # Width prior on matched widths (seconds)
    loss_width_prior = compute_width_prior_loss(pred_w_sec, target_width=60.0, sigma=5.0)

    # Saliency: positives
    fl_pos = focal_loss(pred_conf, gt_lbl, reduction='none')
    loss_sal_pos = (fl_pos * pos_w).sum() / (pos_w.sum() + 1e-6)

    # Saliency: negatives (unmatched queries)
    if len(neg_conf) > 0:
        neg = torch.cat(neg_conf)
        # Soft weights for negatives (distance-based)
        # If neg_wts list is empty (all-negative batch), default to ones
        if 'neg_wts' not in locals() or len(neg_wts) == 0:
            wts = torch.ones_like(neg)
        else:
            wts = torch.cat(neg_wts)
        zeros = torch.zeros_like(neg, device=neg.device, dtype=neg.dtype)
        fl_neg = focal_loss(neg, zeros, reduction='none')
        loss_sal_neg = (fl_neg * wts).sum() / (wts.sum() + 1e-6)
        loss_saliency = lambda_saliency * (loss_sal_pos + loss_sal_neg)
        sal_log = (loss_sal_pos + loss_sal_neg).item()
    else:
        loss_saliency = lambda_saliency * loss_sal_pos
        sal_log = loss_sal_pos.item()

    total_loss = loss_loc + loss_saliency + lambda_giou * loss_giou + lambda_width_prior * loss_width_prior

    loss_dict = {
        'total': total_loss.item(),
        'localization': loss_loc.item(),
        'saliency': sal_log,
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
