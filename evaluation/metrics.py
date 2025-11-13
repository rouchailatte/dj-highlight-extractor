"""
Evaluation metrics for DJ highlight extraction
Integer-aware IoU, mAP, Recall@K
"""

import numpy as np
import torch
from typing import List, Dict, Tuple


def calculate_iou(pred: Dict, gt: Dict, fps: float = 2.0) -> float:
    """
    Calculate IoU with integer timestamp handling

    Args:
        pred: Dict with 'center', 'width' (in frame units or seconds)
        gt: Dict with 'start', 'end' (in seconds, integers)
        fps: Frames per second for conversion

    Returns:
        float: IoU value [0, 1]
    """
    # Convert prediction from frame units to seconds
    if 'center' in pred and 'width' in pred:
        pred_center = float(pred['center'])
        pred_width = float(pred['width'])
        pred_start = pred_center - pred_width / 2
        pred_end = pred_center + pred_width / 2
    else:
        pred_start = float(pred['start'])
        pred_end = float(pred['end'])

    # Ground truth is already in seconds (integers)
    gt_start = int(gt['start'])
    gt_end = int(gt['end'])

    # Calculate intersection
    inter_start = max(pred_start, gt_start)
    inter_end = min(pred_end, gt_end)
    inter = max(0, inter_end - inter_start)

    # Calculate union
    pred_duration = pred_end - pred_start
    gt_duration = gt_end - gt_start
    union = pred_duration + gt_duration - inter

    return inter / union if union > 0 else 0.0


def calculate_map(
    predictions: List[Dict],
    ground_truths: List[Dict],
    iou_thresholds: List[float] = [0.5, 0.7]
) -> Dict[str, float]:
    """
    Calculate mean Average Precision at multiple IoU thresholds

    Args:
        predictions: List of prediction dicts (sorted by confidence, descending)
            Each dict: {'center': float, 'width': float, 'confidence': float}
        ground_truths: List of ground truth dicts
            Each dict: {'start': int, 'end': int}
        iou_thresholds: List of IoU thresholds to evaluate

    Returns:
        dict: {f"mAP@{threshold}": value}
    """
    if len(ground_truths) == 0:
        return {f"mAP@{t}": 0.0 for t in iou_thresholds}

    if len(predictions) == 0:
        return {f"mAP@{t}": 0.0 for t in iou_thresholds}

    results = {}

    for iou_thresh in iou_thresholds:
        # For each ground truth, find best matching prediction
        matched_gts = set()
        ap_scores = []

        for i, gt in enumerate(ground_truths):
            best_iou = 0.0
            best_pred_idx = -1

            for j, pred in enumerate(predictions):
                if j in matched_gts:
                    continue

                iou = calculate_iou(pred, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_pred_idx = j

            # Check if match exceeds threshold
            if best_iou >= iou_thresh and best_pred_idx != -1:
                ap_scores.append(1.0)
                matched_gts.add(best_pred_idx)
            else:
                ap_scores.append(0.0)

        # Average precision
        results[f"mAP@{iou_thresh}"] = np.mean(ap_scores) if ap_scores else 0.0

    return results


def calculate_recall_at_k(
    predictions: List[Dict],
    ground_truths: List[Dict],
    k: int = 5,
    iou_threshold: float = 0.5
) -> float:
    """
    Calculate Recall@K: Is ground truth in top-K predictions?

    Args:
        predictions: List of prediction dicts (sorted by confidence, descending)
        ground_truths: List of ground truth dicts
        k: Number of top predictions to consider
        iou_threshold: IoU threshold for match

    Returns:
        float: Recall@K value [0, 1]
    """
    if len(ground_truths) == 0:
        return 0.0

    if len(predictions) == 0:
        return 0.0

    top_k_preds = predictions[:k]

    matches = 0
    for gt in ground_truths:
        for pred in top_k_preds:
            if calculate_iou(pred, gt) >= iou_threshold:
                matches += 1
                break  # Found match, move to next GT

    recall = matches / len(ground_truths)
    return recall


def calculate_duration_mae(predictions: List[Dict], ground_truths: List[Dict]) -> float:
    """
    Mean Absolute Error for predicted durations

    Args:
        predictions: List of prediction dicts
        ground_truths: List of ground truth dicts

    Returns:
        float: Mean absolute error in seconds
    """
    if len(predictions) == 0 or len(ground_truths) == 0:
        return 0.0

    errors = []

    for pred in predictions:
        pred_width = float(pred['width'])

        # Find closest ground truth
        min_error = float('inf')
        for gt in ground_truths:
            gt_width = gt['end'] - gt['start']
            error = abs(pred_width - gt_width)
            if error < min_error:
                min_error = error

        errors.append(min_error)

    return np.mean(errors) if errors else 0.0


def predictions_to_dict_format(
    centers: torch.Tensor,
    widths: torch.Tensor,
    confidences: torch.Tensor,
    segment_duration: float = 180.0,
    fps: float = 2.0
) -> List[Dict]:
    """
    Convert model predictions to dict format for evaluation

    Args:
        centers: [N] predicted centers (in frame units)
        widths: [N] predicted widths (in frame units)
        confidences: [N] confidence scores
        segment_duration: Segment duration in seconds
        fps: Frames per second

    Returns:
        List of prediction dicts
    """
    predictions = []

    for i in range(len(centers)):
        # Convert from frame units to seconds
        center_sec = float(centers[i]) * (segment_duration / (segment_duration * fps))
        width_sec = float(widths[i]) * (segment_duration / (segment_duration * fps))

        predictions.append({
            'center': center_sec,
            'width': width_sec,
            'confidence': float(confidences[i]),
            'start': center_sec - width_sec / 2,
            'end': center_sec + width_sec / 2
        })

    # Sort by confidence (descending)
    predictions.sort(key=lambda x: x['confidence'], reverse=True)

    return predictions


def evaluate_batch(
    predictions: Dict[str, torch.Tensor],
    targets: List[Dict],
    segment_duration: float = 180.0,
    fps: float = 2.0
) -> Dict[str, float]:
    """
    Evaluate a batch of predictions

    Args:
        predictions: Model predictions dict with keys 'centers', 'widths', 'confidences'
        targets: List of target dicts (one per batch item)
        segment_duration: Segment duration in seconds
        fps: Frames per second

    Returns:
        dict: Evaluation metrics
    """
    batch_size = predictions['centers'].size(0)

    all_metrics = {
        'mAP@0.3': [],
        'mAP@0.5': [],
        'mAP@0.7': [],
        'Recall@1': [],
        'Recall@5': [],
        'Duration_MAE': [],
        'Center_MAE': []
    }

    for i in range(batch_size):
        # Convert predictions to dict format
        # Convert confidences (logits) to probabilities for evaluation
        conf_probs = torch.sigmoid(predictions['confidences'][i])
        preds = predictions_to_dict_format(
            predictions['centers'][i],
            predictions['widths'][i],
            conf_probs,
            segment_duration=segment_duration,
            fps=fps
        )

        # Convert targets to dict format
        num_gt = targets[i]['num_highlights']
        if num_gt == 0:
            continue

        gts = []
        for j in range(num_gt):
            gts.append({
                'start': int(targets[i]['centers'][j] - targets[i]['widths'][j] / 2),
                'end': int(targets[i]['centers'][j] + targets[i]['widths'][j] / 2)
            })

        # Calculate metrics
        map_scores_3_5_7 = calculate_map(preds, gts, iou_thresholds=[0.3, 0.5, 0.7])
        recall_1 = calculate_recall_at_k(preds, gts, k=1, iou_threshold=0.5)
        recall_5 = calculate_recall_at_k(preds, gts, k=5, iou_threshold=0.5)
        duration_mae = calculate_duration_mae(preds, gts)

        # Center MAE: for each GT, take closest predicted center
        center_errors = []
        for gt in gts:
            gt_center = (gt['start'] + gt['end']) / 2.0
            if len(preds) == 0:
                continue
            best = min(abs(p['center'] - gt_center) for p in preds)
            center_errors.append(best)
        center_mae = float(np.mean(center_errors)) if center_errors else 0.0

        all_metrics['mAP@0.3'].append(map_scores_3_5_7['mAP@0.3'])
        all_metrics['mAP@0.5'].append(map_scores_3_5_7['mAP@0.5'])
        all_metrics['mAP@0.7'].append(map_scores_3_5_7['mAP@0.7'])
        all_metrics['Recall@1'].append(recall_1)
        all_metrics['Recall@5'].append(recall_5)
        all_metrics['Duration_MAE'].append(duration_mae)
        all_metrics['Center_MAE'].append(center_mae)

    # Average across batch
    results = {}
    for key, values in all_metrics.items():
        results[key] = np.mean(values) if values else 0.0

    return results


class MetricsTracker:
    """Track metrics across multiple batches"""

    def __init__(self):
        self.metrics = {
            'mAP@0.5': [],
            'mAP@0.7': [],
            'Recall@5': [],
            'Duration_MAE': []
        }

    def update(self, batch_metrics: Dict[str, float]):
        """Add batch metrics"""
        for key, value in batch_metrics.items():
            if key in self.metrics:
                self.metrics[key].append(value)

    def get_average(self) -> Dict[str, float]:
        """Get average metrics across all batches"""
        results = {}
        for key, values in self.metrics.items():
            results[key] = np.mean(values) if values else 0.0
        return results

    def reset(self):
        """Reset all metrics"""
        for key in self.metrics:
            self.metrics[key] = []


if __name__ == '__main__':
    print("Testing Evaluation Metrics...")

    # Create dummy predictions
    predictions = [
        {'center': 90, 'width': 60, 'confidence': 0.9},
        {'center': 150, 'width': 55, 'confidence': 0.8},
        {'center': 210, 'width': 65, 'confidence': 0.7}
    ]

    # Create dummy ground truths
    ground_truths = [
        {'start': 60, 'end': 120},   # Should match first prediction
        {'start': 125, 'end': 175},  # Should match second prediction
    ]

    print("\nPredictions:")
    for i, pred in enumerate(predictions):
        print(f"  {i+1}. Center={pred['center']}s, Width={pred['width']}s, Conf={pred['confidence']:.2f}")

    print("\nGround Truths:")
    for i, gt in enumerate(ground_truths):
        print(f"  {i+1}. Start={gt['start']}s, End={gt['end']}s")

    # Calculate IoU
    print("\n" + "="*60)
    print("IoU Calculations:")
    print("="*60)
    for i, pred in enumerate(predictions):
        for j, gt in enumerate(ground_truths):
            iou = calculate_iou(pred, gt)
            print(f"  Pred {i+1} vs GT {j+1}: IoU = {iou:.3f}")

    # Calculate mAP
    print("\n" + "="*60)
    print("mAP Scores:")
    print("="*60)
    map_scores = calculate_map(predictions, ground_truths)
    for key, value in map_scores.items():
        print(f"  {key}: {value:.3f}")

    # Calculate Recall@K
    print("\n" + "="*60)
    print("Recall@K:")
    print("="*60)
    for k in [1, 3, 5]:
        recall = calculate_recall_at_k(predictions, ground_truths, k=k)
        print(f"  Recall@{k}: {recall:.3f}")

    # Calculate Duration MAE
    print("\n" + "="*60)
    print("Duration MAE:")
    print("="*60)
    mae = calculate_duration_mae(predictions, ground_truths)
    print(f"  MAE: {mae:.2f} seconds")

    # Test with torch tensors
    print("\n" + "="*60)
    print("Testing with PyTorch tensors:")
    print("="*60)

    batch_size = 2
    num_queries = 10

    pred_centers = torch.randn(batch_size, num_queries) * 100 + 90
    pred_widths = torch.randn(batch_size, num_queries) * 10 + 60
    pred_confidences = torch.rand(batch_size, num_queries)

    targets = [
        {
            'centers': torch.tensor([90.0, 150.0]),
            'widths': torch.tensor([60.0, 55.0]),
            'labels': torch.tensor([1.0, 1.0]),
            'num_highlights': 2
        },
        {
            'centers': torch.tensor([120.0]),
            'widths': torch.tensor([50.0]),
            'labels': torch.tensor([1.0]),
            'num_highlights': 1
        }
    ]

    predictions_dict = {
        'centers': pred_centers,
        'widths': pred_widths,
        'confidences': pred_confidences
    }

    batch_metrics = evaluate_batch(predictions_dict, targets)

    print("\n✓ Batch evaluation:")
    for key, value in batch_metrics.items():
        print(f"  {key}: {value:.3f}")
