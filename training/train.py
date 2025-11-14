"""
Training script for DJ Highlight Model
Includes BF16 mixed precision, gradient clipping, and early stopping
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
import os
import sys
import time
from typing import Dict, Optional
import argparse

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.full_model import DJHighlightModel
from models.detection_head import compute_detection_loss
from evaluation.metrics import evaluate_batch, MetricsTracker
from data.django_loader import load_training_data, create_splits
from data.dataset import DJHighlightDataset, collate_fn
from training.samplers import BalancedBatchSampler


class Trainer:
    """
    Trainer for DJ Highlight Model

    Args:
        model: DJ Highlight Model
        train_loader: Training data loader
        val_loader: Validation data loader
        lr: Learning rate
        weight_decay: Weight decay for AdamW
        device: Training device
        use_amp: Use automatic mixed precision (BF16)
        log_dir: Directory for tensorboard logs
        checkpoint_dir: Directory for model checkpoints
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        device: str = 'cuda',
        use_amp: bool = True,
        log_dir: str = 'logs',
        checkpoint_dir: str = 'checkpoints',
        max_train_batches: Optional[int] = None,
        max_val_batches: Optional[int] = None
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.use_amp = use_amp

        # Optimizer with param groups: lower LR for backbones
        backbone_params = []
        head_params = []
        if hasattr(self.model, 'named_parameters'):
            for name, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                if name.startswith('video_encoder') or name.startswith('audio_encoder'):
                    backbone_params.append(p)
                else:
                    head_params.append(p)
        else:
            head_params = list(self.model.parameters())

        if len(backbone_params) == 0:
            # Fallback: single group
            self.optimizer = torch.optim.AdamW(head_params, lr=lr, weight_decay=weight_decay)
            for pg in self.optimizer.param_groups:
                pg['initial_lr'] = lr
        else:
            self.optimizer = torch.optim.AdamW(
                [
                    {'params': backbone_params, 'lr': lr * 0.1},
                    {'params': head_params, 'lr': lr},
                ],
                weight_decay=weight_decay
            )
            # Record initial lr per group
            for pg in self.optimizer.param_groups:
                pg['initial_lr'] = pg['lr']

        # Learning rate scheduler (cosine annealing)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=50,
            eta_min=1e-6
        )

        # Mixed precision scaler
        if use_amp:
            self.scaler = GradScaler('cuda')
        else:
            self.scaler = None

        # Logging
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)

        self.writer = SummaryWriter(log_dir)
        self.checkpoint_dir = checkpoint_dir

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_map = 0.0
        self.patience_counter = 0
        self.max_train_batches = max_train_batches
        self.max_val_batches = max_val_batches

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()

        epoch_losses = {
            'total': [],
            'localization': [],
            'saliency': [],
            'giou': [],
            'width_prior': []
        }

        for batch_idx, batch in enumerate(self.train_loader):
            # Move to device
            video = batch['video'].to(self.device)
            audio = batch['audio'].to(self.device)
            targets = batch['targets']

            # Forward pass with mixed precision
            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast(self.device, dtype=torch.bfloat16):
                    predictions = self.model(video, audio)
                    # Loss scheduling
                    if self.epoch < 3:
                        loss, loss_dict = compute_detection_loss(
                            predictions, targets,
                            lambda_center=4.0,
                            lambda_width=0.5,
                            lambda_giou=0.0,
                            lambda_width_prior=0.05,
                            match_metric='center'
                        )
                    else:
                        loss, loss_dict = compute_detection_loss(
                            predictions, targets,
                            lambda_center=2.0,
                            lambda_width=1.0,
                            lambda_giou=1.0,
                            lambda_width_prior=0.1,
                            match_metric='iou'
                        )

                # Backward pass
                self.scaler.scale(loss).backward()

                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                predictions = self.model(video, audio)
                if self.epoch < 3:
                    loss, loss_dict = compute_detection_loss(
                        predictions, targets,
                        lambda_center=4.0,
                        lambda_width=0.5,
                        lambda_giou=0.0,
                        lambda_width_prior=0.05,
                        match_metric='center'
                    )
                else:
                    loss, loss_dict = compute_detection_loss(
                        predictions, targets,
                        lambda_center=2.0,
                        lambda_width=1.0,
                        lambda_giou=1.0,
                        lambda_width_prior=0.1,
                        match_metric='iou'
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            # Log losses
            for key, value in loss_dict.items():
                if key in epoch_losses:
                    epoch_losses[key].append(value)

            # Log to tensorboard
            if batch_idx % 10 == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                for key, value in loss_dict.items():
                    if key != 'total':
                        self.writer.add_scalar(f'train/{key}', value, self.global_step)

            self.global_step += 1

            # Print progress
            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}/{len(self.train_loader)}: Loss = {loss.item():.4f}")

            # Optional cap for debug runs
            if self.max_train_batches is not None and (batch_idx + 1) >= self.max_train_batches:
                break

        # Average epoch losses
        epoch_metrics = {}
        for key, values in epoch_losses.items():
            if values:
                epoch_metrics[f'train_{key}'] = sum(values) / len(values)

        return epoch_metrics

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate on validation set"""
        self.model.eval()

        metrics_tracker = MetricsTracker()
        val_losses = []

        for batch_idx, batch in enumerate(self.val_loader):
            # Move to device
            video = batch['video'].to(self.device)
            audio = batch['audio'].to(self.device)
            targets = batch['targets']

            # Forward pass
            if self.use_amp:
                with autocast(self.device, dtype=torch.bfloat16):
                    predictions = self.model(video, audio)
                    loss, loss_dict = compute_detection_loss(predictions, targets)
            else:
                predictions = self.model(video, audio)
                loss, loss_dict = compute_detection_loss(predictions, targets)

            val_losses.append(loss.item())

            # Calculate evaluation metrics
            batch_metrics = evaluate_batch(predictions, targets)
            metrics_tracker.update(batch_metrics)

            # Optional cap for debug runs
            if self.max_val_batches is not None and (batch_idx + 1) >= self.max_val_batches:
                break

        # Average metrics
        val_metrics = metrics_tracker.get_average()
        val_metrics['val_loss'] = sum(val_losses) / len(val_losses) if val_losses else 0.0

        return val_metrics

    def train(
        self,
        num_epochs: int = 50,
        patience: int = 10,
        min_delta: float = 0.001,
        early_stop_warmup_epochs: int = 5,
        freeze_epochs: int = 10,
        warmup_lr_epochs: int = 2
    ):
        """
        Train the model

        Args:
            num_epochs: Maximum number of epochs
            patience: Early stopping patience
            min_delta: Minimum improvement for early stopping
        """
        print("\n" + "="*60)
        print("STARTING TRAINING")
        print("="*60)
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.use_amp} (BF16)")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print(f"Epochs: {num_epochs}")
        print(f"Early stopping patience: {patience}")
        print("="*60)

        # Stage 1: freeze backbone for stability
        if hasattr(self.model, 'freeze_backbone'):
            self.model.freeze_backbone()

        for epoch in range(num_epochs):
            self.epoch = epoch
            epoch_start = time.time()

            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"{'='*60}")

            # Unfreeze after freeze window
            if epoch == freeze_epochs and hasattr(self.model, 'unfreeze_all'):
                self.model.unfreeze_all()

            # LR warmup (epoch-level) per param group
            if epoch < warmup_lr_epochs:
                for pg in self.optimizer.param_groups:
                    base = pg.get('initial_lr', pg['lr'])
                    warmup_lr = (1e-5) + (base - 1e-5) * float(epoch + 1) / float(warmup_lr_epochs)
                    pg['lr'] = warmup_lr

            # Train
            train_metrics = self.train_epoch()

            # Validate
            print("\nValidating...")
            val_metrics = self.validate()

            epoch_time = time.time() - epoch_start

            # Print metrics
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1} Summary ({epoch_time:.1f}s)")
            print(f"{'='*60}")
            print("Training:")
            for key, value in train_metrics.items():
                print(f"  {key}: {value:.4f}")

            print("\nValidation:")
            for key, value in val_metrics.items():
                print(f"  {key}: {value:.4f}")

            # Log to tensorboard
            for key, value in val_metrics.items():
                self.writer.add_scalar(f'val/{key}', value, epoch)

            self.writer.add_scalar('lr', self.optimizer.param_groups[0]['lr'], epoch)

            # Early stopping check
            val_map = val_metrics.get('mAP@0.5', 0.0)

            if epoch < early_stop_warmup_epochs:
                # Track best but don't count patience
                if val_map > self.best_val_map:
                    self.best_val_map = val_map
                    self.save_checkpoint('best_model.pth')
                    print(f"\n✓ (Warmup) Best model so far! mAP@0.5 = {val_map:.4f}")
                print(f"\nWarmup epoch {epoch+1}/{early_stop_warmup_epochs} — skipping early-stopping counter")
            else:
                if val_map > self.best_val_map + min_delta:
                    self.best_val_map = val_map
                    self.patience_counter = 0
                    # Save best checkpoint
                    self.save_checkpoint('best_model.pth')
                    print(f"\n✓ New best model saved! mAP@0.5 = {val_map:.4f}")
                else:
                    self.patience_counter += 1
                    print(f"\nNo improvement. Patience: {self.patience_counter}/{patience}")

                    if self.patience_counter >= patience:
                        print("\n✗ Early stopping triggered")
                        break

            # Save periodic checkpoint
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth')

            # Step scheduler (after LR warmup window)
            if epoch >= warmup_lr_epochs:
                self.scheduler.step()

        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)
        print(f"Best validation mAP@0.5: {self.best_val_map:.4f}")

        self.writer.close()

    def save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        checkpoint_path = os.path.join(self.checkpoint_dir, filename)

        torch.save({
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_map': self.best_val_map,
            'global_step': self.global_step
        }, checkpoint_path)

    def load_checkpoint(self, filename: str):
        """Load model checkpoint"""
        checkpoint_path = os.path.join(self.checkpoint_dir, filename)

        if not os.path.exists(checkpoint_path):
            print(f"Checkpoint not found: {checkpoint_path}")
            return

        # Load checkpoint (handle PyTorch 2.6+ weights_only default)
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
            # Older torch without weights_only kwarg
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_map = checkpoint['best_val_map']
        self.global_step = checkpoint['global_step']

        print(f"✓ Loaded checkpoint from epoch {self.epoch}")

    def load_model_only(self, checkpoint_path: str, reset_best: bool = True):
        """Load only the model weights from a checkpoint, keep new optimizer/scheduler.

        Args:
            checkpoint_path: path to checkpoint file
            reset_best: if True, reset best_val_map to 0.0 to allow new improvements
        """
        if not os.path.exists(checkpoint_path):
            print(f"Model checkpoint not found: {checkpoint_path}")
            return

        try:
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(checkpoint_path, map_location=self.device)
        state = ckpt.get('model_state_dict', ckpt)
        self.model.load_state_dict(state)
        if reset_best:
            self.best_val_map = 0.0
            self.patience_counter = 0
        print(f"✓ Loaded model weights from: {checkpoint_path}")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train DJ Highlight Model')
    parser.add_argument('--debug-small', action='store_true', help='Run a quick sanity training on a small subset')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs to train')
    parser.add_argument('--max-train-videos', type=int, default=None, help='Max number of train videos in debug mode')
    parser.add_argument('--max-val-videos', type=int, default=None, help='Max number of val videos in debug mode')
    parser.add_argument('--max-train-batches', type=int, default=None, help='Max train batches per epoch in debug mode')
    parser.add_argument('--max-val-batches', type=int, default=None, help='Max val batches per epoch in debug mode')
    parser.add_argument('--num-workers', type=int, default=None, help='DataLoader workers (override)')
    parser.add_argument('--resume-model', type=str, default=None, help='Path to checkpoint to load model weights from')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--freeze-epochs', type=int, default=10, help='Epochs to keep backbone frozen')
    parser.add_argument('--warmup-lr-epochs', type=int, default=2, help='LR warmup epochs')
    parser.add_argument('--earlystop-warmup', type=int, default=5, help='Epochs to skip early-stop counting')
    args = parser.parse_args()

    print("Loading data...")

    # Load data
    data = load_training_data(verify_files=False, verify_specs=False)

    if len(data) < 10:
        print(f"ERROR: Not enough data ({len(data)} videos). Need at least 10.")
        return

    # Create splits
    train_data, val_data, test_data = create_splits(data)

    if args.debug_small:
        # Default small sizes if not provided
        mtv = args.max_train_videos if args.max_train_videos is not None else 30
        mvv = args.max_val_videos if args.max_val_videos is not None else 10
        train_data = train_data[:mtv]
        val_data = val_data[:mvv]

    print(f"\nCreating datasets...")
    print(f"  Train: {len(train_data)} videos")
    print(f"  Val: {len(val_data)} videos")
    print(f"  Test: {len(test_data)} videos")

    # Create datasets
    train_dataset = DJHighlightDataset(
        train_data,
        segment_duration=180,
        segment_overlap=60,
        augment=True,
        cache_features=True,
        cache_dir='cache/train',
        center_crop_video=True
    )

    val_dataset = DJHighlightDataset(
        val_data,
        segment_duration=180,
        segment_overlap=60,
        augment=False,
        cache_features=True,
        cache_dir='cache/val',
        center_crop_video=True
    )

    # Create data loaders
    # Num workers heuristic
    effective_num_workers = args.num_workers if args.num_workers is not None else (0 if args.debug_small else 4)

    train_batch_size = 2
    train_sampler = BalancedBatchSampler(train_dataset, batch_size=train_batch_size, drop_last=False)
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=effective_num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        persistent_workers=(effective_num_workers > 0)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=2,  # Reduced for 12GB VRAM with 3D CNN
        shuffle=False,
        num_workers=effective_num_workers,  # Parallel data loading with pre-cached features
        collate_fn=collate_fn,
        pin_memory=True,
        persistent_workers=(effective_num_workers > 0)  # Keep workers alive between epochs
    )

    # Create model
    print("\nInitializing model...")
    model = DJHighlightModel(
        video_dim=768,
        audio_dim=128,
        fusion_dim=512,
        num_queries=10,
        use_video_encoder=True
    )

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=1e-4,
        weight_decay=1e-4,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        use_amp=torch.cuda.is_available(),
        log_dir='logs',
        checkpoint_dir='checkpoints',
        max_train_batches=(args.max_train_batches if args.debug_small else None),
        max_val_batches=(args.max_val_batches if args.debug_small else None)
    )

    # Optionally resume model weights
    if args.resume_model:
        trainer.load_model_only(args.resume_model, reset_best=True)

    # Train
    debug_epochs = 2 if args.debug_small and args.epochs is None else args.epochs
    trainer.train(
        num_epochs=(debug_epochs if debug_epochs is not None else 50),
        patience=args.patience,
        early_stop_warmup_epochs=args.earlystop_warmup,
        freeze_epochs=args.freeze_epochs,
        warmup_lr_epochs=args.warmup_lr_epochs,
    )


if __name__ == '__main__':
    main()
