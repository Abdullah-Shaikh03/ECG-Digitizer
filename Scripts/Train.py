"""
Train.py - Main Training Script
Trains the Vision Transformer model for ECG digitization
"""

import os
import argparse
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from Model import ECGViTDigitizer, count_parameters
from Dataloader import create_dataloaders
from Losses import get_loss_function


class Config:
    """Training configuration"""
    
    def __init__(self):
        # Paths
        self.train_dir = 'dataset/train'
        self.train_csv = 'train.csv'
        self.val_dir = None  # Set if separate validation set exists
        self.val_csv = None
        
        # Model parameters
        self.output_points = 1024
        self.pretrained = True
        self.freeze_backbone = True
        self.num_freeze_layers = 8
        self.dropout = 0.2
        
        # Training parameters
        self.batch_size = 16
        self.num_epochs = 50
        self.learning_rate = 1e-4
        self.weight_decay = 0.01
        self.val_split = 0.15
        
        # Loss function
        self.loss_fn = 'combined'  # 'mse', 'mae', 'combined', etc.
        
        # Optimizer
        self.optimizer = 'adamw'
        self.scheduler = 'cosine'
        self.warmup_epochs = 5
        
        # Data
        self.image_size = 224
        self.num_workers = 4
        self.use_preprocessed = False
        
        # Checkpointing
        self.checkpoint_dir = 'checkpoints'
        self.log_dir = 'runs/ecg_vit'
        self.save_every = 5  # Save checkpoint every N epochs
        
        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Mixed precision
        self.use_amp = True  # Automatic Mixed Precision
        
        # Early stopping
        self.patience = 10
        self.min_delta = 1e-4


class Trainer:
    """Training orchestrator"""
    
    def __init__(self, config):
        self.config = config
        
        # Create directories
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        os.makedirs(config.log_dir, exist_ok=True)
        
        # Initialize model
        print("\n" + "="*60)
        print("Initializing Model")
        print("="*60)
        self.model = ECGViTDigitizer(
            output_points=config.output_points,
            pretrained=config.pretrained,
            freeze_backbone=config.freeze_backbone,
            num_freeze_layers=config.num_freeze_layers,
            dropout=config.dropout
        )
        self.model = self.model.to(config.device)
        count_parameters(self.model)
        
        # Initialize dataloaders
        print("\n" + "="*60)
        print("Loading Data")
        print("="*60)
        self.train_loader, self.val_loader = create_dataloaders(
            train_dir=config.train_dir,
            train_csv=config.train_csv,
            val_dir=config.val_dir,
            val_csv=config.val_csv,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            image_size=config.image_size,
            output_points=config.output_points,
            val_split=config.val_split,
            use_preprocessed=config.use_preprocessed
        )
        
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        
        # Initialize loss function
        self.criterion = get_loss_function(config.loss_fn)
        print(f"\nLoss function: {config.loss_fn}")
        
        # Initialize optimizer
        if config.optimizer == 'adamw':
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay
            )
        elif config.optimizer == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {config.optimizer}")
        
        # Initialize scheduler
        if config.scheduler == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config.num_epochs,
                eta_min=1e-6
            )
        elif config.scheduler == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=10,
                gamma=0.5
            )
        else:
            self.scheduler = None
        
        # TensorBoard
        self.writer = SummaryWriter(config.log_dir)
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler() if config.use_amp else None
        
        # Save config
        self._save_config()
    
    def _save_config(self):
        """Save training configuration"""
        config_dict = {k: str(v) for k, v in vars(self.config).items()}
        config_path = Path(self.config.checkpoint_dir) / 'config.json'
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        print(f"\nConfig saved to {config_path}")
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        
        running_loss = 0.0
        running_mae = 0.0
        
        pbar = tqdm(
            self.train_loader,
            desc=f'Epoch {self.current_epoch + 1}/{self.config.num_epochs} [Train]'
        )
        
        for batch_idx, (images, labels, metadata) in enumerate(pbar):
            images = images.to(self.config.device)
            labels = labels.to(self.config.device)
            
            # Forward pass with mixed precision
            self.optimizer.zero_grad()
            
            if self.config.use_amp and self.scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                    
                    # Handle combined loss
                    if isinstance(loss, tuple):
                        loss, loss_dict = loss
                        loss_value = loss_dict['total']
                    else:
                        loss_value = loss.item()
                
                # Backward pass with scaling
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                if isinstance(loss, tuple):
                    loss, loss_dict = loss
                    loss_value = loss_dict['total']
                else:
                    loss_value = loss.item()
                
                loss.backward()
                self.optimizer.step()
            
            # Calculate MAE
            with torch.no_grad():
                mae = torch.mean(torch.abs(outputs - labels)).item()
            
            # Update metrics
            running_loss += loss_value
            running_mae += mae
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss_value:.4f}',
                'mae': f'{mae:.4f}'
            })
            
            # Log to TensorBoard
            if batch_idx % 10 == 0:
                global_step = self.current_epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('Train/BatchLoss', loss_value, global_step)
                self.writer.add_scalar('Train/BatchMAE', mae, global_step)
        
        avg_loss = running_loss / len(self.train_loader)
        avg_mae = running_mae / len(self.train_loader)
        
        return avg_loss, avg_mae
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        
        running_loss = 0.0
        running_mae = 0.0
        
        with torch.no_grad():
            pbar = tqdm(
                self.val_loader,
                desc=f'Epoch {self.current_epoch + 1}/{self.config.num_epochs} [Val]'
            )
            
            for images, labels, metadata in pbar:
                images = images.to(self.config.device)
                labels = labels.to(self.config.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                if isinstance(loss, tuple):
                    loss, loss_dict = loss
                    loss_value = loss_dict['total']
                else:
                    loss_value = loss.item()
                
                mae = torch.mean(torch.abs(outputs - labels)).item()
                
                running_loss += loss_value
                running_mae += mae
                
                pbar.set_postfix({
                    'loss': f'{loss_value:.4f}',
                    'mae': f'{mae:.4f}'
                })
        
        avg_loss = running_loss / len(self.val_loader)
        avg_mae = running_mae / len(self.val_loader)
        
        return avg_loss, avg_mae
    
    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': vars(self.config)
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save latest
        latest_path = Path(self.config.checkpoint_dir) / 'latest.pth'
        torch.save(checkpoint, latest_path)
        
        # Save best
        if is_best:
            best_path = Path(self.config.checkpoint_dir) / 'best.pth'
            torch.save(checkpoint, best_path)
            print(f"  ✓ Saved best model (val_loss: {self.best_val_loss:.4f})")
        
        # Save periodic
        if (self.current_epoch + 1) % self.config.save_every == 0:
            epoch_path = Path(self.config.checkpoint_dir) / f'epoch_{self.current_epoch + 1}.pth'
            torch.save(checkpoint, epoch_path)
    
    def load_checkpoint(self, checkpoint_path):
        """Load checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.config.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self):
        """Main training loop"""
        print("\n" + "="*60)
        print("Starting Training")
        print("="*60)
        print(f"Device: {self.config.device}")
        print(f"Mixed Precision: {self.config.use_amp}")
        print(f"Total Epochs: {self.config.num_epochs}")
        print("="*60 + "\n")
        
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_mae = self.train_epoch()
            
            # Validate
            val_loss, val_mae = self.validate()
            
            # Get learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Log to TensorBoard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('MAE/train', train_mae, epoch)
            self.writer.add_scalar('MAE/val', val_mae, epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)
            
            # Print summary
            print(f'\n{"="*60}')
            print(f'Epoch {epoch + 1}/{self.config.num_epochs} Summary:')
            print(f'{"="*60}')
            print(f'Train Loss: {train_loss:.6f} | Train MAE: {train_mae:.6f}')
            print(f'Val Loss:   {val_loss:.6f} | Val MAE:   {val_mae:.6f}')
            print(f'LR: {current_lr:.6f}')
            
            # Check for improvement
            is_best = val_loss < self.best_val_loss - self.config.min_delta
            
            if is_best:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            self.save_checkpoint(is_best=is_best)
            
            # Early stopping
            if self.patience_counter >= self.config.patience:
                print(f'\nEarly stopping triggered after {epoch + 1} epochs')
                print(f'Best validation loss: {self.best_val_loss:.6f}')
                break
            
            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step()
            
            print("="*60 + "\n")
        
        # Training complete
        print("\n" + "="*60)
        print("Training Completed!")
        print("="*60)
        print(f"Best validation loss: {self.best_val_loss:.6f}")
        print(f"Total epochs trained: {self.current_epoch + 1}")
        print(f"Checkpoints saved to: {self.config.checkpoint_dir}")
        print("="*60)
        
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train ECG Digitization Model')
    
    # Data arguments
    parser.add_argument('--train_dir', type=str, default='dataset/train')
    parser.add_argument('--train_csv', type=str, default='dataset/train.csv')
    parser.add_argument('--val_dir', type=str, default=None)
    parser.add_argument('--val_csv', type=str, default=None)
    
    # Model arguments
    parser.add_argument('--output_points', type=int, default=1024)
    parser.add_argument('--no_pretrained', action='store_true')
    parser.add_argument('--no_freeze', action='store_true')
    parser.add_argument('--num_freeze_layers', type=int, default=8)
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--val_split', type=float, default=0.15)
    
    # Loss and optimizer
    parser.add_argument('--loss', type=str, default='combined',
                       choices=['mse', 'mae', 'huber', 'combined', 'shape', 'frequency'])
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['adam', 'adamw'])
    parser.add_argument('--scheduler', type=str, default='cosine', choices=['cosine', 'step', 'none'])
    
    # Other
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--log_dir', type=str, default='runs/ecg_vit')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--no_amp', action='store_true', help='Disable mixed precision')
    
    args = parser.parse_args()
    
    # Create config
    config = Config()
    
    # Update config from args
    config.train_dir = args.train_dir
    config.train_csv = args.train_csv
    config.val_dir = args.val_dir
    config.val_csv = args.val_csv
    config.output_points = args.output_points
    config.pretrained = not args.no_pretrained
    config.freeze_backbone = not args.no_freeze
    config.num_freeze_layers = args.num_freeze_layers
    config.batch_size = args.batch_size
    config.num_epochs = args.num_epochs
    config.learning_rate = args.lr
    config.weight_decay = args.weight_decay
    config.val_split = args.val_split
    config.loss_fn = args.loss
    config.optimizer = args.optimizer
    config.scheduler = args.scheduler if args.scheduler != 'none' else None
    config.num_workers = args.num_workers
    config.checkpoint_dir = args.checkpoint_dir
    config.log_dir = args.log_dir
    config.use_amp = not args.no_amp
    
    # Create trainer
    trainer = Trainer(config)
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()
    
    print("\nTo view training logs, run:")
    print(f"tensorboard --logdir={config.log_dir}")


if __name__ == "__main__":
    main()