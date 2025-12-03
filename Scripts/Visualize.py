"""
Visualize.py - Visualization Tools
Comprehensive visualization suite for ECG digitization pipeline
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150


class DatasetVisualizer:
    """Visualize dataset statistics and distributions"""
    
    @staticmethod
    def plot_dataset_distribution(csv_file, save_path='dataset_distribution.png'):
        """Plot dataset distribution statistics"""
        df = pd.read_csv(csv_file)
        
        fig = plt.figure(figsize=(16, 10))
        
        # Sampling frequency distribution
        ax1 = plt.subplot(2, 3, 1)
        fs_counts = df['fs'].value_counts().sort_index()
        ax1.bar(fs_counts.index, fs_counts.values, color='skyblue', edgecolor='black')
        ax1.set_title('Sampling Frequency Distribution', fontweight='bold', fontsize=12)
        ax1.set_xlabel('Sampling Frequency (Hz)')
        ax1.set_ylabel('Count')
        ax1.grid(axis='y', alpha=0.3)
        
        # Signal length distribution
        ax2 = plt.subplot(2, 3, 2)
        sig_len_counts = df['sig_len'].value_counts().sort_index()
        ax2.bar(sig_len_counts.index, sig_len_counts.values, color='lightcoral', edgecolor='black')
        ax2.set_title('Signal Length Distribution', fontweight='bold', fontsize=12)
        ax2.set_xlabel('Signal Length (samples)')
        ax2.set_ylabel('Count')
        ax2.grid(axis='y', alpha=0.3)
        
        # Duration distribution (sig_len / fs)
        ax3 = plt.subplot(2, 3, 3)
        df['duration'] = df['sig_len'] / df['fs']
        ax3.hist(df['duration'], bins=30, color='lightgreen', edgecolor='black')
        ax3.set_title('Signal Duration Distribution', fontweight='bold', fontsize=12)
        ax3.set_xlabel('Duration (seconds)')
        ax3.set_ylabel('Count')
        ax3.grid(axis='y', alpha=0.3)
        
        # Sampling freq vs signal length scatter
        ax4 = plt.subplot(2, 3, 4)
        ax4.scatter(df['fs'], df['sig_len'], alpha=0.5, s=20)
        ax4.set_title('Sampling Freq vs Signal Length', fontweight='bold', fontsize=12)
        ax4.set_xlabel('Sampling Frequency (Hz)')
        ax4.set_ylabel('Signal Length (samples)')
        ax4.grid(True, alpha=0.3)
        
        # Summary statistics table
        ax5 = plt.subplot(2, 3, 5)
        ax5.axis('off')
        stats_text = f"""
        Dataset Summary Statistics
        
        Total Records: {len(df)}
        
        Sampling Frequency:
          Min: {df['fs'].min()} Hz
          Max: {df['fs'].max()} Hz
          Mean: {df['fs'].mean():.1f} Hz
          Median: {df['fs'].median():.1f} Hz
        
        Signal Length:
          Min: {df['sig_len'].min()} samples
          Max: {df['sig_len'].max()} samples
          Mean: {df['sig_len'].mean():.1f} samples
          Median: {df['sig_len'].median():.1f} samples
        
        Duration:
          Min: {df['duration'].min():.2f} s
          Max: {df['duration'].max():.2f} s
          Mean: {df['duration'].mean():.2f} s
          Median: {df['duration'].median():.2f} s
        """
        ax5.text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center',
                family='monospace')
        
        # Distribution pie chart
        ax6 = plt.subplot(2, 3, 6)
        fs_counts.plot(kind='pie', ax=ax6, autopct='%1.1f%%', startangle=90)
        ax6.set_title('Sampling Frequency Proportion', fontweight='bold', fontsize=12)
        ax6.set_ylabel('')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Dataset distribution saved to {save_path}")
        
        return df


class PreprocessingVisualizer:
    """Visualize preprocessing steps"""
    
    @staticmethod
    def visualize_preprocessing_pipeline(image_path, save_path='preprocessing_pipeline.png'):
        """Show complete preprocessing pipeline"""
        # Load image
        original = np.array(Image.open(image_path).convert('RGB'))
        
        # Step 1: Convert to grayscale
        gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
        
        # Step 2: Check if inversion needed
        if gray.mean() > 127:
            gray_inv = 255 - gray
            needs_invert = True
        else:
            gray_inv = gray
            needs_invert = False
        
        # Step 3: Global threshold
        _, binary_global = cv2.threshold(gray_inv, 127, 255, cv2.THRESH_BINARY)
        
        # Step 4: Adaptive threshold
        binary_adaptive = cv2.adaptiveThreshold(
            gray_inv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Step 5: Morphological operations
        kernel = np.ones((2, 2), np.uint8)
        binary_morph = cv2.morphologyEx(binary_global, cv2.MORPH_CLOSE, kernel)
        binary_morph = cv2.morphologyEx(binary_morph, cv2.MORPH_OPEN, kernel)
        
        # Visualize
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        axes[0, 0].imshow(original)
        axes[0, 0].set_title('1. Original RGB Image', fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(gray, cmap='gray')
        axes[0, 1].set_title('2. Grayscale', fontweight='bold')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(gray_inv, cmap='gray')
        title = '3. Inverted' if needs_invert else '3. No Inversion Needed'
        axes[0, 2].set_title(title, fontweight='bold')
        axes[0, 2].axis('off')
        
        axes[1, 0].imshow(binary_global, cmap='gray')
        axes[1, 0].set_title('4. Global Threshold', fontweight='bold')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(binary_adaptive, cmap='gray')
        axes[1, 1].set_title('5. Adaptive Threshold', fontweight='bold')
        axes[1, 1].axis('off')
        
        axes[1, 2].imshow(binary_morph, cmap='gray')
        axes[1, 2].set_title('6. Morphological Ops (Final)', fontweight='bold')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Preprocessing pipeline saved to {save_path}")
    
    @staticmethod
    def compare_preprocessing_methods(
        image_path,
        save_path='preprocessing_comparison.png'
    ):
        """Compare different preprocessing methods"""
        original = np.array(Image.open(image_path).convert('RGB'))
        gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
        
        if gray.mean() > 127:
            gray = 255 - gray
        
        # Different methods
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, fixed_127 = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        _, fixed_100 = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
        adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        axes[0, 0].imshow(original)
        axes[0, 0].set_title('Original', fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(gray, cmap='gray')
        axes[0, 1].set_title('Grayscale (Inverted)', fontweight='bold')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(otsu, cmap='gray')
        axes[0, 2].set_title('Otsu Threshold', fontweight='bold')
        axes[0, 2].axis('off')
        
        axes[1, 0].imshow(fixed_127, cmap='gray')
        axes[1, 0].set_title('Fixed Threshold (127)', fontweight='bold')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(fixed_100, cmap='gray')
        axes[1, 1].set_title('Fixed Threshold (100)', fontweight='bold')
        axes[1, 1].axis('off')
        
        axes[1, 2].imshow(adaptive, cmap='gray')
        axes[1, 2].set_title('Adaptive Threshold', fontweight='bold')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Method comparison saved to {save_path}")


class TrainingVisualizer:
    """Visualize training progress"""
    
    @staticmethod
    def plot_training_history(log_dir, save_path='training_history.png'):
        """Plot training history from TensorBoard logs"""
        try:
            from tensorboard.backend.event_processing import event_accumulator
            
            ea = event_accumulator.EventAccumulator(log_dir)
            ea.Reload()
            
            # Extract scalars
            scalars = {}
            for tag in ea.Tags()['scalars']:
                scalars[tag] = [(s.step, s.value) for s in ea.Scalars(tag)]
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # Loss
            if 'Loss/train' in scalars and 'Loss/val' in scalars:
                train_loss = scalars['Loss/train']
                val_loss = scalars['Loss/val']
                
                axes[0, 0].plot([x[0] for x in train_loss], [x[1] for x in train_loss],
                              label='Train', linewidth=2)
                axes[0, 0].plot([x[0] for x in val_loss], [x[1] for x in val_loss],
                              label='Validation', linewidth=2)
                axes[0, 0].set_title('Loss Over Epochs', fontweight='bold', fontsize=12)
                axes[0, 0].set_xlabel('Epoch')
                axes[0, 0].set_ylabel('Loss')
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)
            
            # MAE
            if 'MAE/train' in scalars and 'MAE/val' in scalars:
                train_mae = scalars['MAE/train']
                val_mae = scalars['MAE/val']
                
                axes[0, 1].plot([x[0] for x in train_mae], [x[1] for x in train_mae],
                              label='Train', linewidth=2)
                axes[0, 1].plot([x[0] for x in val_mae], [x[1] for x in val_mae],
                              label='Validation', linewidth=2)
                axes[0, 1].set_title('MAE Over Epochs', fontweight='bold', fontsize=12)
                axes[0, 1].set_xlabel('Epoch')
                axes[0, 1].set_ylabel('MAE')
                axes[0, 1].legend()
                axes[0, 1].grid(True, alpha=0.3)
            
            # Learning Rate
            if 'LearningRate' in scalars:
                lr = scalars['LearningRate']
                axes[1, 0].plot([x[0] for x in lr], [x[1] for x in lr],
                              linewidth=2, color='green')
                axes[1, 0].set_title('Learning Rate Schedule', fontweight='bold', fontsize=12)
                axes[1, 0].set_xlabel('Epoch')
                axes[1, 0].set_ylabel('Learning Rate')
                axes[1, 0].set_yscale('log')
                axes[1, 0].grid(True, alpha=0.3)
            
            # Overfitting indicator
            if 'Loss/train' in scalars and 'Loss/val' in scalars:
                train_loss_vals = [x[1] for x in train_loss]
                val_loss_vals = [x[1] for x in val_loss]
                ratio = [v / t if t > 0 else 1 for t, v in zip(train_loss_vals, val_loss_vals)]
                
                axes[1, 1].plot(range(len(ratio)), ratio, linewidth=2, color='red')
                axes[1, 1].axhline(y=1.0, color='black', linestyle='--', alpha=0.5)
                axes[1, 1].set_title('Val/Train Loss Ratio', fontweight='bold', fontsize=12)
                axes[1, 1].set_xlabel('Epoch')
                axes[1, 1].set_ylabel('Ratio')
                axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"Training history saved to {save_path}")
            
        except Exception as e:
            print(f"Error plotting training history: {e}")


class PredictionVisualizer:
    """Visualize model predictions"""
    
    @staticmethod
    def plot_predictions(
        predictions_file,
        targets_file,
        num_samples=6,
        save_path='predictions_visualization.png'
    ):
        """Plot prediction vs ground truth samples"""
        predictions = np.load(predictions_file)
        targets = np.load(targets_file)
        
        # Select random samples
        indices = np.random.choice(len(predictions), num_samples, replace=False)
        
        fig, axes = plt.subplots(num_samples // 2, 2, figsize=(14, 3 * (num_samples // 2)))
        axes = axes.flatten()
        
        for i, idx in enumerate(indices):
            pred = predictions[idx]
            target = targets[idx]
            
            # Calculate metrics for this sample
            mae = np.mean(np.abs(pred - target))
            mse = np.mean((pred - target) ** 2)
            corr = np.corrcoef(pred, target)[0, 1]
            
            axes[i].plot(target, label='Ground Truth', linewidth=2, alpha=0.8)
            axes[i].plot(pred, label='Prediction', linewidth=2, alpha=0.8, linestyle='--')
            axes[i].set_title(
                f'Sample {idx} | MAE: {mae:.4f} | MSE: {mse:.4f} | Corr: {corr:.4f}',
                fontsize=10
            )
            axes[i].set_xlabel('Time Point')
            axes[i].set_ylabel('Amplitude')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Prediction visualization saved to {save_path}")
    
    @staticmethod
    def plot_error_heatmap(
        predictions_file,
        targets_file,
        num_samples=50,
        save_path='error_heatmap.png'
    ):
        """Plot error heatmap over time and samples"""
        predictions = np.load(predictions_file)
        targets = np.load(targets_file)
        
        # Calculate errors
        errors = np.abs(predictions - targets)
        
        # Select random samples
        if len(errors) > num_samples:
            indices = np.random.choice(len(errors), num_samples, replace=False)
            errors_subset = errors[indices]
        else:
            errors_subset = errors
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        im = ax.imshow(errors_subset, aspect='auto', cmap='hot', interpolation='nearest')
        ax.set_title('Absolute Error Heatmap (Samples x Time)', fontweight='bold', fontsize=14)
        ax.set_xlabel('Time Point')
        ax.set_ylabel('Sample Index')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Absolute Error', rotation=270, labelpad=20)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Error heatmap saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize ECG Digitization Pipeline')
    
    subparsers = parser.add_subparsers(dest='command', help='Visualization command')
    
    # Dataset visualization
    dataset_parser = subparsers.add_parser('dataset', help='Visualize dataset distribution')
    dataset_parser.add_argument('--csv', type=str, required=True)
    dataset_parser.add_argument('--output', type=str, default='dataset_distribution.png')
    
    # Preprocessing visualization
    preprocess_parser = subparsers.add_parser('preprocess', help='Visualize preprocessing')
    preprocess_parser.add_argument('--image', type=str, required=True)
    preprocess_parser.add_argument('--output', type=str, default='preprocessing.png')
    preprocess_parser.add_argument('--compare', action='store_true',
                                   help='Compare different methods')
    
    # Training visualization
    training_parser = subparsers.add_parser('training', help='Visualize training history')
    training_parser.add_argument('--log_dir', type=str, required=True)
    training_parser.add_argument('--output', type=str, default='training_history.png')
    
    # Prediction visualization
    prediction_parser = subparsers.add_parser('predictions', help='Visualize predictions')
    prediction_parser.add_argument('--predictions', type=str, required=True)
    prediction_parser.add_argument('--targets', type=str, required=True)
    prediction_parser.add_argument('--output', type=str, default='predictions.png')
    prediction_parser.add_argument('--num_samples', type=int, default=6)
    prediction_parser.add_argument('--heatmap', action='store_true')
    
    args = parser.parse_args()
    
    if args.command == 'dataset':
        DatasetVisualizer.plot_dataset_distribution(args.csv, args.output)
    
    elif args.command == 'preprocess':
        if args.compare:
            PreprocessingVisualizer.compare_preprocessing_methods(args.image, args.output)
        else:
            PreprocessingVisualizer.visualize_preprocessing_pipeline(args.image, args.output)
    
    elif args.command == 'training':
        TrainingVisualizer.plot_training_history(args.log_dir, args.output)
    
    elif args.command == 'predictions':
        if args.heatmap:
            PredictionVisualizer.plot_error_heatmap(
                args.predictions, args.targets, save_path=args.output
            )
        else:
            PredictionVisualizer.plot_predictions(
                args.predictions, args.targets,
                num_samples=args.num_samples, save_path=args.output
            )
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()