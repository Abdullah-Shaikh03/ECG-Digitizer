# ECG Image Digitization Using Vision Transformer

A complete pipeline for digitizing ECG signals from images using Vision Transformer (ViT) with transfer learning.

## 📁 Project Structure

```
project/
        ├── dataset/
        │   ├── train/              # Training images
        │   ├── test/               # Test images
        |   ├── train.csv           # Training metadata
        |   └── test.csv            # Test metadata
        |   Scripts
        │   ├── Model.py            # Vision Transformer architecture
        │   ├── Preprocessor.py     # Image preprocessing (RGB → Binary)
        |   ├── Dataloader.py       # Dataset loading utilities
        │   ├── Losses.py           # Loss functions for time-series regression
        │   ├── Train.py            # Training script
        |   ├── Test.py             # Testing and evaluation script
        |   └── Visualize.py        # Visualization tools 
        ├── checkpoints/            # Model checkpoints (auto-created)
        ├── runs/                   # TensorBoard logs (auto-created)
        └── test_results/           # Test results (auto-created)
```

## 🚀 Quick Start

### 1. Installation

```bash
# Install dependencies
pip install torch torchvision transformers tensorboard
pip install opencv-python pandas numpy matplotlib seaborn
pip install scikit-learn scipy tqdm Pillow
```

### 2. Preprocess Images (Run First!)

Convert RGB images to binary masks before training:

```bash
# Basic preprocessing
python Preprocessor.py \
    --input_dir dataset/train \
    --output_dir dataset/train_preprocessed

# With custom settings
python Preprocessor.py \
    --input_dir dataset/train \
    --output_dir dataset/train_preprocessed \
    --threshold 127 \
    --use_adaptive \
    --kernel_size 2 \
    --num_workers 8

# Verify on sample image first
python Preprocessor.py \
    --input_dir dataset/train \
    --output_dir dataset/train_preprocessed \
    --verify path/to/sample_image.png
```

**Preprocessing Options:**
- `--threshold`: Threshold for binarization (default: 127)
- `--use_adaptive`: Use adaptive thresholding instead of global
- `--no_denoise`: Disable morphological noise removal
- `--kernel_size`: Kernel size for morphological ops (default: 2)
- `--no_invert`: Disable auto-inversion of images
- `--num_workers`: Parallel workers (default: all CPUs)

### 3. Train Model

```bash
# Basic training
python Train.py

# With custom configuration
python Train.py \
    --train_dir dataset/train_preprocessed \
    --train_csv train.csv \
    --batch_size 16 \
    --num_epochs 50 \
    --lr 1e-4 \
    --loss combined \
    --checkpoint_dir checkpoints \
    --log_dir runs/ecg_vit

# Resume from checkpoint
python Train.py --resume checkpoints/latest.pth
```

**Training Options:**
- `--train_dir`: Training data directory
- `--train_csv`: Training metadata CSV
- `--batch_size`: Batch size (default: 16)
- `--num_epochs`: Number of epochs (default: 50)
- `--lr`: Learning rate (default: 1e-4)
- `--loss`: Loss function (mse, mae, huber, combined, shape, frequency)
- `--optimizer`: Optimizer (adam, adamw)
- `--scheduler`: LR scheduler (cosine, step, none)
- `--no_pretrained`: Train from scratch (not recommended)
- `--no_freeze`: Don't freeze backbone layers
- `--num_freeze_layers`: Number of layers to freeze (default: 8)
- `--no_amp`: Disable mixed precision training

### 4. Monitor Training

In a separate terminal:

```bash
tensorboard --logdir=runs/ecg_vit
```

Then open http://localhost:6006 in your browser.

### 5. Test Model

```bash
python Test.py \
    --checkpoint checkpoints/best.pth \
    --test_dir dataset/test \
    --test_csv test.csv \
    --output_dir test_results
```

This generates:
- `metrics.json`: All evaluation metrics
- `predictions.npy`: Model predictions
- `targets.npy`: Ground truth values
- `metadata.csv`: Sample metadata
- `prediction_samples.png`: Sample predictions visualization
- `error_analysis.png`: Error distribution analysis
- `correlation_analysis.png`: Correlation metrics
- `evaluation_report.txt`: Complete text report

### 6. Visualize Results

```bash
# Visualize dataset distribution
python Visualize.py dataset \
    --csv train.csv \
    --output dataset_distribution.png

# Visualize preprocessing
python Visualize.py preprocess \
    --image path/to/ecg_image.png \
    --output preprocessing_pipeline.png

# Compare preprocessing methods
python Visualize.py preprocess \
    --image path/to/ecg_image.png \
    --compare \
    --output preprocessing_comparison.png

# Visualize training history
python Visualize.py training \
    --log_dir runs/ecg_vit \
    --output training_history.png

# Visualize predictions
python Visualize.py predictions \
    --predictions test_results/predictions.npy \
    --targets test_results/targets.npy \
    --output predictions_viz.png \
    --num_samples 6

# Visualize error heatmap
python Visualize.py predictions \
    --predictions test_results/predictions.npy \
    --targets test_results/targets.npy \
    --heatmap \
    --output error_heatmap.png
```

## 📊 Model Architecture

### Vision Transformer (ViT)
- **Backbone**: Pre-trained google/vit-base-patch16-224
- **Input**: 224×224×3 images (binary mask repeated to 3 channels)
- **Encoder**: 12 transformer layers (768-dim embeddings)
- **Regression Head**: 768 → 1024 → 2048 → OUTPUT_POINTS

### Transfer Learning Strategy
- Freeze first 8 transformer layers
- Fine-tune last 4 layers + regression head
- ~85M total parameters, ~15M trainable

## 🎯 Loss Functions

Available loss functions (`--loss` parameter):

1. **mse**: Mean Squared Error (default for regression)
2. **mae**: Mean Absolute Error (robust to outliers)
3. **huber**: Huber Loss (combines MSE and MAE)
4. **combined**: Combines MSE, MAE, shape, and frequency losses
5. **shape**: Emphasizes signal shape (derivatives)
6. **frequency**: Frequency domain loss using FFT
7. **pearson**: Maximizes correlation
8. **snr**: Signal-to-Noise Ratio loss
9. **adaptive**: Transitions from MAE to MSE during training

**Recommendation**: Use `combined` for best results.

## 📈 Evaluation Metrics

The test script calculates:

- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **R²** (R-squared score)
- **Pearson Correlation** (with p-value)
- **SNR** (Signal-to-Noise Ratio in dB)
- **Per-sample statistics** (mean and std of errors)

## 💡 Tips and Best Practices

### Preprocessing
1. **Always preprocess before training** - Reduces computational load and improves performance
2. **Verify preprocessing** - Use `--verify` flag to check on sample images
3. **Use adaptive thresholding** for varying image qualities
4. **Keep morphological operations** - They help remove noise

### Training
1. **Start with pretrained weights** - Much faster convergence
2. **Use combined loss** - Better captures signal characteristics
3. **Enable mixed precision** - 2x faster training on GPU
4. **Monitor TensorBoard** - Watch for overfitting (val/train loss ratio)
5. **Use early stopping** - Training stops if no improvement for 10 epochs

### Data
1. **Normalize images** - Already handled by dataloader
2. **Minimal augmentation** - Only horizontal flip (10% chance)
3. **Batch size** - Increase if you have more GPU memory
4. **Validation split** - Default 15% works well

### Hyperparameters
```python
# Recommended settings
batch_size = 16          # Increase to 32 if GPU allows
learning_rate = 1e-4     # Good default for ViT fine-tuning
weight_decay = 0.01      # Prevents overfitting
num_epochs = 50          # Usually converges by epoch 30-40
num_freeze_layers = 8    # Freeze more if less data
```

## 🔧 Advanced Usage

### Custom Model Configuration

```python
from Model import ECGViTDigitizer

model = ECGViTDigitizer(
    output_points=1024,       # Number of output points
    pretrained=True,          # Use pretrained weights
    freeze_backbone=True,     # Freeze early layers
    num_freeze_layers=8,      # Number of layers to freeze
    dropout=0.2,             # Dropout rate
    hidden_dims=[1024, 2048]  # Regression head dimensions
)
```

### Multi-Lead ECG

```python
from Model import MultiLeadECGViT

model = MultiLeadECGViT(
    num_leads=12,                    # Standard 12-lead ECG
    output_points_per_lead=1024,
    shared_backbone=True             # Share weights across leads
)
```

### Custom Loss Function

```python
from Losses import CombinedLoss

criterion = CombinedLoss(
    mse_weight=1.0,      # Weight for MSE
    mae_weight=0.5,      # Weight for MAE
    shape_weight=0.3,    # Weight for shape loss
    freq_weight=0.2      # Weight for frequency loss
)
```

### Custom Data Loading

```python
from Dataloader import ECGImageDataset, get_transforms

transform = get_transforms('train', image_size=224)

dataset = ECGImageDataset(
    data_dir='dataset/train',
    csv_file='train.csv',
    transform=transform,
    mode='train',
    output_points=1024,
    use_preprocessed=True,    # Use preprocessed images
    lead_name='II'            # Load specific lead only
)
```

## 🐛 Troubleshooting

### Out of Memory
```bash
# Reduce batch size
python Train.py --batch_size 8

# Or disable mixed precision
python Train.py --no_amp
```

### Slow Training
```bash
# Increase workers
python Train.py --num_workers 8

# Enable mixed precision (if disabled)
python Train.py  # AMP enabled by default
```

### Poor Performance
1. Check preprocessing: `python Visualize.py preprocess --image sample.png`
2. Verify data quality: `python Visualize.py dataset --csv train.csv`
3. Monitor training: `tensorboard --logdir=runs/ecg_vit`
4. Try different loss: `python Train.py --loss combined`
5. Unfreeze more layers: `python Train.py --num_freeze_layers 4`

### Model Not Learning
1. **Check learning rate**: Try `--lr 5e-5` or `--lr 2e-4`
2. **Check data**: Verify preprocessing visualization
3. **Unfreeze backbone**: `python Train.py --no_freeze`
4. **Try different optimizer**: `python Train.py --optimizer adam`

## 📝 Complete Workflow Example

```bash
# 1. Preprocess training data
python Preprocessor.py \
    --input_dir dataset/train \
    --output_dir dataset/train_preprocessed \
    --num_workers 8

# 2. Preprocess test data
python Preprocessor.py \
    --input_dir dataset/test \
    --output_dir dataset/test_preprocessed \
    --num_workers 8

# 3. Visualize dataset
python Visualize.py dataset --csv train.csv

# 4. Train model
python Train.py \
    --train_dir dataset/train_preprocessed \
    --batch_size 16 \
    --num_epochs 50 \
    --loss combined

# 5. Monitor training (in separate terminal)
tensorboard --logdir=runs/ecg_vit

# 6. Visualize training progress
python Visualize.py training --log_dir runs/ecg_vit

# 7. Test model
python Test.py \
    --checkpoint checkpoints/best.pth \
    --test_dir dataset/test_preprocessed \
    --test_csv test.csv

# 8. Visualize results
python Visualize.py predictions \
    --predictions test_results/predictions.npy \
    --targets test_results/targets.npy \
    --num_samples 10
```

## 📚 File Descriptions

### Core Scripts

- **Model.py**: Vision Transformer architecture
  - `ECGViTDigitizer`: Main single-lead model
  - `MultiLeadECGViT`: Multi-lead ECG model
  - `ECGViTWithAuxiliaryTasks`: Model with auxiliary tasks

- **Preprocessor.py**: Image preprocessing
  - Converts RGB to binary masks
  - Parallel processing support
  - Verification tools

- **Dataloader.py**: Data loading
  - `ECGImageDataset`: Single-lead dataset
  - `MultiLeadECGDataset`: Multi-lead dataset
  - Automatic ground truth extraction

- **Losses.py**: Loss functions
  - Point-wise losses (MSE, MAE, Huber)
  - Shape-based losses
  - Frequency domain losses
  - Combined loss

- **Train.py**: Training pipeline
  - Full training loop
  - TensorBoard logging
  - Checkpointing
  - Early stopping

- **Test.py**: Evaluation
  - Comprehensive metrics
  - Prediction saving
  - Visualization generation

- **Visualize.py**: Visualization tools
  - Dataset analysis
  - Preprocessing visualization
  - Training history
  - Prediction analysis

## 🎓 Citation

If you use this code in your research, please cite:

```bibtex
@article{dosovitskiy2021vit,
  title={An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale},
  author={Dosovitskiy, Alexey and Beyer, Lucas and Kolesnikov, Alexander and others},
  journal={ICLR},
  year={2021}
}
```

## 📄 License

This project is provided for educational and research purposes.

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Better ground truth extraction methods
- More sophisticated augmentation
- Multi-lead synchronization
- Real-time inference optimization
- Support for different ECG formats

---

**Need help?** Check the visualization outputs and TensorBoard logs to diagnose issues!