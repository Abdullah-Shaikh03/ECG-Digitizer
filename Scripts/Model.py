"""
Model.py - Vision Transformer Architecture for ECG Digitization

This module contains the Vision Transformer (ViT) architecture for converting
ECG images to time-series predictions.

Classes:
    - ECGViTDigitizer: Main model for single-lead ECG digitization
    - ECGViTWithAuxiliaryTasks: Extended model with auxiliary tasks
    - MultiLeadECGViT: Model for multi-lead ECG processing

Usage:
    from Model import ECGViTDigitizer
    
    model = ECGViTDigitizer(
        output_points=1024,
        pretrained=True,
        freeze_backbone=True
    )
    
    output = model(images)  # [B, 1024]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTModel, ViTConfig
from typing import Optional, Tuple, List
import warnings
warnings.filterwarnings('ignore')


class ECGViTDigitizer(nn.Module):
    """
    Vision Transformer for ECG Digitization

    Converts ECG images (224x224x3) to time-series predictions.
    Uses pre-trained ViT as backbone with custom regression head.

    Architecture:
        Input: [B, 3, 224, 224] RGB images (binary mask repeated 3x)
        ViT Encoder: 12 transformer layers, 768-dim embeddings
        Regression Head: 768 -> 1024 -> 2048 -> OUTPUT_POINTS
        Output: [B, OUTPUT_POINTS] time-series predictions

    Args:
        output_points (int): Number of time-series points to predict (default: 1024)
        pretrained (bool): Use pre-trained ViT weights (default: True)
        freeze_backbone (bool): Freeze early ViT layers (default: True)
        num_freeze_layers (int): Number of transformer layers to freeze (default: 8)
        dropout (float): Dropout rate in regression head (default: 0.2)
        hidden_dims (list): Hidden dimensions for regression head (default: [1024, 2048])

    Example:
        >>> model = ECGViTDigitizer(output_points=1024, pretrained=True)
        >>> images = torch.randn(4, 3, 224, 224)
        >>> predictions = model(images)
        >>> print(predictions.shape)  # torch.Size([4, 1024])
    """

    def __init__(
        self,
        output_points: int = 1024,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        num_freeze_layers: int = 8,
        dropout: float = 0.2,
        hidden_dims: List[int] = None
    ):
        super(ECGViTDigitizer, self).__init__()

        self.output_points = output_points
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone
        self.num_freeze_layers = num_freeze_layers

        # Default hidden dimensions
        if hidden_dims is None:
            hidden_dims = [1024, 2048]

        # Load Vision Transformer backbone
        if pretrained:
            print("Loading pre-trained ViT (google/vit-base-patch16-224)...")
            self.vit = ViTModel.from_pretrained('google/vit-base-patch16-224')
            print("✓ Pre-trained weights loaded successfully")
        else:
            print("Initializing ViT from scratch...")
            config = ViTConfig(
                image_size=224,
                patch_size=16,
                num_channels=3,
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                intermediate_size=3072,
                hidden_dropout_prob=0.1,
                attention_probs_dropout_prob=0.1,
            )
            self.vit = ViTModel(config)
            print("✓ Model initialized from scratch")

        # Freeze backbone layers if specified
        if freeze_backbone and pretrained:
            self._freeze_layers(num_freeze_layers)

        # Get embedding dimension from ViT config
        self.embedding_dim = self.vit.config.hidden_size  # 768 for base model

        # Build regression head for time-series prediction
        self.regression_head = self._build_regression_head(
            hidden_dims, dropout)

        # Initialize regression head weights
        self._init_regression_head()

        # Store model info
        self.model_info = {
            'backbone': 'ViT-Base-Patch16-224',
            'embedding_dim': self.embedding_dim,
            'output_points': output_points,
            'pretrained': pretrained,
            'frozen_layers': num_freeze_layers if freeze_backbone else 0
        }

    def _freeze_layers(self, num_layers: int):
        """
        Freeze early transformer layers for transfer learning

        Args:
            num_layers: Number of transformer layers to freeze
        """
        print(f"Freezing first {num_layers} transformer layers...")

        # Freeze patch embeddings (always freeze if using pretrained)
        for param in self.vit.embeddings.parameters():
            param.requires_grad = False

        # Freeze specified number of encoder layers
        total_layers = len(self.vit.encoder.layer)
        num_layers = min(num_layers, total_layers)

        for i in range(num_layers):
            for param in self.vit.encoder.layer[i].parameters():
                param.requires_grad = False

        # Count parameters
        trainable = sum(p.numel()
                        for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())

        print(f"✓ Frozen {num_layers}/{total_layers} encoder layers")
        print(
            f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    def _build_regression_head(self, hidden_dims: List[int], dropout: float):
        """
        Build regression head for time-series prediction

        Architecture: Linear -> LayerNorm -> GELU -> Dropout -> ... -> Linear

        Args:
            hidden_dims: List of hidden dimensions
            dropout: Dropout rate

        Returns:
            nn.Sequential: Regression head module
        """
        layers = []

        input_dim = self.embedding_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim

        # Final output layer
        layers.append(nn.Linear(input_dim, self.output_points))

        return nn.Sequential(*layers)

    def _init_regression_head(self):
        """Initialize regression head weights using Xavier initialization"""
        for module in self.regression_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: Input images [B, 3, 224, 224]
            return_attention: Whether to return attention weights (default: False)

        Returns:
            predictions: Time-series predictions [B, output_points]
            attention: (optional) Attention weights from each layer
        """
        # Get ViT features
        outputs = self.vit(
            pixel_values=x,
            output_attentions=return_attention
        )

        # Extract CLS token embedding (first token)
        cls_embedding = outputs.last_hidden_state[:, 0]  # [B, 768]

        # Predict time-series through regression head
        predictions = self.regression_head(cls_embedding)  # [B, output_points]

        if return_attention:
            return predictions, outputs.attentions

        return predictions

    def get_feature_maps(self, x: torch.Tensor) -> dict:
        """
        Extract intermediate feature maps for visualization and analysis

        Args:
            x: Input images [B, 3, 224, 224]

        Returns:
            features: Dictionary containing:
                - 'embeddings': Patch embeddings
                - 'layer_i': Output of transformer layer i
                - 'cls_token': Final CLS token embedding
        """
        features = {}

        # Get patch embeddings
        embeddings = self.vit.embeddings(x)
        features['embeddings'] = embeddings

        # Get features from each transformer layer
        hidden_states = embeddings
        for i, layer in enumerate(self.vit.encoder.layer):
            hidden_states = layer(hidden_states)[0]
            features[f'layer_{i}'] = hidden_states

        # Final CLS token
        features['cls_token'] = hidden_states[:, 0]

        return features

    def unfreeze_layers(self, num_layers: Optional[int] = None):
        """
        Unfreeze layers for fine-tuning

        Args:
            num_layers: Number of layers to unfreeze from the end
                       If None, unfreeze all layers
        """
        if num_layers is None:
            # Unfreeze all layers
            for param in self.parameters():
                param.requires_grad = True
            print("✓ Unfroze all layers")
        else:
            # Unfreeze last num_layers transformer layers
            total_layers = len(self.vit.encoder.layer)
            start_layer = max(0, total_layers - num_layers)

            for i in range(start_layer, total_layers):
                for param in self.vit.encoder.layer[i].parameters():
                    param.requires_grad = True

            print(f"✓ Unfroze last {num_layers} transformer layers")

        # Count trainable parameters
        trainable = sum(p.numel()
                        for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(
            f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    def get_model_info(self) -> dict:
        """Get model configuration information"""
        return self.model_info


class ECGViTWithAuxiliaryTasks(nn.Module):
    """
    Extended ViT model with auxiliary tasks for better feature learning

    Main task: Time-series regression
    Auxiliary task: ECG quality classification (optional)

    The auxiliary task helps the model learn better representations by
    requiring it to also classify ECG quality, which improves overall performance.

    Args:
        output_points (int): Number of time-series points (default: 1024)
        num_quality_classes (int): Number of quality classes (default: 3)
            e.g., Good=0, Medium=1, Poor=2
        pretrained (bool): Use pre-trained weights (default: True)
        dropout (float): Dropout rate (default: 0.2)

    Example:
        >>> model = ECGViTWithAuxiliaryTasks(output_points=1024, num_quality_classes=3)
        >>> images = torch.randn(4, 3, 224, 224)
        >>> predictions, quality_logits = model(images)
        >>> print(predictions.shape, quality_logits.shape)
        # torch.Size([4, 1024]) torch.Size([4, 3])
    """

    def __init__(
        self,
        output_points: int = 1024,
        num_quality_classes: int = 3,
        pretrained: bool = True,
        dropout: float = 0.2
    ):
        super(ECGViTWithAuxiliaryTasks, self).__init__()

        # Main model for time-series prediction
        self.main_model = ECGViTDigitizer(
            output_points=output_points,
            pretrained=pretrained,
            dropout=dropout
        )

        # Auxiliary classification head for ECG quality
        self.quality_classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_quality_classes)
        )

        # Initialize auxiliary head
        for module in self.quality_classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(
        self,
        x: torch.Tensor,
        return_quality: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with auxiliary task

        Args:
            x: Input images [B, 3, 224, 224]
            return_quality: Return quality predictions (default: True)

        Returns:
            predictions: Time-series predictions [B, output_points]
            quality_logits: (optional) Quality classification logits [B, num_classes]
        """
        # Get ViT features
        outputs = self.main_model.vit(pixel_values=x)
        cls_embedding = outputs.last_hidden_state[:, 0]

        # Main task: Time-series prediction
        predictions = self.main_model.regression_head(cls_embedding)

        if return_quality:
            # Auxiliary task: Quality classification
            quality_logits = self.quality_classifier(cls_embedding)
            return predictions, quality_logits

        return predictions, None


class MultiLeadECGViT(nn.Module):
    """
    Multi-lead ECG digitization model

    Processes multiple ECG leads simultaneously (e.g., 12-lead ECG).
    Can use either shared or separate backbones for different leads.

    Args:
        num_leads (int): Number of ECG leads (default: 12)
        output_points_per_lead (int): Points to predict per lead (default: 1024)
        pretrained (bool): Use pre-trained ViT (default: True)
        shared_backbone (bool): Share ViT backbone across leads (default: True)
        dropout (float): Dropout rate (default: 0.2)

    Example:
        >>> model = MultiLeadECGViT(num_leads=12, output_points_per_lead=1024)
        >>> images = torch.randn(4, 12, 3, 224, 224)  # [B, num_leads, C, H, W]
        >>> predictions = model(images)
        >>> print(predictions.shape)  # torch.Size([4, 12, 1024])
    """

    def __init__(
        self,
        num_leads: int = 12,
        output_points_per_lead: int = 1024,
        pretrained: bool = True,
        shared_backbone: bool = True,
        dropout: float = 0.2
    ):
        super(MultiLeadECGViT, self).__init__()

        self.num_leads = num_leads
        self.output_points_per_lead = output_points_per_lead
        self.shared_backbone = shared_backbone

        if shared_backbone:
            # Shared backbone for all leads (parameter efficient)
            print(f"Creating shared backbone for {num_leads} leads...")
            self.backbone = ViTModel.from_pretrained(
                'google/vit-base-patch16-224')

            # Separate regression heads for each lead
            self.lead_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(768, 1024),
                    nn.LayerNorm(1024),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(1024, output_points_per_lead)
                )
                for _ in range(num_leads)
            ])
            print(f"✓ Created {num_leads} lead-specific regression heads")
        else:
            # Separate model for each lead (more capacity but more parameters)
            print(f"Creating separate models for {num_leads} leads...")
            self.lead_models = nn.ModuleList([
                ECGViTDigitizer(
                    output_points=output_points_per_lead,
                    pretrained=pretrained,
                    dropout=dropout
                )
                for _ in range(num_leads)
            ])
            print(f"✓ Created {num_leads} independent models")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for multi-lead ECG

        Args:
            x: Input images [B, num_leads, 3, 224, 224]

        Returns:
            predictions: [B, num_leads, output_points_per_lead]
        """
        batch_size = x.shape[0]
        predictions = []

        if self.shared_backbone:
            # Process each lead with shared backbone
            for lead_idx in range(self.num_leads):
                # Get images for this lead
                lead_images = x[:, lead_idx]  # [B, 3, 224, 224]

                # Get features from shared backbone
                outputs = self.backbone(pixel_values=lead_images)
                cls_embedding = outputs.last_hidden_state[:, 0]

                # Predict time-series for this lead
                lead_pred = self.lead_heads[lead_idx](cls_embedding)
                predictions.append(lead_pred)
        else:
            # Process each lead with separate model
            for lead_idx in range(self.num_leads):
                lead_images = x[:, lead_idx]
                lead_pred = self.lead_models[lead_idx](lead_images)
                predictions.append(lead_pred)

        # Stack predictions [B, num_leads, output_points_per_lead]
        predictions = torch.stack(predictions, dim=1)

        return predictions


def get_model(model_type: str = 'single', **kwargs):
    """
    Factory function to get different model variants

    Args:
        model_type: Type of model ('single', 'auxiliary', 'multi_lead')
        **kwargs: Additional arguments for model initialization

    Returns:
        model: Initialized model

    Example:
        >>> model = get_model('single', output_points=1024, pretrained=True)
        >>> model = get_model('multi_lead', num_leads=12)
    """
    models = {
        'single': ECGViTDigitizer,
        'auxiliary': ECGViTWithAuxiliaryTasks,
        'multi_lead': MultiLeadECGViT
    }

    if model_type not in models:
        raise ValueError(
            f"Unknown model type: {model_type}. Choose from {list(models.keys())}")

    return models[model_type](**kwargs)


def count_parameters(model: nn.Module, verbose: bool = True) -> Tuple[int, int]:
    """
    Count total and trainable parameters in the model

    Args:
        model: PyTorch model
        verbose: Print parameter information (default: True)

    Returns:
        total: Total number of parameters
        trainable: Number of trainable parameters
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if verbose:
        print("\n" + "="*60)
        print("Model Parameters")
        print("="*60)
        print(f"Total parameters:      {total:>15,}")
        print(f"Trainable parameters:  {trainable:>15,}")
        print(f"Frozen parameters:     {total - trainable:>15,}")
        print(f"Trainable ratio:       {100 * trainable / total:>14.2f}%")
        print("="*60 + "\n")

    return total, trainable


# ==================== Testing ====================
if __name__ == "__main__":
    print("="*60)
    print("Testing ECG ViT Digitizer Models")
    print("="*60 + "\n")

    # Test 1: Single-lead model
    print("1. Testing Single-Lead Model")
    print("-" * 60)
    model = ECGViTDigitizer(
        output_points=1024,
        pretrained=True,
        freeze_backbone=True,
        num_freeze_layers=8
    )

    count_parameters(model)

    # Test forward pass
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 224, 224)

    print("Testing forward pass...")
    with torch.no_grad():
        output = model(dummy_input)

    print(f"✓ Input shape:  {dummy_input.shape}")
    print(f"✓ Output shape: {output.shape}")
    print(f"✓ Output range: [{output.min():.3f}, {output.max():.3f}]")

    # Test with attention
    print("\nTesting with attention weights...")
    # Testing with attention weights...
    with torch.no_grad():
        output, attentions = model(dummy_input, return_attention=True)

    if attentions:
        print(f"✓ Number of attention layers: {len(attentions)}")
        print(f"✓ Attention shape (last layer): {attentions[-1].shape}")
    else:
        print("✓ Attentions returned empty (tuple). Your transformer version may not provide attentions, or they were empty.")

    # Test 2: Multi-lead model
    print("\n" + "="*60)
    print("2. Testing Multi-Lead Model")
    print("-" * 60)
    multi_model = MultiLeadECGViT(
        num_leads=12,
        output_points_per_lead=1024,
        shared_backbone=True
    )

    count_parameters(multi_model)

    multi_input = torch.randn(batch_size, 12, 3, 224, 224)

    print("Testing forward pass...")
    with torch.no_grad():
        multi_output = multi_model(multi_input)

    print(f"✓ Input shape:  {multi_input.shape}")
    print(f"✓ Output shape: {multi_output.shape}")

    # Test 3: Auxiliary task model
    print("\n" + "="*60)
    print("3. Testing Auxiliary Task Model")
    print("-" * 60)
    aux_model = ECGViTWithAuxiliaryTasks(
        output_points=1024,
        num_quality_classes=3
    )

    count_parameters(aux_model)

    print("Testing forward pass...")
    with torch.no_grad():
        predictions, quality = aux_model(dummy_input)

    print(f"✓ Predictions shape: {predictions.shape}")
    print(f"✓ Quality logits shape: {quality.shape}")

    # Test 4: Factory function
    print("\n" + "="*60)
    print("4. Testing Factory Function")
    print("-" * 60)

    factory_model = get_model('single', output_points=1024, pretrained=True)
    print(f"✓ Created model type: {type(factory_model).__name__}")

    print("\n" + "="*60)
    print("All Tests Passed Successfully! ✓")
    print("="*60)
