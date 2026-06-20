"""
Vision Transformer Model with Multi-Scale Attention for CitrusDiff-ViT
TensorFlow/Keras implementation for seamless integration with data pipeline
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from typing import Dict, List, Optional, Tuple
import numpy as np
from rich.console import Console

console = Console()

# GPU configuration
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        console.print(f"[green]✓[/green] GPU enabled: {len(gpus)} device(s)")
    except RuntimeError as e:
        console.print(f"[yellow]⚠[/yellow] {e}")
else:
    console.print("[dim]Using CPU[/dim]")


class CBAM(layers.Layer):
    """
    Convolutional Block Attention Module (CBAM)
    Applies both channel and spatial attention
    Paper: "CBAM: Convolutional Block Attention Module" (ECCV 2018)
    """
    
    def __init__(self, channels: int, reduction: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.reduction = reduction
        
        # Channel attention
        self.avg_pool = layers.GlobalAveragePooling2D(keepdims=True)
        self.max_pool = layers.GlobalMaxPooling2D(keepdims=True)
        
        self.fc1 = layers.Conv2D(channels // reduction, 1, activation='relu')
        self.fc2 = layers.Conv2D(channels, 1)
        
        # Spatial attention
        self.conv_spatial = layers.Conv2D(1, 7, padding='same', activation='sigmoid')
    
    def call(self, x):
        # Channel attention
        avg_out = self.fc2(self.fc1(self.avg_pool(x)))
        max_out = self.fc2(self.fc1(self.max_pool(x)))
        channel_att = tf.nn.sigmoid(avg_out + max_out)
        x = x * channel_att
        
        # Spatial attention
        avg_out = tf.reduce_mean(x, axis=3, keepdims=True)
        max_out = tf.reduce_max(x, axis=3, keepdims=True)
        spatial_input = tf.concat([avg_out, max_out], axis=3)
        spatial_att = self.conv_spatial(spatial_input)
        x = x * spatial_att
        
        return x


class ECAAttention(layers.Layer):
    """
    Efficient Channel Attention (ECA)
    Lightweight alternative to CBAM
    Paper: "ECA-Net: Efficient Channel Attention for Deep CNNs" (CVPR 2020)
    """
    
    def __init__(self, channels: int, gamma: int = 2, b: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        
        # Adaptive kernel size
        t = int(abs((np.log2(channels) + b) / gamma))
        self.k = t if t % 2 else t + 1
        
        self.avg_pool = layers.GlobalAveragePooling2D(keepdims=True)
        self.conv = layers.Conv1D(1, self.k, padding='same', use_bias=False)
    
    def call(self, x):
        # Global average pooling
        y = self.avg_pool(x)  # (batch, 1, 1, channels)
        
        # Reshape for 1D conv
        y = tf.squeeze(y, axis=1)  # (batch, 1, channels)
        y = tf.transpose(y, [0, 2, 1])  # (batch, channels, 1)
        
        # 1D convolution
        y = self.conv(y)  # (batch, channels, 1)
        
        # Reshape back
        y = tf.transpose(y, [0, 2, 1])  # (batch, 1, channels)
        y = tf.expand_dims(y, axis=1)  # (batch, 1, 1, channels)
        
        # Attention
        y = tf.nn.sigmoid(y)
        
        return x * y


class MultiScaleFeatureFusion(layers.Layer):
    """
    Fuses features from multiple stages of the backbone
    Helps capture both fine-grained lesion details and global context
    """
    
    def __init__(self, stage_channels: List[int], output_channels: int = 512, **kwargs):
        super().__init__(**kwargs)
        
        self.output_channels = output_channels
        
        # Projection layers for each stage
        self.projections = [
            models.Sequential([
                layers.GlobalAveragePooling2D(),
                layers.Dense(output_channels),
                layers.LayerNormalization(),
                layers.ReLU(),
            ])
            for _ in stage_channels
        ]
        
        # Fusion layer
        self.fusion = models.Sequential([
            layers.Dense(output_channels * len(stage_channels), activation='relu'),
            layers.LayerNormalization(),
            layers.Dense(output_channels, activation='relu'),
            layers.Dropout(0.2),
        ])
    
    def call(self, stage_features):
        # Project each stage
        projected = [proj(feat) for proj, feat in zip(self.projections, stage_features)]
        
        # Concatenate and fuse
        fused = layers.Concatenate()(projected)
        output = self.fusion(fused)
        
        return output


class CitrusDiffViT(models.Model):
    """
    Complete CitrusDiff-ViT model
    EfficientNet backbone + Multi-scale fusion + CBAM attention
    """
    
    def __init__(self, config: Dict, **kwargs):
        super().__init__(**kwargs)
        
        self.config = config

        # Keep defaults here so unit tests can pass minimal config dictionaries.
        data_cfg = config.get('data', {})
        model_cfg = config.get('model', {})
        attention_cfg = model_cfg.get('attention', {})
        fusion_cfg = model_cfg.get('multi_scale_fusion', {})
        head_cfg = model_cfg.get('head', {})

        self.num_classes = data_cfg.get('num_classes', 6)
        model_name = model_cfg.get('name', 'swin_transformer_v2_tiny')
        image_size = data_cfg.get('image_size', 384)
        
        console.print(f"\n[bold cyan]Building Model: {model_name}[/bold cyan]")
        
        # Load backbone. For minimal test configs, default to a lighter non-pretrained backbone.
        use_pretrained = model_cfg.get('pretrained', False)
        backbone_name = model_cfg.get('backbone', 'efficientnetb4' if use_pretrained else 'efficientnetb0').lower()

        backbone_factory = keras.applications.EfficientNetB4
        backbone_label = 'EfficientNetB4'
        if backbone_name == 'efficientnetb0':
            backbone_factory = keras.applications.EfficientNetB0
            backbone_label = 'EfficientNetB0'

        if use_pretrained:
            console.print(f"[cyan]Loading pretrained {backbone_label}...[/cyan]")
            try:
                base_model = backbone_factory(
                    input_shape=(image_size, image_size, 3),
                    include_top=False,
                    weights='imagenet'
                )
            except Exception as e:
                console.print(f"[yellow]⚠ Pretrained backbone load failed ({e}). Falling back to random init.[/yellow]")
                base_model = backbone_factory(
                    input_shape=(image_size, image_size, 3),
                    include_top=False,
                    weights=None
                )
        else:
            console.print(f"[yellow]⚠ Training from scratch with {backbone_label}[/yellow]")
            base_model = backbone_factory(
                input_shape=(image_size, image_size, 3),
                include_top=False,
                weights=None
            )
        
        # Get intermediate layers for multi-scale features.
        if backbone_name == 'efficientnetb0':
            layer_names = ['block2a_expand_activation', 'block3a_expand_activation', 'block4a_expand_activation', 'top_activation']
        else:
            layer_names = ['block3a_expand_activation', 'block4a_expand_activation', 'block5a_expand_activation', 'top_activation']
        self.intermediate_layers = [base_model.get_layer(name) for name in layer_names]
        
        # Create multi-scale model
        inputs = keras.Input(shape=(image_size, image_size, 3))
        x = keras.applications.efficientnet.preprocess_input(inputs)
        
        # Extract features from intermediate layers
        features = []
        layer_outputs = []
        for layer in base_model.layers:
            layer_outputs.append(layer.output)
        
        # Build feature extraction model
        self.backbone = models.Model(
            inputs=base_model.input,
            outputs=[base_model.get_layer(name).output for name in layer_names]
        )
        
        # Freeze backbone if configured
        if model_cfg.get('freeze_backbone', False):
            self.backbone.trainable = False
            console.print("[green]✓[/green] Backbone frozen")
        else:
            console.print("[green]✓[/green] Backbone trainable")
        
        # Get feature dimensions
        dummy_input = tf.random.normal((1, image_size, image_size, 3))
        dummy_features = self.backbone(dummy_input)
        stage_channels = [f.shape[-1] for f in dummy_features]
        console.print(f"[dim]Backbone stages: {stage_channels}[/dim]")
        
        # Add attention modules
        attention_type = attention_cfg.get('type', 'cbam')
        if attention_type == 'cbam':
            self.attention_modules = [
                CBAM(ch, reduction=attention_cfg.get('reduction_ratio', 16))
                for ch in stage_channels
            ]
            console.print("[green]✓[/green] Added CBAM attention to each stage")
        elif attention_type == 'eca':
            self.attention_modules = [ECAAttention(ch) for ch in stage_channels]
            console.print("[green]✓[/green] Added ECA attention to each stage")
        else:
            self.attention_modules = None
        
        # Multi-scale feature fusion
        if fusion_cfg.get('enabled', True):
            fusion_stages = fusion_cfg.get('stages', [1, 2, 3, 4])
            fusion_channels = [stage_channels[i-1] for i in fusion_stages]
            
            self.multi_scale_fusion = MultiScaleFeatureFusion(
                stage_channels=fusion_channels,
                output_channels=head_cfg.get('hidden_dim', 512)
            )
            classifier_input_dim = head_cfg.get('hidden_dim', 512)
            console.print(f"[green]✓[/green] Multi-scale fusion enabled (stages {fusion_stages})")
        else:
            self.multi_scale_fusion = None
            classifier_input_dim = stage_channels[-1]
        
        # Classification head
        head_config = head_cfg
        head_layers = []
        
        if not fusion_cfg.get('enabled', True):
            head_layers.append(layers.GlobalAveragePooling2D())
        
        # Dense layers
        hidden_dim = head_config.get('hidden_dim', 512)
        if head_config.get('use_layer_norm', True):
            head_layers.extend([
                layers.Dense(hidden_dim),
                layers.LayerNormalization(),
                layers.Activation('gelu'),
                layers.Dropout(head_config.get('dropout', 0.3)),
            ])
        else:
            head_layers.extend([
                layers.Dense(hidden_dim, activation='relu'),
                layers.Dropout(head_config.get('dropout', 0.3)),
            ])
        
        # Output layer
        head_layers.append(layers.Dense(self.num_classes, activation='softmax'))
        
        self.classifier = models.Sequential(head_layers)

        # Materialize all trainable variables early so save_weights works
        # even when callers do not perform an explicit forward pass first.
        _ = self(tf.zeros((1, image_size, image_size, 3), dtype=tf.float32), training=False)
        
        console.print(f"[green]✓[/green] Model initialized successfully!")
    
    def call(self, x, training=None):
        # Extract multi-scale features
        features = self.backbone(x, training=training)
        
        # Apply attention if enabled
        if self.attention_modules is not None:
            features = [att(feat, training=training) for att, feat in zip(self.attention_modules, features)]
        
        # Multi-scale fusion or use final stage
        if self.multi_scale_fusion is not None:
            fusion_stages = self.config.get('model', {}).get('multi_scale_fusion', {}).get('stages', [1, 2, 3, 4])
            selected_features = [features[i-1] for i in fusion_stages]
            x = self.multi_scale_fusion(selected_features, training=training)
        else:
            # Use final stage with global pooling (done in classifier)
            x = features[-1]
        
        # Classification
        logits = self.classifier(x, training=training)
        
        return logits
    
    def get_config(self):
        return {'config': self.config}


class FocalLoss(keras.losses.Loss):
    """
    Focal Loss for addressing class imbalance
    Paper: "Focal Loss for Dense Object Detection" (ICCV 2017)
    
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.gamma = gamma
    
    def call(self, y_true, y_pred):
        """
        Args:
            y_true: (batch_size, num_classes) one-hot or (batch_size,) class indices
            y_pred: (batch_size, num_classes) logits or probabilities
        """
        # Ensure y_true is one-hot
        if len(y_true.shape) == 1:
            y_true = tf.one_hot(tf.cast(y_true, tf.int32), tf.shape(y_pred)[-1])
        
        # Convert logits to probabilities if needed
        is_logits = tf.logical_or(tf.reduce_max(y_pred) > 1.0, tf.reduce_min(y_pred) < 0.0); y_pred = tf.cond(is_logits, lambda: tf.nn.softmax(y_pred), lambda: y_pred)
        
        # Compute focal loss
        epsilon = 1e-7
        y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)
        
        # Cross entropy
        ce_loss = -y_true * tf.math.log(y_pred)
        ce_loss = tf.reduce_sum(ce_loss, axis=-1)
        
        # Get probability of true class
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1)
        
        # Focal weight
        focal_loss = self.alpha * tf.pow(1.0 - p_t, self.gamma) * ce_loss
        
        return tf.reduce_mean(focal_loss)


class LabelSmoothingCrossEntropy(keras.losses.Loss):
    """
    Cross Entropy with Label Smoothing
    Prevents overconfident predictions and improves generalization
    """
    
    def __init__(self, epsilon: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon
    
    def call(self, y_true, y_pred):
        num_classes = tf.cast(tf.shape(y_pred)[-1], tf.float32)
        
        # Ensure y_true is one-hot
        if len(y_true.shape) == 1:
            y_true = tf.one_hot(tf.cast(y_true, tf.int32), tf.cast(num_classes, tf.int32))
        
        # Convert logits to log probabilities
        log_probs = tf.nn.log_softmax(y_pred)
        
        # One-hot with smoothing
        y_true_smoothed = y_true * (1.0 - self.epsilon) + self.epsilon / num_classes
        
        loss = -tf.reduce_sum(y_true_smoothed * log_probs, axis=-1)
        
        return tf.reduce_mean(loss)


def create_loss_function(config: Dict):
    """Factory function to create loss based on config"""
    loss_config = config.get('training', {}).get('loss', {})
    loss_type = loss_config.get('type', 'categorical_crossentropy')
    
    if loss_type == 'focal':
        console.print(f"[green]✓[/green] Using Focal Loss (α={loss_config.get('focal_alpha', 0.25)}, γ={loss_config.get('focal_gamma', 2.0)})")
        return FocalLoss(
            alpha=loss_config.get('focal_alpha', 0.25),
            gamma=loss_config.get('focal_gamma', 2.0)
        )
    elif loss_type == 'label_smoothing_ce':
        console.print(f"[green]✓[/green] Using Label Smoothing CE (ε={loss_config.get('label_smoothing', 0.1)})")
        return LabelSmoothingCrossEntropy(epsilon=loss_config.get('label_smoothing', 0.1))
    else:
        console.print("[green]✓[/green] Using Categorical Cross Entropy")
        return keras.losses.CategoricalCrossentropy()


if __name__ == "__main__":
    import yaml
    from pathlib import Path
    
    # Load config
    config_path = Path(__file__).parent / 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    console.print("[bold green]Testing CitrusDiff-ViT Model...[/bold green]")
    
    try:
        # Create model
        model = CitrusDiffViT(config)
        console.print("[green]✓[/green] Model created successfully!")
        
        # Test forward pass
        dummy_input = tf.random.normal((4, 384, 384, 3))
        output = model(dummy_input, training=False)
        
        console.print(f"[green]✓[/green] Forward pass successful!")
        console.print(f"  Input shape: {dummy_input.shape}")
        console.print(f"  Output shape: {output.shape}")
        
        # Test loss function
        loss_fn = create_loss_function(config)
        dummy_targets = tf.random.uniform((4,), maxval=6, dtype=tf.int32)
        loss = loss_fn(dummy_targets, output)
        
        console.print(f"[green]✓[/green] Loss computation successful: {loss.numpy():.4f}")
        
        console.print("\n[bold green]✓ Model Initialization Complete![/bold green]")
        
    except Exception as e:
        console.print(f"[red]✗ Error: {e}[/red]")
        import traceback
        traceback.print_exc()



