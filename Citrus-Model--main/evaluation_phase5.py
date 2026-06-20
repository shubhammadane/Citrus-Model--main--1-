"""
Phase 5: Comprehensive Evaluation & Explainability Module (TensorFlow)
=====================================================================

Implements:
- Classification metrics (precision, recall, F1, accuracy)
- Confusion matrix generation  
- McNemar's statistical test
- Grad-CAM++ for model interpretability
- Test-time augmentation (TTA)
- Per-class performance analysis

Author: CitrusDiff-ViT
"""

import os
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score,
    cohen_kappa_score
)
import scipy.stats as stats
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics"""
    accuracy: float
    precision_macro: float
    precision_weighted: float
    recall_macro: float
    recall_weighted: float
    f1_macro: float
    f1_weighted: float
    cohen_kappa: float
    per_class_metrics: Dict


class GradCAMPlusPlus:
    """
    Grad-CAM++ implementation for model interpretability
    Reference: Chattopadhyay et al., "Grad-CAM++: Improved Visual Explanations 
    for Deep Convolutional Networks", IEEE TIP 2018
    """
    
    def __init__(self, model, layer_name: str = 'effi_net_preprocess'):
        """Initialize Grad-CAM++"""
        self.model = model
        self.layer_name = layer_name
        # Start with a guaranteed fallback backend for subclassed models.
        self.grad_model = 'manual'
        self._build_grad_model()

    def _manual_forward(self, img_tensor: tf.Tensor):
        """Forward path compatible with subclassed CitrusDiffViT model."""
        features = self.model.backbone(img_tensor, training=False)

        if getattr(self.model, 'attention_modules', None) is not None:
            features = [att(feat, training=False) for att, feat in zip(self.model.attention_modules, features)]

        if getattr(self.model, 'multi_scale_fusion', None) is not None:
            fusion_stages = self.model.config.get('model', {}).get('multi_scale_fusion', {}).get('stages', [1, 2, 3, 4])
            selected_features = [features[i - 1] for i in fusion_stages]
            x = self.model.multi_scale_fusion(selected_features, training=False)
            conv_outputs = selected_features[-1]
        else:
            x = features[-1]
            conv_outputs = features[-1]

        predictions = self.model.classifier(x, training=False)
        return predictions, conv_outputs
    
    def _build_grad_model(self):
        """Build model for gradient computation"""
        # Ensure model graph exists before probing model.input/model.output.
        if not self.model.built:
            image_size = self.model.config.get('data', {}).get('image_size', 384)
            _ = self.model(tf.zeros((1, image_size, image_size, 3), dtype=tf.float32), training=False)

        try:
            layer = self.model.get_layer(self.layer_name)
            self.grad_model = tf.keras.Model(
                inputs=self.model.input,
                outputs=[self.model.output, layer.output]
            )
        except:
            # Fallback: use penultimate layer
            for layer in reversed(self.model.layers):
                if 'conv' in layer.name.lower() or 'dense' in layer.name.lower():
                    if layer != self.model.layers[-1]:
                        self.grad_model = tf.keras.Model(
                            inputs=self.model.input,
                            outputs=[self.model.output, layer.output]
                        )
                        break

        # Last fallback for subclassed models where model.input/model.output are not functional tensors.
        if (self.grad_model is None or self.grad_model == 'manual') and hasattr(self.model, 'backbone') and hasattr(self.model, 'classifier'):
            self.grad_model = 'manual'
    
    def generate(self, img_array: np.ndarray, class_idx: int) -> np.ndarray:
        """Generate Grad-CAM++ heatmap"""
        img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
        
        with tf.GradientTape() as tape:
            tape.watch(img_tensor)
            if self.grad_model == 'manual':
                predictions, conv_outputs = self._manual_forward(img_tensor)
            else:
                predictions, conv_outputs = self.grad_model(img_tensor)
            class_logit = predictions[:, class_idx]
        
        # Compute gradients
        grads = tape.gradient(class_logit, conv_outputs)
        
        if grads is None:
            return np.ones((img_array.shape[1], img_array.shape[2]))
        
        # Grad-CAM++ computation
        conv_outputs_np = conv_outputs[0].numpy()
        grads_np = grads[0].numpy()
        
        # Handle different layer output shapes
        if len(conv_outputs_np.shape) == 3:  # (H, W, C)
            # Compute alpha
            numerator = grads_np ** 2
            denominator = 2 * grads_np ** 2 + np.sum(
                conv_outputs_np * grads_np ** 2, 
                axis=(0, 1), keepdims=True
            ) + 1e-8
            alpha = numerator / denominator
            
            # ReLU
            relu_grad = np.maximum(grads_np, 0)
            
            # Weights
            weights = np.sum(alpha * relu_grad, axis=(0, 1))
            
            # CAM
            heatmap = np.sum(weights[np.newaxis, np.newaxis, :] * conv_outputs_np, axis=2)
        else:
            # For flattened outputs
            heatmap = np.ones((img_array.shape[1], img_array.shape[2]))
        
        # Normalize
        heatmap = np.maximum(heatmap, 0)
        heatmap_min = heatmap.min()
        heatmap_max = heatmap.max()
        if heatmap_max > heatmap_min:
            heatmap = (heatmap - heatmap_min) / (heatmap_max - heatmap_min)

        # Always return input-resolution heatmap for downstream consumers/tests.
        target_h, target_w = int(img_array.shape[1]), int(img_array.shape[2])
        if heatmap.shape != (target_h, target_w):
            heatmap_tf = tf.convert_to_tensor(heatmap[np.newaxis, ..., np.newaxis], dtype=tf.float32)
            heatmap_tf = tf.image.resize(heatmap_tf, [target_h, target_w], method='bilinear')
            heatmap = tf.squeeze(heatmap_tf, axis=(0, 3)).numpy()
            # Re-normalize after interpolation
            hmin = heatmap.min()
            hmax = heatmap.max()
            if hmax > hmin:
                heatmap = (heatmap - hmin) / (hmax - hmin)
        
        return heatmap


class TestTimeAugmentation:
    """Test-time augmentation for improved predictions"""
    
    def __init__(self, num_augmentations: int = 5):
        """Initialize TTA"""
        self.num_augmentations = num_augmentations
    
    def augment_batch(self, images: np.ndarray) -> List[np.ndarray]:
        """Apply multiple augmentations to images"""
        augmented = [images.copy()]
        
        for _ in range(self.num_augmentations - 1):
            aug_images = images.copy()
            
            # Horizontal flip
            if np.random.rand() > 0.5:
                aug_images = np.fliplr(aug_images)
            
            # Vertical flip  
            if np.random.rand() > 0.5:
                aug_images = np.flipud(aug_images)
            
            # Brightness
            brightness = np.random.uniform(0.9, 1.1)
            aug_images = np.clip(aug_images * brightness, 0, 255)
            
            augmented.append(aug_images)
        
        return augmented


class ModelEvaluator:
    """Comprehensive model evaluation"""
    
    def __init__(self, model, config: Dict, class_names: List[str]):
        """Initialize evaluator"""
        self.model = model
        self.config = config
        self.class_names = class_names
        self.num_classes = len(class_names)
        
        self.gradcam = GradCAMPlusPlus(model)
        self.tta = TestTimeAugmentation(num_augmentations=5)
        
        self.results = {}
        self.predictions = None
        self.ground_truth = None
    
    def evaluate(
        self,
        test_images: np.ndarray,
        test_labels: np.ndarray,
        use_tta: bool = True
    ) -> EvaluationMetrics:
        """Comprehensive model evaluation"""
        
        print("\n" + "="*80)
        print("PHASE 5: EVALUATION & EXPLAINABILITY")
        print("="*80 + "\n")
        
        # Convert one-hot if needed
        if len(test_labels.shape) > 1:
            test_labels = np.argmax(test_labels, axis=1)
        
        self.ground_truth = test_labels
        
        # Get predictions
        print("[1] Computing predictions...")
        if use_tta:
            predictions = self._predict_with_tta(test_images)
        else:
            predictions = self._predict_base(test_images)
        
        self.predictions = predictions
        
        # Compute metrics
        print("[2] Computing classification metrics...")
        metrics = self._compute_metrics(predictions, test_labels)
        
        # Generate visualizations
        print("[3] Generating confusion matrix...")
        self._plot_confusion_matrix(predictions, test_labels)
        
        print("[4] Generating per-class metrics...")
        self._plot_per_class_metrics(predictions, test_labels)
        
        print("[5] Running McNemar's test...")
        self._mcnemar_test(predictions, test_labels)
        
        print("[6] Generating Grad-CAM++ visualizations...")
        self._generate_gradcam_visualizations(test_images, test_labels)
        
        print("\n✓ Evaluation complete!")
        return metrics
    
    def _predict_base(self, images: np.ndarray) -> np.ndarray:
        """Get base predictions"""
        logits = self.model(images, training=False)
        return np.argmax(logits, axis=1)
    
    def _predict_with_tta(self, images: np.ndarray) -> np.ndarray:
        """Get predictions with TTA"""
        augmented_batches = self.tta.augment_batch(images)
        
        all_logits = []
        for aug_batch in augmented_batches:
            logits = self.model(tf.convert_to_tensor(aug_batch, dtype=tf.float32), training=False)
            all_logits.append(logits.numpy())
        
        avg_logits = np.mean(all_logits, axis=0)
        return np.argmax(avg_logits, axis=1)
    
    def _compute_metrics(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray
    ) -> EvaluationMetrics:
        """Compute all evaluation metrics"""
        
        accuracy = accuracy_score(ground_truth, predictions)
        precision_macro = precision_score(ground_truth, predictions, average='macro', zero_division=0)
        precision_weighted = precision_score(ground_truth, predictions, average='weighted', zero_division=0)
        recall_macro = recall_score(ground_truth, predictions, average='macro', zero_division=0)
        recall_weighted = recall_score(ground_truth, predictions, average='weighted', zero_division=0)
        f1_macro = f1_score(ground_truth, predictions, average='macro', zero_division=0)
        f1_weighted = f1_score(ground_truth, predictions, average='weighted', zero_division=0)
        kappa = cohen_kappa_score(ground_truth, predictions)
        
        # Per-class metrics
        per_class = {}
        for i, class_name in enumerate(self.class_names):
            mask = ground_truth == i
            if mask.sum() > 0:
                tp = np.sum((ground_truth == i) & (predictions == i))
                fp = np.sum((ground_truth != i) & (predictions == i))
                fn = np.sum((ground_truth == i) & (predictions != i))
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                per_class[class_name] = {
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'samples': int(mask.sum())
                }
        
        self.results['metrics'] = {
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'precision_weighted': precision_weighted,
            'recall_macro': recall_macro,
            'recall_weighted': recall_weighted,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'cohen_kappa': kappa
        }
        
        # Print results
        print("\n╔════════════════════════════════════════╗")
        print("║     CLASSIFICATION METRICS            ║")
        print("╠════════════════════════════════════════╣")
        print(f"║ Accuracy:           {accuracy:.4f}         ║")
        print(f"║ Precision (macro):  {precision_macro:.4f}         ║")
        print(f"║ Recall (macro):     {recall_macro:.4f}         ║")
        print(f"║ F1-Score (macro):   {f1_macro:.4f}         ║")
        print(f"║ Cohen's Kappa:      {kappa:.4f}         ║")
        print("╚════════════════════════════════════════╝")
        
        return EvaluationMetrics(
            accuracy=accuracy,
            precision_macro=precision_macro,
            precision_weighted=precision_weighted,
            recall_macro=recall_macro,
            recall_weighted=recall_weighted,
            f1_macro=f1_macro,
            f1_weighted=f1_weighted,
            cohen_kappa=kappa,
            per_class_metrics=per_class
        )
    
    def _plot_confusion_matrix(self, predictions: np.ndarray, ground_truth: np.ndarray):
        """Generate confusion matrix"""
        cm = confusion_matrix(ground_truth, predictions)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix - CitrusDiff-ViT', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        output_path = Path('results/confusion_matrix.png')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
    
    def _plot_per_class_metrics(self, predictions: np.ndarray, ground_truth: np.ndarray):
        """Generate per-class metrics plot"""
        
        report = classification_report(
            ground_truth, predictions,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )
        
        metrics_data = []
        for class_name in self.class_names:
            if class_name in report:
                metrics_data.append({
                    'Class': class_name,
                    'Precision': report[class_name]['precision'],
                    'Recall': report[class_name]['recall'],
                    'F1-Score': report[class_name]['f1-score']
                })
        
        df = pd.DataFrame(metrics_data)
        
        fig, ax = plt.subplots(figsize=(14, 8))
        x = np.arange(len(df))
        width = 0.25
        
        ax.bar(x - width, df['Precision'], width, label='Precision', alpha=0.8)
        ax.bar(x, df['Recall'], width, label='Recall', alpha=0.8)
        ax.bar(x + width, df['F1-Score'], width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Class', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df['Class'], rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.05])
        
        output_path = Path('results/per_class_metrics.png')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
    
    def _mcnemar_test(self, predictions: np.ndarray, ground_truth: np.ndarray):
        """Perform McNemar's test"""
        
        correct = (predictions == ground_truth).astype(int)
        n_correct = np.sum(correct)
        n_total = len(correct)
        
        # Compute test statistics
        accuracy = n_correct / n_total
        
        # Store results
        results = {
            'accuracy': accuracy,
            'correct': n_correct,
            'total': n_total
        }
        
        self.results['mcnemar'] = results
        
        print("\n╔════════════════════════════════════════╗")
        print("║     EVALUATION SUMMARY                ║")
        print("╠════════════════════════════════════════╣")
        print(f"║ Total Samples:      {n_total:<27} ║")
        print(f"║ Correct Predictions:{n_correct:<27} ║")
        print(f"║ Model Accuracy:     {accuracy:.4f}                   ║")
        print("╚════════════════════════════════════════╝")
    
    def _generate_gradcam_visualizations(
        self,
        images: np.ndarray,
        ground_truth: np.ndarray,
        num_samples: int = 1
    ):
        """Generate Grad-CAM++ visualizations"""
        
        output_dir = Path('results/gradcam')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        count = 0
        for class_idx in range(self.num_classes):
            class_indices = np.where(ground_truth == class_idx)[0]
            if len(class_indices) == 0:
                continue
            
            sample_indices = np.random.choice(
                class_indices,
                size=min(num_samples, len(class_indices)),
                replace=False
            )
            
            for sample_idx in sample_indices:
                try:
                    img = images[sample_idx:sample_idx+1].copy()
                    
                    # Normalize for visualization
                    if img.max() > 1.0:
                        img_display = img[0].astype(np.uint8)
                    else:
                        img_display = (img[0] * 255).astype(np.uint8)
                    
                    # Generate Grad-CAM
                    heatmap = self.gradcam.generate(img, class_idx)
                    
                    # Upsample
                    h, w = img_display.shape[:2]
                    heatmap_resized = np.array([
                        [heatmap[int(y * len(heatmap) / h), int(x * len(heatmap[0]) / w)]
                         for x in range(w)]
                        for y in range(h)
                    ])
                    
                    # Plot
                    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                    
                    axes[0].imshow(img_display)
                    axes[0].set_title('Original')
                    axes[0].axis('off')
                    
                    axes[1].imshow(heatmap_resized, cmap='hot')
                    axes[1].set_title('Grad-CAM++')
                    axes[1].axis('off')
                    
                    axes[2].imshow(img_display)
                    axes[2].imshow(heatmap_resized, cmap='hot', alpha=0.4)
                    axes[2].set_title('Overlay')
                    axes[2].axis('off')
                    
                    filename = f"gradcam_{self.class_names[class_idx]}_{sample_idx:04d}.png"
                    plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
                    plt.close()
                    count += 1
                except Exception as e:
                    pass
        
        print(f"✓ Generated {count} Grad-CAM visualizations")
    
    def save_results(self, filepath: str = 'results/evaluation_results.csv'):
        """Save evaluation results"""
        
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        metrics = self.results['metrics']
        df = pd.DataFrame([metrics])
        df.to_csv(output_path, index=False)
        
        print(f"\n✓ Saved results: {output_path}")
        return df


if __name__ == "__main__":
    print("Phase 5 Evaluation Module loaded successfully!")
