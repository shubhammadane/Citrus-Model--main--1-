"""
Evaluation and Explainability Module for CitrusDiff-ViT
Includes Grad-CAM, comprehensive metrics, and statistical tests
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_recall_fscore_support, accuracy_score
)
from scipy.stats import mcnemar
from rich.console import Console
from rich.table import Table
import cv2

console = Console()


class GradCAM:
    """
    Grad-CAM: Gradient-weighted Class Activation Mapping
    Paper: "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization" (ICCV 2017)
    """
    
    def __init__(self, model: torch.nn.Module, target_layer: str):
        """
        Args:
            model: The model to explain
            target_layer: Name of the layer to compute gradients from
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Find target layer
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                module.register_forward_hook(forward_hook)
                module.register_full_backward_hook(backward_hook)
                break
    
    def generate_cam(
        self,
        input_image: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate Class Activation Map
        
        Args:
            input_image: (1, C, H, W) input tensor
            target_class: Target class for CAM (uses predicted if None)
        
        Returns:
            cam: (H, W) activation map
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_image)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        class_score = output[0, target_class]
        class_score.backward()
        
        # Compute weights (global average pooling of gradients)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        
        # Weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        
        # ReLU (only positive influence)
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam
    
    def visualize_cam(
        self,
        original_image: np.ndarray,
        cam: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Overlay CAM on original image
        
        Args:
            original_image: (H, W, 3) original RGB image
            cam: (H, W) activation map
            alpha: Blending factor
        
        Returns:
            visualization: (H, W, 3) blended image
        """
        # Resize CAM to match image size
        H, W = original_image.shape[:2]
        cam_resized = cv2.resize(cam, (W, H))
        
        # Convert CAM to heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Blend with original image
        visualization = (alpha * heatmap + (1 - alpha) * original_image).astype(np.uint8)
        
        return visualization


class ModelEvaluator:
    """
    Comprehensive model evaluation with metrics and visualizations
    """
    
    def __init__(self, config: Dict, class_names: List[str]):
        self.config = config
        self.class_names = class_names
        self.num_classes = len(class_names)
    
    def evaluate_model(
        self,
        model: torch.nn.Module,
        test_loader: torch.utils.data.DataLoader,
        device: str = 'cuda'
    ) -> Dict:
        """
        Comprehensive model evaluation
        
        Returns:
            Dictionary with all evaluation metrics
        """
        model.eval()
        model.to(device)
        
        all_preds = []
        all_targets = []
        all_probs = []
        
        console.print("\n[bold cyan]Running Model Evaluation...[/bold cyan]")
        
        with torch.no_grad():
            for images, targets in test_loader:
                images = images.to(device)
                
                # Forward pass
                outputs = model(images)
                probs = F.softmax(outputs, dim=1)
                preds = outputs.argmax(dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(targets.numpy())
                all_probs.extend(probs.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        all_probs = np.array(all_probs)
        
        # Compute metrics
        results = self._compute_metrics(all_targets, all_preds, all_probs)
        
        # Print results
        self._print_results(results)
        
        return results
    
    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_probs: np.ndarray
    ) -> Dict:
        """Compute all evaluation metrics"""
        
        # Overall metrics
        accuracy = accuracy_score(y_true, y_pred)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, labels=range(self.num_classes)
        )
        
        # Macro averages
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro'
        )
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Classification report
        report = classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            output_dict=True
        )
        
        results = {
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'per_class_precision': precision,
            'per_class_recall': recall,
            'per_class_f1': f1,
            'per_class_support': support,
            'confusion_matrix': cm,
            'classification_report': report,
            'predictions': y_pred,
            'targets': y_true,
            'probabilities': y_probs
        }
        
        return results
    
    def _print_results(self, results: Dict):
        """Print formatted evaluation results"""
        
        console.print("\n[bold green]📊 Evaluation Results[/bold green]\n")
        
        # Overall metrics table
        table = Table(title="Overall Metrics")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")
        
        table.add_row("Accuracy", f"{results['accuracy']:.4f}")
        table.add_row("Precision (Macro)", f"{results['precision_macro']:.4f}")
        table.add_row("Recall (Macro)", f"{results['recall_macro']:.4f}")
        table.add_row("F1-Score (Macro)", f"{results['f1_macro']:.4f}")
        
        console.print(table)
        
        # Per-class metrics table
        per_class_table = Table(title="Per-Class Metrics")
        per_class_table.add_column("Class", style="cyan")
        per_class_table.add_column("Precision", style="green")
        per_class_table.add_column("Recall", style="yellow")
        per_class_table.add_column("F1-Score", style="magenta")
        per_class_table.add_column("Support", style="blue")
        
        for i, class_name in enumerate(self.class_names):
            per_class_table.add_row(
                class_name,
                f"{results['per_class_precision'][i]:.4f}",
                f"{results['per_class_recall'][i]:.4f}",
                f"{results['per_class_f1'][i]:.4f}",
                str(int(results['per_class_support'][i]))
            )
        
        console.print(per_class_table)
    
    def plot_confusion_matrix(
        self,
        results: Dict,
        save_path: Optional[Path] = None,
        normalize: bool = True
    ):
        """Plot confusion matrix heatmap"""
        
        cm = results['confusion_matrix']
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1, keepdims=True) * 100
            fmt = '.1f'
            cbar_label = 'Percentage (%)'
        else:
            fmt = 'd'
            cbar_label = 'Count'
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': cbar_label}
        )
        plt.title(f'Confusion Matrix (Accuracy: {results["accuracy"]:.2%})', 
                  fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            console.print(f"[green]✓[/green] Saved confusion matrix to {save_path}")
        
        plt.close()
    
    def plot_per_class_metrics(
        self,
        results: Dict,
        save_path: Optional[Path] = None
    ):
        """Plot per-class precision, recall, F1 comparison"""
        
        x = np.arange(len(self.class_names))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        bars1 = ax.bar(x - width, results['per_class_precision'], width, 
                       label='Precision', color='steelblue')
        bars2 = ax.bar(x, results['per_class_recall'], width,
                       label='Recall', color='coral')
        bars3 = ax.bar(x + width, results['per_class_f1'], width,
                       label='F1-Score', color='lightgreen')
        
        ax.set_xlabel('Disease Class', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(self.class_names, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim([0, 1.0])
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        def autolabel(bars):
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom',
                           fontsize=8)
        
        autolabel(bars1)
        autolabel(bars2)
        autolabel(bars3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            console.print(f"[green]✓[/green] Saved per-class metrics to {save_path}")
        
        plt.close()
    
    def mcnemar_test(
        self,
        baseline_preds: np.ndarray,
        proposed_preds: np.ndarray,
        targets: np.ndarray
    ) -> Dict:
        """
        Perform McNemar's test for statistical significance
        
        Args:
            baseline_preds: Predictions from baseline model
            proposed_preds: Predictions from proposed model
            targets: Ground truth labels
        
        Returns:
            Dictionary with test results
        """
        # Create contingency table
        baseline_correct = (baseline_preds == targets)
        proposed_correct = (proposed_preds == targets)
        
        # McNemar's table:
        #              Proposed Correct | Proposed Wrong
        # Baseline Correct:    a       |       b
        # Baseline Wrong:      c       |       d
        
        a = np.sum(baseline_correct & proposed_correct)
        b = np.sum(baseline_correct & ~proposed_correct)
        c = np.sum(~baseline_correct & proposed_correct)
        d = np.sum(~baseline_correct & ~proposed_correct)
        
        contingency_table = np.array([[a, b], [c, d]])
        
        # McNemar's test statistic (with continuity correction)
        statistic = ((abs(b - c) - 1) ** 2) / (b + c)
        
        # p-value (chi-square with 1 degree of freedom)
        from scipy.stats import chi2
        p_value = 1 - chi2.cdf(statistic, df=1)
        
        results = {
            'contingency_table': contingency_table,
            'statistic': statistic,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'baseline_accuracy': baseline_correct.mean(),
            'proposed_accuracy': proposed_correct.mean(),
            'improvement': proposed_correct.mean() - baseline_correct.mean()
        }
        
        # Print results
        console.print("\n[bold yellow]📈 McNemar's Test Results[/bold yellow]\n")
        
        table = Table()
        table.add_column("", style="cyan")
        table.add_column("Baseline Accuracy", style="magenta")
        table.add_column("Proposed Accuracy", style="green")
        table.add_row(
            "Accuracy",
            f"{results['baseline_accuracy']:.4f}",
            f"{results['proposed_accuracy']:.4f}"
        )
        console.print(table)
        
        console.print(f"\n[bold]χ² Statistic:[/bold] {results['statistic']:.4f}")
        console.print(f"[bold]p-value:[/bold] {results['p_value']:.6f}")
        
        if results['significant']:
            console.print(f"[bold green]✓ Statistically significant improvement (p < 0.05)[/bold green]")
        else:
            console.print(f"[yellow]⚠ Not statistically significant (p >= 0.05)[/yellow]")
        
        console.print(f"[bold]Improvement:[/bold] {results['improvement']:.4f} ({results['improvement']*100:.2f}%)")
        
        return results


def generate_gradcam_visualizations(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    class_names: List[str],
    save_dir: Path,
    num_samples: int = 5,
    device: str = 'cuda'
):
    """
    Generate Grad-CAM visualizations for random test samples
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    
    model.eval()
    model.to(device)
    
    # Initialize Grad-CAM (target last attention layer)
    # For Swin Transformer, use the last stage
    gradcam = GradCAM(model, target_layer='model.backbone.stages.3')
    
    console.print(f"\n[bold cyan]Generating Grad-CAM Visualizations...[/bold cyan]")
    
    # Get random samples
    all_images = []
    all_targets = []
    
    for images, targets in test_loader:
        all_images.append(images)
        all_targets.append(targets)
    
    all_images = torch.cat(all_images, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # Randomly select samples (one per class if possible)
    selected_indices = []
    for class_idx in range(len(class_names)):
        class_mask = (all_targets == class_idx)
        if class_mask.sum() > 0:
            class_indices = torch.where(class_mask)[0]
            selected = class_indices[torch.randint(len(class_indices), (1,))].item()
            selected_indices.append(selected)
    
    # Generate visualizations
    for idx in selected_indices:
        image = all_images[idx:idx+1].to(device)
        target = all_targets[idx].item()
        
        # Generate CAM
        cam = gradcam.generate_cam(image, target_class=target)
        
        # Prepare visualization
        # Denormalize image
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_denorm = image.cpu().squeeze() * std + mean
        img_denorm = img_denorm.permute(1, 2, 0).numpy()
        img_denorm = np.clip(img_denorm * 255, 0, 255).astype(np.uint8)
        
        # Create visualization
        visualization = gradcam.visualize_cam(img_denorm, cam, alpha=0.5)
        
        # Create comparison plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(img_denorm)
        axes[0].set_title('Original Image', fontsize=12)
        axes[0].axis('off')
        
        axes[1].imshow(cam, cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap', fontsize=12)
        axes[1].axis('off')
        
        axes[2].imshow(visualization)
        axes[2].set_title(f'Overlay - {class_names[target]}', fontsize=12)
        axes[2].axis('off')
        
        plt.tight_layout()
        
        save_path = save_dir / f'gradcam_{class_names[target].replace(" ", "_")}_{idx}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    console.print(f"[green]✓[/green] Saved {len(selected_indices)} Grad-CAM visualizations to {save_dir}")


if __name__ == "__main__":
    # Test evaluation module
    import yaml
    
    with open('/home/claude/citrusdiff_vit/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    console.print("[bold green]Testing Evaluation Module...[/bold green]")
    
    # Create evaluator
    evaluator = ModelEvaluator(config, config['data']['class_names'])
    
    # Test with dummy data
    y_true = np.random.randint(0, 6, 100)
    y_pred = np.random.randint(0, 6, 100)
    y_probs = np.random.rand(100, 6)
    y_probs = y_probs / y_probs.sum(axis=1, keepdims=True)
    
    results = evaluator._compute_metrics(y_true, y_pred, y_probs)
    evaluator._print_results(results)
    
    console.print("[green]✓[/green] Evaluation module working correctly!")
