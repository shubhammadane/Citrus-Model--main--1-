"""
Advanced Training Pipeline for CitrusDiff-ViT
Implements MixUp, CutMix, and modern training techniques
TensorFlow/Keras implementation
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from typing import Dict, Optional, Tuple, List
import numpy as np
from pathlib import Path
import yaml
import json
from datetime import datetime
from rich.console import Console
from rich.table import Table
import os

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


class MixUp:
    """
    MixUp data augmentation
    Paper: "mixup: Beyond Empirical Risk Minimization" (ICLR 2018)
    Creates virtual training examples by mixing pairs of images and labels
    """
    
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
    
    def __call__(self, batch_x, batch_y):
        """
        Args:
            batch_x: (batch_size, H, W, C) images
            batch_y: (batch_size, num_classes) one-hot labels
        
        Returns:
            mixed_x, mixed_y
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1.0
        
        batch_size = tf.shape(batch_x)[0]
        indices = tf.random.shuffle(tf.range(batch_size))
        
        mixed_x = lam * batch_x + (1 - lam) * tf.gather(batch_x, indices)
        mixed_y = lam * batch_y + (1 - lam) * tf.gather(batch_y, indices)
        
        return mixed_x, mixed_y


class CutMix:
    """
    CutMix data augmentation
    Paper: "CutMix: Regularization Strategy to Train Strong Classifiers" (ICCV 2019)
    Cuts and pastes patches between images
    """
    
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
    
    def __call__(self, batch_x, batch_y):
        """
        Args:
            batch_x: (batch_size, H, W, C) images
            batch_y: (batch_size, num_classes) one-hot labels
        
        Returns:
            mixed_x, mixed_y
        """
        batch_size = tf.shape(batch_x)[0]
        _, H, W, _ = batch_x.shape
        
        # Sample mixing ratio
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Random box coordinates
        cut_ratio = np.sqrt(1.0 - lam)
        cut_h = int(H * cut_ratio)
        cut_w = int(W * cut_ratio)
        
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        # Shuffle indices
        indices = tf.random.shuffle(tf.range(batch_size))
        
        # Apply CutMix using NumPy for simplicity
        mixed_x = batch_x.numpy().copy()
        for i in range(batch_size):
            mixed_x[i, bby1:bby2, bbx1:bbx2, :] = batch_x[indices[i], bby1:bby2, bbx1:bbx2, :].numpy()
        
        mixed_x = tf.constant(mixed_x, dtype=tf.float32)
        
        # Adjust lambda based on actual box area
        lam = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        
        mixed_y = lam * batch_y + (1 - lam) * tf.gather(batch_y, indices)
        
        return mixed_x, mixed_y


class TrainingCallback(keras.callbacks.Callback):
    """Custom callback for detailed logging"""
    
    def __init__(self, config: Dict, log_dir: str):
        super().__init__()
        self.config = config
        self.log_dir = log_dir
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.train_losses.append(logs.get('loss', 0))
        self.val_losses.append(logs.get('val_loss', 0))
        self.train_accs.append(logs.get('accuracy', 0))
        self.val_accs.append(logs.get('val_accuracy', 0))
        
        if (epoch + 1) % 5 == 0:
            console.print(
                f"[bold cyan]Epoch {epoch + 1}[/bold cyan] | "
                f"Loss: [yellow]{logs.get('loss', 0):.4f}[/yellow] | "
                f"Val Loss: [yellow]{logs.get('val_loss', 0):.4f}[/yellow] | "
                f"Acc: [green]{logs.get('accuracy', 0):.4f}[/green] | "
                f"Val Acc: [green]{logs.get('val_accuracy', 0):.4f}[/green]"
            )


class TrainingPipeline:
    """
    Complete training pipeline for CitrusDiff-ViT
    Handles data loading, model training, validation, and checkpointing
    """
    
    def __init__(self, config: Dict, model_path: Optional[str] = None):
        self.config = config
        self.num_classes = config['data']['num_classes']
        self.image_size = config['data']['image_size']
        
        # Create model
        from model import CitrusDiffViT, create_loss_function
        
        console.print("\n[bold cyan]Initializing Training Pipeline[/bold cyan]")
        
        self.model = CitrusDiffViT(config)
        console.print("[green]✓[/green] Model loaded")
        
        # Loss function
        self.loss_fn = create_loss_function(config)
        console.print("[green]✓[/green] Loss function configured")
        
        # Optimizer
        lr_config = config['training']
        learning_rate = lr_config.get('learning_rate', 1e-4)
        
        if lr_config.get('type', 'adam') == 'adam':
            self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
            console.print(f"[green]✓[/green] Adam optimizer (lr={learning_rate})")
        else:
            self.optimizer = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
            console.print(f"[green]✓[/green] SGD optimizer (lr={learning_rate})")
        
        # Metrics
        self.train_accuracy = keras.metrics.Accuracy()
        self.val_accuracy = keras.metrics.Accuracy()
        self.train_loss_metric = keras.metrics.Mean()
        self.val_loss_metric = keras.metrics.Mean()
        
        # Augmentation
        aug_config = config['training'].get('augmentation', {})
        self.use_mixup = aug_config.get('use_mixup', False)
        self.use_cutmix = aug_config.get('use_cutmix', False)
        
        if self.use_mixup:
            self.mixup = MixUp(alpha=aug_config.get('mixup_alpha', 0.2))
            console.print(f"[green]✓[/green] MixUp enabled")
        
        if self.use_cutmix:
            self.cutmix = CutMix(alpha=aug_config.get('cutmix_alpha', 1.0))
            console.print(f"[green]✓[/green] CutMix enabled")
        
        # Checkpoint directory
        self.checkpoint_dir = Path(config['training'].get('checkpoint_dir', './checkpoints'))
        self.checkpoint_dir.mkdir(exist_ok=True)
        console.print(f"[green]✓[/green] Checkpoints: {self.checkpoint_dir}")
    
    @tf.function
    def train_step(self, images, labels):
        """Single training step"""
        with tf.GradientTape() as tape:
            # Forward pass
            predictions = self.model(images, training=True)
            
            # Loss
            loss = self.loss_fn(labels, predictions)
        
        # Gradients
        gradients = tape.gradient(loss, self.model.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_weights))
        
        # Metrics
        self.train_loss_metric.update_state(loss)
        self.train_accuracy.update_state(tf.argmax(labels, axis=1), tf.argmax(predictions, axis=1))
        
        return loss
    
    @tf.function
    def val_step(self, images, labels):
        """Single validation step"""
        predictions = self.model(images, training=False)
        loss = self.loss_fn(labels, predictions)
        
        self.val_loss_metric.update_state(loss)
        self.val_accuracy.update_state(tf.argmax(labels, axis=1), tf.argmax(predictions, axis=1))
        
        return loss
    
    def train(self, train_dataset, val_dataset, epochs: int = 50):
        """
        Train the model
        
        Args:
            train_dataset: tf.data.Dataset with (images, labels)
            val_dataset: tf.data.Dataset with (images, labels)
            epochs: Number of training epochs
        """
        console.print(f"\n[bold green]Starting Training ({epochs} epochs)[/bold green]\n")
        
        best_val_loss = float('inf')
        patience = self.config['training'].get('early_stopping_patience', 10)
        patience_counter = 0
        
        # Training loop
        for epoch in range(epochs):
            self.train_loss_metric.reset_state()
            self.train_accuracy.reset_state()
            self.val_loss_metric.reset_state()
            self.val_accuracy.reset_state()
            
            # Training
            for images, labels in train_dataset:
                self.train_step(images, labels)
            
            # Validation
            for images, labels in val_dataset:
                self.val_step(images, labels)
            
            # Get metrics
            train_loss = self.train_loss_metric.result().numpy()
            train_acc = self.train_accuracy.result().numpy()
            val_loss = self.val_loss_metric.result().numpy()
            val_acc = self.val_accuracy.result().numpy()
            
            # Log
            if (epoch + 1) % 5 == 0 or epoch == 0:
                console.print(
                    f"[bold cyan]Epoch {epoch + 1:3d}/{epochs}[/bold cyan] | "
                    f"Train Loss: [yellow]{train_loss:.4f}[/yellow] | "
                    f"Train Acc: [green]{train_acc:.4f}[/green] | "
                    f"Val Loss: [yellow]{val_loss:.4f}[/yellow] | "
                    f"Val Acc: [green]{val_acc:.4f}[/green]"
                )
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                
                checkpoint_path = self.checkpoint_dir / f"best_model_epoch_{epoch + 1}.weights.h5"
                self.model.save_weights(str(checkpoint_path))
                console.print(f"[green]✓[/green] Model saved: {checkpoint_path.name}")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                console.print(f"\n[yellow]⚠[/yellow] Early stopping (no improvement for {patience} epochs)")
                break
        
        console.print(f"\n[bold green]✓ Training Complete![/bold green]")
        console.print(f"Best validation loss: [cyan]{best_val_loss:.4f}[/cyan]")
        
        return {
            'best_val_loss': best_val_loss,
            'final_train_loss': train_loss,
            'final_val_loss': val_loss,
            'final_train_acc': train_acc,
            'final_val_acc': val_acc
        }
    
    def evaluate(self, test_dataset):
        """Evaluate model on test dataset"""
        console.print("\n[bold cyan]Evaluating Model[/bold cyan]\n")
        
        test_accuracy = keras.metrics.Accuracy()
        test_loss_metric = keras.metrics.Mean()
        all_preds = []
        all_labels = []
        
        for images, labels in test_dataset:
            predictions = self.model(images, training=False)
            loss = self.loss_fn(labels, predictions)
            
            test_loss_metric.update_state(loss)
            test_accuracy.update_state(tf.argmax(labels, axis=1), tf.argmax(predictions, axis=1))
            
            all_preds.extend(tf.argmax(predictions, axis=1).numpy())
            all_labels.extend(tf.argmax(labels, axis=1).numpy())
        
        test_loss = test_loss_metric.result().numpy()
        test_acc = test_accuracy.result().numpy()
        
        console.print(f"Test Loss: [yellow]{test_loss:.4f}[/yellow]")
        console.print(f"Test Accuracy: [green]{test_acc:.4f}[/green]")
        
        return {
            'test_loss': test_loss,
            'test_accuracy': test_acc,
            'predictions': all_preds,
            'labels': all_labels
        }


def create_dummy_dataset(num_samples: int = 32, image_size: int = 384, num_classes: int = 6, batch_size: int = 8):
    """Create dummy dataset for testing"""
    
    # Create dummy data
    images = np.random.randn(num_samples, image_size, image_size, 3).astype(np.float32)
    labels = np.random.randint(0, num_classes, num_samples)
    labels_onehot = keras.utils.to_categorical(labels, num_classes)
    
    # Create tf.data.Dataset
    dataset = tf.data.Dataset.from_tensor_slices((images, labels_onehot))
    dataset = dataset.batch(batch_size)
    
    return dataset


if __name__ == "__main__":
    # Load config
    config_path = Path(__file__).parent / 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    console.print("[bold green]Phase 4: Advanced Training Pipeline[/bold green]")
    console.print("=" * 80 + "\n")
    
    try:
        # Initialize training pipeline
        pipeline = TrainingPipeline(config)
        console.print("[green]✓[/green] Training pipeline initialized\n")
        
        # Create dummy datasets for testing
        console.print("[cyan]Creating dummy datasets for testing...[/cyan]")
        train_dataset = create_dummy_dataset(num_samples=64, batch_size=8)
        val_dataset = create_dummy_dataset(num_samples=32, batch_size=8)
        test_dataset = create_dummy_dataset(num_samples=32, batch_size=8)
        console.print("[green]✓[/green] Datasets created\n")
        
        # Train
        results = pipeline.train(train_dataset, val_dataset, epochs=10)
        
        # Evaluate
        eval_results = pipeline.evaluate(test_dataset)
        
        # Summary
        table = Table(title="Training Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        for key, value in results.items():
            table.add_row(key, f"{value:.4f}")
        
        for key, value in eval_results.items():
            if key not in ['predictions', 'labels']:
                table.add_row(key, f"{value:.4f}")
        
        console.print("\n")
        console.print(table)
        
        console.print("\n[bold green]✓ Phase 4 Complete![/bold green]")
        
    except Exception as e:
        console.print(f"[red]✗ Error: {e}[/red]")
        import traceback
        traceback.print_exc()


