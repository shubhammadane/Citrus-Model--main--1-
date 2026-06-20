"""
Data Preprocessing Module for CitrusDiff-ViT (TensorFlow GPU Version)
Handles dataset loading, preprocessing, and advanced augmentation strategies.
Optimized for GPU acceleration on RTX 4050 (8GB VRAM)
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns
from rich.console import Console
from rich.table import Table
from sklearn.model_selection import train_test_split
from tqdm import tqdm

console = Console()

# GPU Configuration for RTX 4050
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Use first GPU
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'  # Prevent memory pre-allocation

# Verify GPU access
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        console.print(f"[green]✓[/green] GPU(s) detected: {len(gpus)} GPU(s) available")
        console.print(f"[green]✓[/green] Using GPU: {gpus[0].name}")
    except RuntimeError as e:
        console.print(f"[red]✗[/red] GPU error: {e}")
else:
    console.print("[yellow]⚠[/yellow] No GPU detected, will use CPU")


class DataPreprocessor:
    """
    Advanced data preprocessing pipeline with TensorFlow/Keras
    GPU-optimized for RTX 4050
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.image_size = config['data']['image_size']
        self.class_names = config['data']['class_names']
        self.num_classes = config['data']['num_classes']
        self.batch_size = config['training']['batch_size']
        
    def get_train_augmentation(self):
        """
        Training augmentations with strong policies for improved generalization
        Returns a tf.keras.Sequential model for augmentation
        """
        return keras.Sequential([
            keras.layers.Resizing(self.image_size, self.image_size),
            keras.layers.RandomFlip("horizontal_and_vertical"),
            keras.layers.RandomRotation(0.2),
            keras.layers.RandomZoom(0.2),
            keras.layers.RandomTranslation(0.1, 0.1),
            keras.layers.RandomContrast(0.2),
            keras.layers.RandomBrightness(0.2),
        ])
    
    def get_val_augmentation(self):
        """Validation/Test augmentations - minimal, deterministic"""
        return keras.Sequential([
            keras.layers.Resizing(self.image_size, self.image_size),
        ])
    
    def load_images_from_folders(self, base_path: Path, folders_pattern: str = "*-*") -> Tuple[List[str], List[int], List[str]]:
        """
        Load images from nested folder structure.
        Searches for patterns like "Black spot-20260417T075507Z-3-001/Black spot/"
        Returns: (image_paths, labels, class_names)
        """
        console.print(f"\n[bold cyan]📂 Scanning folders for images...[/bold cyan]")
        
        image_paths = []
        labels = []
        detected_classes = []
        class_to_idx = {}
        
        # Find all class folders (they're nested: Class-UUID/Class/images)
        class_dirs = sorted([d for d in base_path.glob(folders_pattern) if d.is_dir()])
        
        console.print(f"[cyan]Found {len(class_dirs)} class directories[/cyan]")
        
        for class_idx, class_dir in enumerate(class_dirs):
            # Get the actual class name from the directory
            class_name = class_dir.name.split('-')[0].strip()  # Extract name before UUID
            
            # Look for the nested image directory
            nested_class_dir = class_dir / class_name
            if not nested_class_dir.exists():
                console.print(f"[yellow]⚠[/yellow] Nested directory not found: {nested_class_dir}")
                continue
            
            # Find all image files
            image_extensions = ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG')
            class_images = []
            for ext in image_extensions:
                class_images.extend(nested_class_dir.glob(ext))
            
            if class_images:
                detected_classes.append(class_name)
                class_to_idx[class_name] = len(detected_classes) - 1
                console.print(f"[green]✓[/green] {class_name}: {len(class_images)} images")
                
                image_paths.extend([str(p) for p in class_images])
                labels.extend([class_to_idx[class_name]] * len(class_images))
        
        if not image_paths:
            raise ValueError(f"No images found in {base_path}. Check folder structure.")
        
        console.print(f"\n[green]✓[/green] Total images loaded: {len(image_paths)}")
        
        return image_paths, labels, detected_classes
    
    def analyze_dataset(
        self,
        image_paths: List[str],
        labels: List[int],
        class_names: List[str],
        save_dir: Optional[Path] = None
    ) -> pd.DataFrame:
        """
        Comprehensive dataset analysis with visualizations
        Returns DataFrame with image metadata
        """
        console.print("\n[bold cyan]📊 Analyzing Dataset...[/bold cyan]")
        
        metadata = []
        
        for img_path, label in tqdm(zip(image_paths, labels), total=len(image_paths)):
            try:
                # Load image with TensorFlow
                img_tensor = tf.io.read_file(img_path)
                if img_path.lower().endswith('.jpg') or img_path.lower().endswith('.jpeg'):
                    img = tf.image.decode_jpeg(img_tensor, channels=3)
                else:
                    img = tf.image.decode_png(img_tensor, channels=3)
                
                # Convert to float32 for TensorFlow operations
                img_float = tf.cast(img, tf.float32)
                
                h, w = img.shape[0], img.shape[1]
                file_size = os.path.getsize(img_path) / 1024  # KB
                
                # Basic image quality metrics using float32
                gray = tf.image.rgb_to_grayscale(img_float)
                brightness = float(tf.reduce_mean(gray).numpy())
                contrast = float(tf.math.reduce_std(gray).numpy())
                
                metadata.append({
                    'path': img_path,
                    'class_name': class_names[label],
                    'class_idx': label,
                    'width': int(w),
                    'height': int(h),
                    'aspect_ratio': float(w / h),
                    'file_size_kb': file_size,
                    'brightness': brightness,
                    'contrast': contrast,
                })
            except Exception as e:
                console.print(f"[red]✗[/red] Error processing {img_path}: {e}")
                continue
        
        if not metadata:
            console.print("[red]✗[/red] No valid images were processed!")
            return pd.DataFrame()
        
        df = pd.DataFrame(metadata)
        
        # Print statistics
        self._print_dataset_stats(df)
        
        # Generate visualizations
        if save_dir:
            save_dir.mkdir(parents=True, exist_ok=True)
            self._plot_dataset_analysis(df, save_dir)
        
        return df
    
    def _print_dataset_stats(self, df: pd.DataFrame):
        """Print formatted dataset statistics"""
        if df.empty:
            console.print("[yellow]⚠[/yellow] No valid dataset metadata to display")
            return
        
        console.print("\n[bold yellow]Dataset Statistics:[/bold yellow]")
        
        # Class distribution table
        table = Table(title="Class Distribution")
        table.add_column("Class", style="cyan")
        table.add_column("Count", style="magenta")
        table.add_column("Percentage", style="green")
        
        class_counts = df['class_name'].value_counts()
        total = len(df)
        
        for class_name, count in class_counts.items():
            percentage = (count / total) * 100
            table.add_row(class_name, str(count), f"{percentage:.2f}%")
        
        console.print(table)
        
        # Image quality metrics
        console.print(f"\n[bold]Image Dimensions:[/bold]")
        console.print(f"  Mean: {df['width'].mean():.0f} × {df['height'].mean():.0f}")
        console.print(f"  Min: {df['width'].min()} × {df['height'].min()}")
        console.print(f"  Max: {df['width'].max()} × {df['height'].max()}")
        
        console.print(f"\n[bold]Brightness:[/bold] {df['brightness'].mean():.2f} ± {df['brightness'].std():.2f}")
        console.print(f"[bold]Contrast:[/bold] {df['contrast'].mean():.2f} ± {df['contrast'].std():.2f}")
    
    def _plot_dataset_analysis(self, df: pd.DataFrame, save_dir: Path):
        """Generate comprehensive visualization plots"""
        if df.empty:
            console.print("[yellow]⚠[/yellow] Cannot generate plots: no valid dataset metadata")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Class counts
        class_counts = df['class_name'].value_counts()
        axes[0, 0].bar(class_counts.index, class_counts.values, color='steelblue')
        axes[0, 0].set_title('Class Distribution', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Class')
        axes[0, 0].set_ylabel('Number of Images')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Brightness distribution by class
        df.boxplot(column='brightness', by='class_name', ax=axes[0, 1])
        axes[0, 1].set_title('Brightness Distribution by Class', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Class')
        axes[0, 1].set_ylabel('Mean Brightness')
        plt.sca(axes[0, 1])
        plt.xticks(rotation=45)
        
        # Contrast distribution
        df.boxplot(column='contrast', by='class_name', ax=axes[1, 0])
        axes[1, 0].set_title('Contrast Distribution by Class', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Class')
        axes[1, 0].set_ylabel('Contrast (Std Dev)')
        plt.sca(axes[1, 0])
        plt.xticks(rotation=45)
        
        # Aspect ratio distribution
        axes[1, 1].hist(df['aspect_ratio'], bins=30, color='coral', edgecolor='black')
        axes[1, 1].set_title('Aspect Ratio Distribution', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Width / Height')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].axvline(1.0, color='red', linestyle='--', label='Square (1:1)')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(save_dir / 'dataset_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        console.print(f"[green]✓[/green] Saved analysis plots to {save_dir / 'dataset_analysis.png'}")


def create_stratified_split(
    image_paths: List[str],
    labels: List[int],
    config: Dict,
    random_state: int = 42
) -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int]]:
    """
    Create stratified train/val/test splits maintaining class distribution
    Returns: (train_paths, train_labels, val_paths, val_labels, test_paths, test_labels)
    """
    train_ratio = config['data']['split_ratios']['train']
    val_ratio = config['data']['split_ratios']['val']
    test_ratio = config['data']['split_ratios']['test']
    
    # Convert to numpy arrays for easier handling
    image_paths = np.array(image_paths)
    labels = np.array(labels)
    
    # First split: train + val vs test
    train_val_idx, test_idx = train_test_split(
        np.arange(len(labels)),
        test_size=test_ratio,
        stratify=labels,
        random_state=random_state
    )
    
    # Second split: train vs val
    val_size_adjusted = val_ratio / (train_ratio + val_ratio)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_size_adjusted,
        stratify=labels[train_val_idx],
        random_state=random_state
    )
    
    train_paths = image_paths[train_idx].tolist()
    train_labels = labels[train_idx].tolist()
    
    val_paths = image_paths[val_idx].tolist()
    val_labels = labels[val_idx].tolist()
    
    test_paths = image_paths[test_idx].tolist()
    test_labels = labels[test_idx].tolist()
    
    console.print(f"\n[green]✓[/green] Created stratified splits:")
    console.print(f"  Train: {len(train_paths)} images")
    console.print(f"  Val: {len(val_paths)} images")
    console.print(f"  Test: {len(test_paths)} images")
    
    return train_paths, train_labels, val_paths, val_labels, test_paths, test_labels


def load_image_from_path(path: str, label: int, image_size: int = 384) -> Tuple[tf.Tensor, tf.Tensor]:
    """Load and decode image from file path - works with tf.data"""
    def _load_image(path_input, label_input):
        """Inner function to handle file operations using numpy-compatible code"""
        from PIL import Image
        
        # Convert to string if it's a tensor
        if hasattr(path_input, 'numpy'):
            path_str = path_input.numpy().decode('utf-8')
        else:
            path_str = str(path_input)
        
        try:
            # Use PIL to load the image
            img = Image.open(path_str).convert('RGB')
            
            # Resize
            img = img.resize((image_size, image_size), Image.BILINEAR)
            
            # Convert to numpy array
            img_array = np.array(img, dtype=np.float32)
            
            # Normalize to [0, 1]
            img_array = img_array / 255.0
            
        except Exception as e:
            # If loading fails, create a dummy image
            print(f"Warning: Could not load {path_str}: {e}")
            img_array = np.zeros((image_size, image_size, 3), dtype=np.float32)
        
        return img_array, np.int32(label_input)
    
    # Use py_function to wrap numpy operations
    img, lbl = tf.py_function(
        _load_image,
        [path, label],
        [tf.float32, tf.int32]
    )
    
    # Set shape information for the tensors
    img.set_shape((image_size, image_size, 3))
    lbl.set_shape(())
    
    return img, lbl


def create_tf_dataset(
    image_paths: List[str],
    labels: List[int],
    config: Dict,
    is_training: bool = True
) -> tf.data.Dataset:
    """
    Create optimized TensorFlow dataset with GPU prefetching
    Optimized for RTX 4050 (8GB VRAM)
    """
    image_size = config['data']['image_size']
    batch_size = config['training']['batch_size']
    
    # Create dataset from path and label lists
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    
    # Shuffle training data
    if is_training:
        dataset = dataset.shuffle(buffer_size=len(image_paths), reshuffle_each_iteration=True)
    
    # Load and preprocess images
    dataset = dataset.map(
        lambda path, label: load_image_from_path(path, label, image_size),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Apply augmentation for training
    if is_training:
        augmentation = keras.Sequential([
            keras.layers.RandomFlip("horizontal_and_vertical"),
            keras.layers.RandomRotation(0.2),
            keras.layers.RandomZoom(0.2),
            keras.layers.RandomTranslation(0.1, 0.1),
            keras.layers.RandomContrast(0.2),
            keras.layers.RandomBrightness(0.2),
        ])
        dataset = dataset.map(
            lambda img, label: (tf.clip_by_value(augmentation(img, training=True), 0.0, 1.0), label),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    
    # Batch and prefetch for GPU
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


def create_dataloaders(
    train_paths: List[str],
    train_labels: List[int],
    val_paths: List[str],
    val_labels: List[int],
    test_paths: List[str],
    test_labels: List[int],
    config: Dict
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Create TensorFlow datasets for train/val/test
    GPU-optimized for RTX 4050
    """
    
    console.print("[bold cyan]🚀 Creating TensorFlow datasets...[/bold cyan]")
    
    train_dataset = create_tf_dataset(train_paths, train_labels, config, is_training=True)
    val_dataset = create_tf_dataset(val_paths, val_labels, config, is_training=False)
    test_dataset = create_tf_dataset(test_paths, test_labels, config, is_training=False)
    
    console.print(f"[green]✓[/green] Created TensorFlow datasets")
    console.print(f"[green]✓[/green] GPU prefetching enabled for optimal performance")
    
    return train_dataset, val_dataset, test_dataset


if __name__ == "__main__":
    # Test the preprocessing pipeline with local dataset
    import yaml
    
    # Load configuration
    config_path = Path(__file__).parent / 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(config)
    
    # Get current directory (where the script is located)
    current_dir = Path(__file__).parent
    console.print(f"[cyan]📁 Using dataset from: {current_dir}[/cyan]")
    
    # Load images from local folders
    image_paths, labels, class_names = preprocessor.load_images_from_folders(current_dir)
    
    # Analyze dataset
    df_analysis = preprocessor.analyze_dataset(
        image_paths, 
        labels, 
        class_names,
        save_dir=current_dir / "analysis"
    )
    
    # Create stratified splits
    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = create_stratified_split(
        image_paths, 
        labels, 
        config
    )
    
    # Create TensorFlow datasets
    train_ds, val_ds, test_ds = create_dataloaders(
        train_paths, train_labels,
        val_paths, val_labels,
        test_paths, test_labels,
        config
    )
    
    console.print("\n[bold green]✓[/bold green] Preprocessing pipeline working correctly!")
    console.print("[bold cyan]🚀 Ready to use with TensorFlow GPU acceleration[/bold cyan]")

