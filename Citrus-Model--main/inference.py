"""
Inference Pipeline: Load Trained Models and Run Predictions
===========================================================

Provides:
- Model loading from checkpoints
- Single image inference
- Batch inference
- Confidence scoring
- Prediction visualization

Author: CitrusDiff-ViT
"""

import os
import numpy as np
import tensorflow as tf
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import yaml
import matplotlib.pyplot as plt
from datetime import datetime
import json

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


class ModelInferencer:
    """Handle model inference and predictions"""
    
    def __init__(self, model_path: str, config_path: str = 'config.yaml'):
        """
        Initialize inferencer
        
        Args:
            model_path: Path to saved model
            config_path: Path to config file
        """
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        
        # Load config
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.class_names = self.config['data'].get('class_names', 
            ['Canker', 'Black_Spot', 'Greening', 'Healthy', 'Leaf_Blast', 'Melanose'])
        
        self.model = None
        self.model_type = None
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load trained model from checkpoint"""
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        print(f"\n[*] Loading model from {self.model_path}")
        
        try:
            # Try loading as TensorFlow SavedModel
            self.model = tf.keras.models.load_model(str(self.model_path))
            self.model_type = 'saved_model'
            print("✓ Loaded as TensorFlow SavedModel")
        except:
            try:
                # Try loading weights
                from model import CitrusDiffViT
                self.model = CitrusDiffViT(self.config)
                
                if self.model_path.suffix == '.h5':
                    self.model.load_weights(str(self.model_path))
                elif self.model_path.suffix == '.ckpt':
                    self.model.load_weights(str(self.model_path))
                else:
                    raise ValueError(f"Unknown model format: {self.model_path.suffix}")
                
                self.model_type = 'weights'
                print("✓ Loaded model weights")
            except Exception as e:
                raise RuntimeError(f"Failed to load model: {e}")
    
    def predict_single(
        self,
        image_path: str,
        return_confidence: bool = True
    ) -> Dict:
        """
        Predict on single image
        
        Args:
            image_path: Path to image file
            return_confidence: Whether to return confidence scores
            
        Returns:
            Dictionary with prediction and confidence
        """
        from PIL import Image
        
        # Load and preprocess
        image = Image.open(image_path).convert('RGB')
        image_array = np.array(image.resize((384, 384), Image.BILINEAR))
        
        # Normalize
        image_array = image_array.astype(np.float32) / 255.0
        
        # Add batch dimension
        image_batch = np.expand_dims(image_array, axis=0)
        
        # Predict
        logits = self.model(image_batch, training=False)
        probs = tf.nn.softmax(logits, axis=1).numpy()[0]
        pred_class = np.argmax(probs)
        
        result = {
            'image_path': str(image_path),
            'predicted_class': self.class_names[pred_class],
            'predicted_idx': int(pred_class),
            'confidence': float(probs[pred_class])
        }
        
        if return_confidence:
            result['all_confidences'] = {
                name: float(prob)
                for name, prob in zip(self.class_names, probs)
            }
        
        return result
    
    def predict_batch(
        self,
        image_paths: List[str],
        batch_size: int = 32
    ) -> List[Dict]:
        """
        Predict on batch of images
        
        Args:
            image_paths: List of image paths
            batch_size: Batch size for processing
            
        Returns:
            List of prediction dictionaries
        """
        from PIL import Image
        
        results = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            
            # Load batch
            images = []
            for path in batch_paths:
                try:
                    image = Image.open(path).convert('RGB')
                    image_array = np.array(image.resize((384, 384), Image.BILINEAR))
                    image_array = image_array.astype(np.float32) / 255.0
                    images.append(image_array)
                except Exception as e:
                    print(f"Warning: Failed to load {path}: {e}")
                    continue
            
            if len(images) == 0:
                continue
            
            images_batch = np.array(images)
            
            # Predict
            logits = self.model(images_batch, training=False)
            probs = tf.nn.softmax(logits, axis=1).numpy()
            preds = np.argmax(probs, axis=1)
            
            # Store results
            for j, path in enumerate(batch_paths):
                if j < len(preds):
                    results.append({
                        'image_path': str(path),
                        'predicted_class': self.class_names[preds[j]],
                        'predicted_idx': int(preds[j]),
                        'confidence': float(probs[j, preds[j]]),
                        'all_confidences': {
                            name: float(prob)
                            for name, prob in zip(self.class_names, probs[j])
                        }
                    })
        
        return results
    
    def predict_directory(
        self,
        directory: str,
        recursive: bool = True,
        output_csv: Optional[str] = None
    ) -> List[Dict]:
        """
        Predict on all images in directory
        
        Args:
            directory: Directory path
            recursive: Search recursively
            output_csv: Save results to CSV
            
        Returns:
            List of predictions
        """
        from pathlib import Path
        import pandas as pd
        
        dir_path = Path(directory)
        
        # Find all image files
        if recursive:
            image_files = list(dir_path.rglob('*.jpg')) + list(dir_path.rglob('*.png'))
        else:
            image_files = list(dir_path.glob('*.jpg')) + list(dir_path.glob('*.png'))
        
        print(f"\nFound {len(image_files)} images in {directory}")
        
        # Predict
        results = self.predict_batch([str(f) for f in image_files])
        
        # Save results
        if output_csv:
            df = pd.DataFrame(results)
            output_path = Path(output_csv)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output_path, index=False)
            print(f"✓ Saved results to {output_path}")
        
        return results
    
    def visualize_prediction(
        self,
        image_path: str,
        save_path: Optional[str] = None
    ):
        """Visualize prediction with confidence scores"""
        from PIL import Image
        
        result = self.predict_single(image_path)
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        image_array = np.array(image.resize((384, 384)))
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Image
        axes[0].imshow(image_array)
        axes[0].set_title('Input Image', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Confidence scores
        confs = result['all_confidences']
        classes = list(confs.keys())
        scores = list(confs.values())
        
        colors = ['green' if i == result['predicted_idx'] else 'lightblue'
                  for i in range(len(classes))]
        
        axes[1].barh(classes, scores, color=colors)
        axes[1].set_xlabel('Confidence Score', fontsize=12)
        axes[1].set_title(f"Prediction: {result['predicted_class']} ({result['confidence']:.2%})",
                         fontsize=14, fontweight='bold', color='green')
        axes[1].set_xlim([0, 1])
        axes[1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved visualization to {save_path}")
        
        plt.show()
    
    def batch_visualize(
        self,
        image_paths: List[str],
        output_dir: str = 'results/predictions',
        max_images: int = 10
    ):
        """Visualize multiple predictions"""
        from PIL import Image
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Predict
        results = self.predict_batch(image_paths[:max_images])
        
        # Visualize
        for idx, result in enumerate(results):
            try:
                image = Image.open(result['image_path']).convert('RGB')
                image_array = np.array(image.resize((384, 384)))
                
                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                
                axes[0].imshow(image_array)
                axes[0].set_title('Input', fontsize=12)
                axes[0].axis('off')
                
                confs = result['all_confidences']
                classes = list(confs.keys())
                scores = list(confs.values())
                colors = ['green' if i == result['predicted_idx'] else 'lightblue'
                         for i in range(len(classes))]
                
                axes[1].barh(classes, scores, color=colors)
                axes[1].set_xlabel('Confidence', fontsize=11)
                axes[1].set_title(
                    f"{result['predicted_class']} ({result['confidence']:.1%})",
                    fontsize=12, fontweight='bold', color='green'
                )
                axes[1].set_xlim([0, 1])
                
                filename = f"prediction_{idx:03d}_{result['predicted_class']}.png"
                plt.savefig(output_path / filename, dpi=150, bbox_inches='tight')
                plt.close()
            except Exception as e:
                print(f"Error visualizing {result['image_path']}: {e}")
        
        print(f"✓ Generated {len(results)} visualizations in {output_dir}")
    
    def save_results_json(self, results: List[Dict], filepath: str):
        """Save results to JSON"""
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"✓ Saved results to {output_path}")


class BatchInferencer:
    """Wrapper for batch inference on multiple datasets"""
    
    def __init__(self, model_path: str, config_path: str = 'config.yaml'):
        """Initialize batch inferencer"""
        self.inferencer = ModelInferencer(model_path, config_path)
    
    def process_dataset(
        self,
        dataset_dir: str,
        output_dir: str = 'results/batch_inference',
        generate_visualizations: bool = True
    ) -> Dict:
        """
        Process entire dataset
        
        Args:
            dataset_dir: Root dataset directory
            output_dir: Output directory for results
            generate_visualizations: Whether to generate visualizations
            
        Returns:
            Summary statistics
        """
        from pathlib import Path
        import pandas as pd
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Process each class directory
        all_results = []
        class_results = {}
        
        for class_dir in Path(dataset_dir).iterdir():
            if not class_dir.is_dir():
                continue
            
            class_name = class_dir.name
            print(f"\n[*] Processing {class_name}...")
            
            # Get all images
            images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png'))
            
            if len(images) == 0:
                continue
            
            # Predict
            results = self.inferencer.predict_batch([str(f) for f in images])
            
            # Filter for this class
            class_preds = [r for r in results if r['image_path'].startswith(str(class_dir))]
            
            if len(class_preds) > 0:
                all_results.extend(class_preds)
                
                # Compute accuracy for this class
                correct = sum(1 for r in class_preds if r['predicted_class'] == class_name)
                accuracy = correct / len(class_preds)
                
                class_results[class_name] = {
                    'total': len(class_preds),
                    'correct': correct,
                    'accuracy': accuracy
                }
                
                print(f"✓ {class_name}: {accuracy:.1%} accuracy ({correct}/{len(class_preds)})")
        
        # Save results
        df = pd.DataFrame(all_results)
        results_csv = output_path / 'all_predictions.csv'
        df.to_csv(results_csv, index=False)
        print(f"\n✓ Saved predictions to {results_csv}")
        
        # Summary statistics
        print("\n╔════════════════════════════════════════╗")
        print("║     BATCH INFERENCE SUMMARY           ║")
        print("╠════════════════════════════════════════╣")
        for class_name, stats in class_results.items():
            print(f"║ {class_name:<20} {stats['accuracy']:>6.1%}      ║")
        print("╚════════════════════════════════════════╝")
        
        # Generate visualizations
        if generate_visualizations:
            self.inferencer.batch_visualize(
                [r['image_path'] for r in all_results[:20]],
                output_dir=str(output_path / 'visualizations'),
                max_images=20
            )
        
        return {
            'total_samples': len(all_results),
            'per_class': class_results,
            'results_csv': str(results_csv)
        }


if __name__ == "__main__":
    print("✓ Inference module loaded successfully!")
    print("\nUsage:")
    print("  from inference import ModelInferencer, BatchInferencer")
    print("  inferencer = ModelInferencer('path/to/model')")
    print("  result = inferencer.predict_single('path/to/image.jpg')")
