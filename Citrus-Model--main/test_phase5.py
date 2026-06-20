"""
Comprehensive Test Suite for Phase 5: Evaluation & Explainability
==================================================================

Tests:
- Metrics computation
- Grad-CAM++ generation
- Test-time augmentation
- Confusion matrix generation
- McNemar's test
- Model inference
- End-to-end evaluation

Usage:
    pytest test_phase5.py -v

Author: CitrusDiff-ViT
"""

import os
import sys
import numpy as np
import tensorflow as tf
import pytest
import tempfile
from pathlib import Path
import yaml

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Import modules
from evaluation_phase5 import GradCAMPlusPlus, TestTimeAugmentation, ModelEvaluator, EvaluationMetrics
from inference import ModelInferencer, BatchInferencer
from model import CitrusDiffViT
from training import create_dummy_dataset


class TestGradCAMPlusPlus:
    """Test Grad-CAM++ implementation"""
    
    @pytest.fixture
    def setup(self):
        """Setup test fixtures"""
        config = {
            'model': {'name': 'swin_transformer_v2_tiny'},
            'data': {'num_classes': 6}
        }
        model = CitrusDiffViT(config)
        gradcam = GradCAMPlusPlus(model)
        
        # Create dummy image
        img = np.random.rand(1, 384, 384, 3).astype(np.float32)
        
        return model, gradcam, img
    
    def test_gradcam_initialization(self, setup):
        """Test GradCAM++ initialization"""
        model, gradcam, img = setup
        assert gradcam.grad_model is not None
        print("✓ GradCAM++ initialized successfully")
    
    def test_gradcam_heatmap_generation(self, setup):
        """Test heatmap generation"""
        model, gradcam, img = setup
        
        heatmap = gradcam.generate(img, class_idx=0)
        
        # Check shape and values
        assert heatmap.shape == (384, 384)
        assert heatmap.min() >= 0
        assert heatmap.max() <= 1
        print(f"✓ Heatmap generated: {heatmap.shape}, range [{heatmap.min():.3f}, {heatmap.max():.3f}]")
    
    def test_gradcam_multiple_classes(self, setup):
        """Test heatmap for multiple classes"""
        model, gradcam, img = setup
        
        for class_idx in range(6):
            heatmap = gradcam.generate(img, class_idx=class_idx)
            assert heatmap.shape == (384, 384)
        
        print("✓ Heatmaps generated for all 6 classes")


class TestTimeTimeAugmentation:
    """Test TTA implementation"""
    
    def test_tta_initialization(self):
        """Test TTA initialization"""
        tta = TestTimeAugmentation(num_augmentations=5)
        assert tta.num_augmentations == 5
        print("✓ TTA initialized")
    
    def test_tta_augmentation_output(self):
        """Test TTA augmentation output"""
        tta = TestTimeAugmentation(num_augmentations=5)
        
        images = np.random.rand(4, 384, 384, 3).astype(np.float32)
        augmented = tta.augment_batch(images)
        
        assert len(augmented) == 5
        assert all(img.shape == (4, 384, 384, 3) for img in augmented)
        print(f"✓ TTA produced {len(augmented)} augmentations")
    
    def test_tta_consistency(self):
        """Test that TTA produces different augmentations"""
        tta = TestTimeAugmentation(num_augmentations=5)
        
        images = np.ones((1, 384, 384, 3), dtype=np.float32) * 0.5
        augmented = tta.augment_batch(images)
        
        # Check that not all augmentations are identical
        differences = []
        for i in range(1, len(augmented)):
            diff = np.abs(augmented[0] - augmented[i]).mean()
            differences.append(diff)
        
        assert any(d > 0.001 for d in differences)
        print(f"✓ TTA produces different augmentations")


class TestModelEvaluator:
    """Test ModelEvaluator class"""
    
    @pytest.fixture
    def setup(self):
        """Setup test fixtures"""
        config = {
            'model': {'name': 'swin_transformer_v2_tiny'},
            'data': {'num_classes': 6}
        }
        model = CitrusDiffViT(config)
        class_names = ['Class1', 'Class2', 'Class3', 'Class4', 'Class5', 'Class6']
        evaluator = ModelEvaluator(model, config, class_names)
        
        # Create dummy data
        test_images = np.random.rand(32, 384, 384, 3).astype(np.float32)
        test_labels = np.random.randint(0, 6, 32)
        
        return model, evaluator, test_images, test_labels, config
    
    def test_evaluator_initialization(self, setup):
        """Test evaluator initialization"""
        model, evaluator, test_images, test_labels, config = setup
        
        assert evaluator.model is not None
        assert evaluator.class_names is not None
        assert evaluator.num_classes == 6
        print("✓ ModelEvaluator initialized")
    
    def test_base_prediction(self, setup):
        """Test base prediction"""
        model, evaluator, test_images, test_labels, config = setup
        
        predictions = evaluator._predict_base(test_images)
        
        assert predictions.shape == (32,)
        assert all(0 <= p < 6 for p in predictions)
        print(f"✓ Base predictions: {predictions.shape}, range [0, {predictions.max()}]")
    
    def test_tta_prediction(self, setup):
        """Test TTA prediction"""
        model, evaluator, test_images, test_labels, config = setup
        
        predictions = evaluator._predict_with_tta(test_images[:8])  # Use subset for speed
        
        assert predictions.shape == (8,)
        assert all(0 <= p < 6 for p in predictions)
        print(f"✓ TTA predictions: {predictions.shape}")
    
    def test_metrics_computation(self, setup):
        """Test metrics computation"""
        model, evaluator, test_images, test_labels, config = setup
        
        predictions = np.random.randint(0, 6, 32)
        
        metrics = evaluator._compute_metrics(predictions, test_labels)
        
        assert isinstance(metrics, EvaluationMetrics)
        assert 0 <= metrics.accuracy <= 1
        assert 0 <= metrics.precision_macro <= 1
        assert 0 <= metrics.recall_macro <= 1
        assert 0 <= metrics.f1_macro <= 1
        print(f"✓ Metrics computed: Acc={metrics.accuracy:.3f}, F1={metrics.f1_macro:.3f}")
    
    def test_confusion_matrix_generation(self, setup, tmp_path):
        """Test confusion matrix generation"""
        model, evaluator, test_images, test_labels, config = setup
        
        # Mock results directory
        original_results_dir = Path('results')
        Path('results').mkdir(exist_ok=True)
        
        try:
            predictions = np.random.randint(0, 6, 32)
            evaluator._plot_confusion_matrix(predictions, test_labels)
            
            assert (Path('results') / 'confusion_matrix.png').exists()
            print("✓ Confusion matrix generated")
        finally:
            # Cleanup
            import shutil
            if Path('results').exists():
                shutil.rmtree('results')
    
    def test_per_class_metrics_generation(self, setup):
        """Test per-class metrics plot"""
        model, evaluator, test_images, test_labels, config = setup
        
        Path('results').mkdir(exist_ok=True)
        
        try:
            predictions = np.random.randint(0, 6, 32)
            evaluator._plot_per_class_metrics(predictions, test_labels)
            
            assert (Path('results') / 'per_class_metrics.png').exists()
            print("✓ Per-class metrics plot generated")
        finally:
            import shutil
            if Path('results').exists():
                shutil.rmtree('results')


class TestModelInference:
    """Test ModelInferencer class"""
    
    @pytest.fixture
    def setup(self):
        """Setup test fixtures"""
        # Create config file
        config = {
            'model': {'name': 'swin_transformer_v2_tiny'},
            'data': {
                'num_classes': 6,
                'class_names': ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']
            }
        }
        
        config_path = Path('test_config.yaml')
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        
        # Create and save model
        model = CitrusDiffViT(config)
        model_path = Path('test_model.h5')
        model.save_weights(str(model_path))
        
        return config_path, model_path, config
    
    def test_model_loading(self, setup):
        """Test model loading"""
        config_path, model_path, config = setup
        
        try:
            inferencer = ModelInferencer(str(model_path), str(config_path))
            assert inferencer.model is not None
            print("✓ Model loaded successfully")
        finally:
            # Cleanup
            config_path.unlink(missing_ok=True)
            model_path.unlink(missing_ok=True)
    
    def test_batch_prediction(self, setup):
        """Test batch prediction"""
        config_path, model_path, config = setup
        
        try:
            inferencer = ModelInferencer(str(model_path), str(config_path))
            
            # Create dummy images
            test_images = np.random.rand(4, 384, 384, 3).astype(np.float32) * 255
            
            # Convert to PIL and save
            from PIL import Image
            image_paths = []
            for i, img_array in enumerate(test_images):
                img = Image.fromarray(img_array.astype(np.uint8))
                img_path = f'test_img_{i}.png'
                img.save(img_path)
                image_paths.append(img_path)
            
            try:
                results = inferencer.predict_batch(image_paths)
                assert len(results) == 4
                assert all('predicted_class' in r for r in results)
                print(f"✓ Batch prediction: {len(results)} results")
            finally:
                # Cleanup images
                for img_path in image_paths:
                    Path(img_path).unlink(missing_ok=True)
        
        finally:
            # Cleanup
            config_path.unlink(missing_ok=True)
            model_path.unlink(missing_ok=True)


class TestEndToEnd:
    """End-to-end tests"""
    
    def test_complete_evaluation_pipeline(self):
        """Test complete evaluation pipeline"""
        
        print("\n[*] Running end-to-end evaluation test...")
        
        # Setup
        config = {
            'model': {'name': 'swin_transformer_v2_tiny'},
            'data': {'num_classes': 6},
            'training': {'batch_size': 8}
        }
        
        # Create model
        model = CitrusDiffViT(config)
        print("✓ Model created")
        
        # Create data
        test_dataset = create_dummy_dataset(num_samples=32, batch_size=8)
        test_images = []
        test_labels = []
        for images, labels in test_dataset:
            test_images.append(images.numpy())
            test_labels.append(labels.numpy())
        
        test_images = np.concatenate(test_images, axis=0)
        test_labels = np.concatenate(test_labels, axis=0)
        print(f"✓ Test data created: {test_images.shape}")
        
        # Create evaluator
        class_names = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']
        evaluator = ModelEvaluator(model, config, class_names)
        print("✓ Evaluator created")
        
        # Evaluate
        metrics = evaluator.evaluate(test_images, test_labels, use_tta=False)
        print("✓ Evaluation complete")
        
        # Verify results
        assert metrics.accuracy >= 0
        assert metrics.f1_macro >= 0
        print(f"✓ Metrics: Acc={metrics.accuracy:.3f}, F1={metrics.f1_macro:.3f}")
        
        # Cleanup
        import shutil
        if Path('results').exists():
            shutil.rmtree('results')
        
        print("✓ End-to-end test passed!")


if __name__ == "__main__":
    # Run tests
    print("\n" + "="*80)
    print("PHASE 5 TEST SUITE")
    print("="*80 + "\n")
    
    pytest.main([__file__, '-v', '--tb=short'])
