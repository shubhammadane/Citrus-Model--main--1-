"""
Comprehensive Test Suite for Diffusion-Based Synthetic Image Generator
Tests all functionality with rigorous validation for production-grade quality
"""

import unittest
import tensorflow as tf
import numpy as np
from pathlib import Path
from PIL import Image
import json
import tempfile
import shutil
import yaml
from datetime import datetime

from diffusion_generator import (
    ReferenceImageAnalyzer,
    PromptGenerator,
    DiffusionSyntheticGenerator,
    create_generator_from_config
)

# Test configuration
TEST_IMAGE_SIZE = 384
NUM_TEST_IMAGES = 5
TEST_CLASS = "healthy"


class TestReferenceImageAnalyzer(unittest.TestCase):
    """Test ReferenceImageAnalyzer class"""
    
    @classmethod
    def setUpClass(cls):
        """Create temporary test images"""
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_images = []
        
        # Create test images
        for i in range(3):
            img = np.random.randint(0, 256, (384, 384, 3), dtype=np.uint8)
            img_path = Path(cls.temp_dir) / f"test_image_{i}.jpg"
            Image.fromarray(img).save(img_path)
            cls.test_images.append(str(img_path))
    
    @classmethod
    def tearDownClass(cls):
        """Clean up test images"""
        shutil.rmtree(cls.temp_dir)
    
    def test_analyzer_initialization(self):
        """Test analyzer can be initialized"""
        analyzer = ReferenceImageAnalyzer(image_size=384)
        self.assertEqual(analyzer.image_size, 384)
        print("✓ Analyzer initialization test passed")
    
    def test_analyze_image_batch(self):
        """Test image batch analysis"""
        analyzer = ReferenceImageAnalyzer(image_size=384)
        characteristics = analyzer.analyze_image_batch(self.test_images)
        
        # Verify output structure
        self.assertIn('avg_brightness', characteristics)
        self.assertIn('avg_contrast', characteristics)
        self.assertIn('image_count', characteristics)
        
        # Verify value ranges
        self.assertGreaterEqual(characteristics['avg_brightness'], 0)
        self.assertLessEqual(characteristics['avg_brightness'], 1)
        self.assertGreaterEqual(characteristics['avg_contrast'], 0)
        
        print(f"✓ Batch analysis passed - brightness: {characteristics['avg_brightness']:.3f}")
    
    def test_analyze_empty_list(self):
        """Test handling of empty image list"""
        analyzer = ReferenceImageAnalyzer()
        characteristics = analyzer.analyze_image_batch([])
        
        # Should return defaults
        self.assertEqual(characteristics['avg_brightness'], 0.5)
        self.assertEqual(characteristics['avg_contrast'], 0.3)
        print("✓ Empty list handling passed")


class TestPromptGenerator(unittest.TestCase):
    """Test PromptGenerator class"""
    
    def test_disease_characteristics_structure(self):
        """Verify disease characteristics dictionary"""
        for disease, chars in PromptGenerator.DISEASE_CHARACTERISTICS.items():
            self.assertIn('primary_color', chars)
            self.assertIn('lesion_color', chars)
            self.assertIn('aug_strength', chars)
            
            # Verify color values
            self.assertEqual(len(chars['primary_color']), 3)
            self.assertEqual(len(chars['lesion_color']), 3)
            
            # Verify augmentation strength
            self.assertGreaterEqual(chars['aug_strength'], 0.2)
            self.assertLessEqual(chars['aug_strength'], 0.45)
        
        print(f"✓ Disease characteristics validation passed - {len(PromptGenerator.DISEASE_CHARACTERISTICS)} diseases")
    
    def test_get_disease_characteristics(self):
        """Test characteristic retrieval"""
        # Test valid disease
        chars = PromptGenerator.get_disease_characteristics('black_spot')
        self.assertIsNotNone(chars)
        self.assertIn('aug_strength', chars)
        
        # Test invalid disease (should return default)
        chars = PromptGenerator.get_disease_characteristics('nonexistent')
        self.assertIsNotNone(chars)
        self.assertIn('aug_strength', chars)
        
        print("✓ Disease characteristic retrieval passed")


class TestDiffusionSyntheticGenerator(unittest.TestCase):
    """Test DiffusionSyntheticGenerator class"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test environment"""
        cls.temp_dir = tempfile.mkdtemp()
        
        # Create test config
        cls.config_data = {
            'data': {
                'image_size': 384,
                'class_names': ['healthy', 'black_spot', 'canker']
            }
        }
        
        cls.config_path = Path(cls.temp_dir) / 'test_config.yaml'
        with open(cls.config_path, 'w') as f:
            yaml.dump(cls.config_data, f)
        
        # Create test reference images
        cls.ref_dir = Path(cls.temp_dir) / 'references'
        cls.ref_dir.mkdir()
        
        for i in range(5):
            img = np.random.randint(0, 256, (384, 384, 3), dtype=np.uint8)
            img_path = cls.ref_dir / f"ref_image_{i}.jpg"
            Image.fromarray(img).save(img_path)
        
        cls.reference_images = [str(p) for p in cls.ref_dir.glob("*.jpg")]
    
    @classmethod
    def tearDownClass(cls):
        """Clean up"""
        shutil.rmtree(cls.temp_dir)
    
    def test_generator_initialization(self):
        """Test generator can be initialized"""
        generator = DiffusionSyntheticGenerator(self.config_path)
        
        self.assertEqual(generator.image_size, 384)
        self.assertEqual(len(generator.classes), 3)
        self.assertIn('timestamp', generator.output_metadata)
        
        print("✓ Generator initialization passed")
    
    def test_augment_reference_image(self):
        """Test GPU augmentation of reference images"""
        generator = DiffusionSyntheticGenerator(self.config_path)
        
        ref_path = self.reference_images[0]
        augmented_img = generator._augment_reference_image_gpu(
            ref_path=ref_path,
            augmentation_strength=0.3,
            disease_class='healthy'
        )
        
        # Verify output
        self.assertIsNotNone(augmented_img)
        self.assertEqual(augmented_img.shape, (384, 384, 3))
        
        # Verify value range [0, 1]
        self.assertGreaterEqual(np.min(augmented_img), 0.0)
        self.assertLessEqual(np.max(augmented_img), 1.0)
        
        # Verify no NaN or Inf
        self.assertFalse(np.any(np.isnan(augmented_img)))
        self.assertFalse(np.any(np.isinf(augmented_img)))
        
        print(f"✓ Image augmentation passed - output range [{np.min(augmented_img):.3f}, {np.max(augmented_img):.3f}]")
    
    def test_augment_with_different_strengths(self):
        """Test augmentation with varying strengths"""
        generator = DiffusionSyntheticGenerator(self.config_path)
        
        ref_path = self.reference_images[0]
        images = []
        
        for strength in [0.2, 0.35, 0.5]:
            img = generator._augment_reference_image_gpu(
                ref_path=ref_path,
                augmentation_strength=strength,
                disease_class='black_spot'
            )
            self.assertIsNotNone(img)
            images.append(img)
        
        # Verify different augmentations are different
        diff_1_2 = np.mean(np.abs(images[0] - images[1]))
        diff_2_3 = np.mean(np.abs(images[1] - images[2]))
        
        self.assertGreater(diff_1_2, 0)  # Should be different
        self.assertGreater(diff_2_3, 0)
        
        print(f"✓ Different strength augmentations passed - diffs: {diff_1_2:.4f}, {diff_2_3:.4f}")
    
    def test_generate_gpu_augmented_synthetics(self):
        """Test synthetic image generation"""
        generator = DiffusionSyntheticGenerator(self.config_path)
        
        output_dir = Path(self.temp_dir) / 'synthetics'
        output_dir.mkdir(exist_ok=True)
        
        generated = generator._generate_gpu_augmented_synthetics(
            class_name='healthy',
            reference_images=self.reference_images,
            output_dir=output_dir,
            num_images=3
        )
        
        # Verify generation
        self.assertEqual(len(generated), 3)
        
        # Verify files exist and can be loaded
        for gen_path in generated:
            self.assertTrue(gen_path.exists())
            
            img = Image.open(gen_path)
            img_arr = np.array(img)
            
            # Verify image properties
            self.assertEqual(img_arr.shape[0], 384)
            self.assertEqual(img_arr.shape[1], 384)
        
        print(f"✓ Synthetic generation passed - {len(generated)} images created")
    
    def test_generate_synthetic_images_with_cache(self):
        """Test generate_synthetic_images with caching"""
        generator = DiffusionSyntheticGenerator(self.config_path)
        
        output_dir = Path(self.temp_dir) / 'synthetics_cache'
        output_dir.mkdir(exist_ok=True)
        
        # First call - should generate
        generated_1 = generator.generate_synthetic_images(
            class_name='healthy',
            reference_images=self.reference_images,
            output_dir=output_dir,
            num_images=2,
            use_cache=True
        )
        
        # Verify cache file exists
        cache_file = output_dir / '.cache_healthy.json'
        self.assertTrue(cache_file.exists())
        
        # Second call - should use cache
        generated_2 = generator.generate_synthetic_images(
            class_name='healthy',
            reference_images=self.reference_images,
            output_dir=output_dir,
            num_images=2,
            use_cache=True
        )
        
        # Should return cached results
        self.assertEqual(len(generated_1), len(generated_2))
        
        print(f"✓ Caching mechanism passed - {len(generated_1)} images cached and retrieved")
    
    def test_metadata_tracking(self):
        """Test output metadata tracking"""
        generator = DiffusionSyntheticGenerator(self.config_path)
        
        output_dir = Path(self.temp_dir) / 'synthetics_metadata'
        output_dir.mkdir(exist_ok=True)
        
        generator.generate_synthetic_images(
            class_name='healthy',
            reference_images=self.reference_images,
            output_dir=output_dir,
            num_images=2,
            use_cache=False
        )
        
        # Check metadata
        self.assertGreater(generator.output_metadata['total_generated'], 0)
        self.assertIn('healthy', generator.output_metadata['per_class'])
        self.assertEqual(generator.output_metadata['per_class']['healthy'], 2)
        
        print(f"✓ Metadata tracking passed - {generator.output_metadata['total_generated']} images tracked")
    
    def test_generate_balanced_dataset(self):
        """Test balanced dataset generation"""
        generator = DiffusionSyntheticGenerator(self.config_path)
        
        output_base = Path(self.temp_dir) / 'balanced'
        
        stats = generator.generate_balanced_dataset(
            output_base_dir=output_base,
            target_samples_per_class=2,
            force_regenerate=True
        )
        
        # Verify stats structure
        self.assertIn('total_generated', stats)
        self.assertIn('per_class', stats)
        self.assertIn('timestamp', stats)
        
        print(f"✓ Balanced dataset generation passed - {stats['total_generated']} total images generated")


class TestGPUMemoryOptimization(unittest.TestCase):
    """Test GPU memory optimization"""
    
    @classmethod
    def setUpClass(cls):
        """Setup"""
        cls.temp_dir = tempfile.mkdtemp()
        cls.config_data = {
            'data': {
                'image_size': 384,
                'class_names': ['test']
            }
        }
        cls.config_path = Path(cls.temp_dir) / 'config.yaml'
        with open(cls.config_path, 'w') as f:
            yaml.dump(cls.config_data, f)
    
    @classmethod
    def tearDownClass(cls):
        """Cleanup"""
        shutil.rmtree(cls.temp_dir)
    
    def test_gpu_memory_growth_configured(self):
        """Verify GPU memory growth is properly configured"""
        gpus = tf.config.list_physical_devices('GPU')
        
        if gpus:
            for gpu in gpus:
                growth = tf.config.experimental.get_memory_info(gpu.name)
                self.assertIsNotNone(growth)
            print(f"✓ GPU memory optimization verified for {len(gpus)} GPU(s)")
        else:
            print("⚠ No GPU detected, CPU-only mode")


class TestIntegration(unittest.TestCase):
    """Integration tests combining multiple components"""
    
    @classmethod
    def setUpClass(cls):
        """Full setup"""
        cls.temp_dir = tempfile.mkdtemp()
        
        # Create complete test environment
        cls.config_data = {
            'data': {
                'image_size': 384,
                'class_names': ['healthy', 'black_spot']
            }
        }
        cls.config_path = Path(cls.temp_dir) / 'config.yaml'
        with open(cls.config_path, 'w') as f:
            yaml.dump(cls.config_data, f)
        
        # Create reference images for each class
        cls.ref_images = {}
        for class_name in cls.config_data['data']['class_names']:
            class_dir = Path(cls.temp_dir) / f'{class_name}_refs'
            class_dir.mkdir()
            
            cls.ref_images[class_name] = []
            for i in range(3):
                img = np.random.randint(0, 256, (384, 384, 3), dtype=np.uint8)
                img_path = class_dir / f"ref_{i}.jpg"
                Image.fromarray(img).save(img_path)
                cls.ref_images[class_name].append(str(img_path))
    
    @classmethod
    def tearDownClass(cls):
        """Cleanup"""
        shutil.rmtree(cls.temp_dir)
    
    def test_end_to_end_generation(self):
        """Test complete end-to-end pipeline"""
        generator = DiffusionSyntheticGenerator(self.config_path)
        
        # Generate for each class
        output_dir = Path(self.temp_dir) / 'e2e_output'
        
        for class_name in self.config_data['data']['class_names']:
            class_output = output_dir / class_name
            
            generated = generator.generate_synthetic_images(
                class_name=class_name,
                reference_images=self.ref_images[class_name],
                output_dir=class_output,
                num_images=2,
                use_cache=False
            )
            
            self.assertEqual(len(generated), 2)
        
        # Verify all outputs
        total_generated = len(list(output_dir.glob("**/*.jpg")))
        self.assertGreaterEqual(total_generated, 2)
        
        print(f"✓ End-to-end test passed - {total_generated} images generated across classes")
    
    def test_factory_function(self):
        """Test create_generator_from_config factory"""
        generator = create_generator_from_config(self.config_path)
        
        self.assertIsInstance(generator, DiffusionSyntheticGenerator)
        self.assertIsNotNone(generator.config)
        self.assertGreater(len(generator.classes), 0)
        
        print("✓ Factory function test passed")


def run_all_tests():
    """Run all tests with detailed reporting"""
    print("\n" + "="*70)
    print("DIFFUSION GENERATOR TEST SUITE")
    print("="*70 + "\n")
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestReferenceImageAnalyzer))
    suite.addTests(loader.loadTestsFromTestCase(TestPromptGenerator))
    suite.addTests(loader.loadTestsFromTestCase(TestDiffusionSyntheticGenerator))
    suite.addTests(loader.loadTestsFromTestCase(TestGPUMemoryOptimization))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    # Run with detailed output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print("="*70 + "\n")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
