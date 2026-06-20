"""
Quick test to verify data_preprocessing output and dataset functionality
"""
import tensorflow as tf
from data_preprocessing import DataPreprocessor, create_stratified_split, create_dataloaders
from pathlib import Path
import yaml

# Load config
config_path = Path(__file__).parent / 'config.yaml'
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

# Initialize preprocessor
preprocessor = DataPreprocessor(config)
current_dir = Path(__file__).parent

print("\n" + "="*80)
print("TESTING DATA PREPROCESSING PIPELINE")
print("="*80)

# Test 1: Load images
print("\n[TEST 1] Loading images from local folders...")
try:
    image_paths, labels, class_names = preprocessor.load_images_from_folders(current_dir)
    print(f"✓ Successfully loaded {len(image_paths)} images")
    print(f"✓ Found {len(class_names)} classes: {class_names}")
    assert len(image_paths) == len(labels), "Image paths and labels mismatch!"
    print("✓ Image paths and labels aligned correctly")
except Exception as e:
    print(f"✗ Failed: {e}")
    exit(1)

# Test 2: Create stratified splits
print("\n[TEST 2] Creating stratified train/val/test splits...")
try:
    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = create_stratified_split(
        image_paths, labels, config
    )
    total = len(train_paths) + len(val_paths) + len(test_paths)
    print(f"✓ Train split: {len(train_paths)} images ({len(train_paths)/total*100:.1f}%)")
    print(f"✓ Val split: {len(val_paths)} images ({len(val_paths)/total*100:.1f}%)")
    print(f"✓ Test split: {len(test_paths)} images ({len(test_paths)/total*100:.1f}%)")
    assert total == len(image_paths), "Split totals don't match original dataset!"
    print("✓ All splits sum to original dataset size")
except Exception as e:
    print(f"✗ Failed: {e}")
    exit(1)

# Test 3: Create TensorFlow datasets
print("\n[TEST 3] Creating TensorFlow datasets...")
try:
    train_ds, val_ds, test_ds = create_dataloaders(
        train_paths, train_labels,
        val_paths, val_labels,
        test_paths, test_labels,
        config
    )
    print("✓ TensorFlow datasets created successfully")
except Exception as e:
    print(f"✗ Failed: {e}")
    exit(1)

# Test 4: Load and verify a batch
print("\n[TEST 4] Loading and verifying a training batch...")
try:
    batch_size = config['training']['batch_size']
    image_size = config['data']['image_size']
    
    for images, labels_batch in train_ds.take(1):
        print(f"✓ Batch images shape: {images.shape} (expected: [{batch_size}, {image_size}, {image_size}, 3])")
        print(f"✓ Batch labels shape: {labels_batch.shape} (expected: [{batch_size}])")
        
        # Verify data types
        assert images.dtype == tf.float32, f"Images should be float32, got {images.dtype}"
        assert labels_batch.dtype == tf.int32, f"Labels should be int32, got {labels_batch.dtype}"
        print("✓ Data types correct (float32 for images, int32 for labels)")
        
        # Verify value ranges
        assert images.numpy().min() >= 0.0, "Image values should be >= 0.0"
        assert images.numpy().max() <= 1.0, "Image values should be <= 1.0"
        print(f"✓ Image value range correct: [{images.numpy().min():.3f}, {images.numpy().max():.3f}]")
        
        # Verify labels
        assert labels_batch.numpy().min() >= 0, f"Labels should be >= 0"
        assert labels_batch.numpy().max() < len(class_names), f"Labels should be < {len(class_names)}"
        print(f"✓ Label range correct: [{labels_batch.numpy().min()}, {labels_batch.numpy().max()}]")
        
except Exception as e:
    print(f"✗ Failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Test 5: Iterate through multiple batches
print("\n[TEST 5] Iterating through multiple batches...")
try:
    train_batches = 0
    train_samples = 0
    for images, labels_batch in train_ds:
        train_batches += 1
        train_samples += images.shape[0]
    
    print(f"✓ Train dataset: {train_batches} batches, {train_samples} total samples")
    assert train_samples == len(train_paths), f"Train dataset sample count mismatch!"
    
    val_batches = 0
    val_samples = 0
    for images, labels_batch in val_ds:
        val_batches += 1
        val_samples += images.shape[0]
    
    print(f"✓ Val dataset: {val_batches} batches, {val_samples} total samples")
    assert val_samples == len(val_paths), f"Val dataset sample count mismatch!"
    
    test_batches = 0
    test_samples = 0
    for images, labels_batch in test_ds:
        test_batches += 1
        test_samples += images.shape[0]
    
    print(f"✓ Test dataset: {test_batches} batches, {test_samples} total samples")
    assert test_samples == len(test_paths), f"Test dataset sample count mismatch!"
    
except Exception as e:
    print(f"✗ Failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Test 6: Check GPU availability
print("\n[TEST 6] Checking GPU availability...")
try:
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU(s) detected: {len(gpus)}")
        for gpu in gpus:
            print(f"  - {gpu.name}")
    else:
        print("⚠ No GPU detected (CPU will be used)")
        print("  To enable GPU, install: tensorflow[and-cuda]")
except Exception as e:
    print(f"✗ Failed: {e}")

print("\n" + "="*80)
print("ALL TESTS PASSED!")
print("="*80)
print("\nThe data preprocessing pipeline is working correctly and ready for training!")
print(f"✓ Total images: {len(image_paths)}")
print(f"✓ Classes: {', '.join(class_names)}")
print(f"✓ Train samples: {len(train_paths)}")
print(f"✓ Val samples: {len(val_paths)}")
print(f"✓ Test samples: {len(test_paths)}")
print("="*80 + "\n")
