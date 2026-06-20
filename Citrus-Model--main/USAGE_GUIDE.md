# CitrusDiff-ViT: Complete Step-by-Step Usage Guide

This guide walks you through the entire process from installation to getting results.

---

## 📋 Prerequisites

- **Python**: 3.10 or higher
- **GPU**: NVIDIA GPU with 10GB+ VRAM (RTX 3060/3070/3080 or better recommended)
  - Or use CPU (slower, set `hardware.accelerator: "cpu"` in config)
- **RAM**: 16GB+ recommended
- **Storage**: 50GB+ free space (for synthetic images)

---

## 🔧 Step 1: Installation

### Option A: Automated Installation (Recommended)

```bash
# Navigate to project directory
cd citrusdiff_vit

# Make install script executable
chmod +x install.sh

# Run installer
./install.sh
```

### Option B: Manual Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install PyTorch (CUDA 11.8 - adjust for your system)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt
```

**Verify installation:**
```bash
python -c "import torch; print(f'PyTorch {torch.__version__} installed')"
python -c "import timm; print(f'timm {timm.__version__} installed')"
```

---

## 📂 Step 2: Prepare Your Dataset

### 2.1 Dataset Organization

Create the following folder structure:

```
/your/dataset/path/
├── Canker/
│   ├── canker_001.jpg
│   ├── canker_002.jpg
│   └── ... (163 images total from paper)
├── Black_Spot/
│   ├── blackspot_001.jpg
│   └── ... (171 images)
├── Greening/
│   ├── greening_001.jpg
│   └── ... (204 images)
├── Healthy/
│   ├── healthy_001.jpg
│   └── ... (167 images)
├── Leaf_Blast/
│   ├── leafblast_001.jpg
│   └── ... (115 images)
└── Melanose/
    ├── melanose_001.jpg
    └── ... (114 images)
```

**Important Notes:**
- Folder names must match exactly (case-sensitive): `Canker`, `Black_Spot`, `Greening`, `Healthy`, `Leaf_Blast`, `Melanose`
- Supported formats: `.jpg`, `.jpeg`, `.png`
- Images will be automatically resized to 384×384 pixels

### 2.2 Update Configuration

Edit `config.yaml`:

```yaml
data:
  root_dir: "/path/to/your/dataset"  # ← UPDATE THIS LINE
```

Example:
```yaml
data:
  root_dir: "/home/user/datasets/citrus_diseases"
```

---

## 🚀 Step 3: Run the Pipeline

### Quick Start (Full Pipeline)

```bash
# Activate virtual environment
source venv/bin/activate

# Run complete pipeline
python main_pipeline.py --config config.yaml
```

This will execute all 5 phases:
1. ✅ Data preprocessing & analysis
2. ✅ Synthetic image generation (4-6 hours on RTX 3080)
3. ✅ DataLoader creation
4. ✅ Model training (2-4 hours on RTX 3080)
5. ✅ Comprehensive evaluation

**Expected output:**
```
═══════════════════════════════════════
    CitrusDiff-ViT Pipeline v1.0    
═══════════════════════════════════════

✓ Loaded configuration from config.yaml
✓ Set random seed: 42
✓ Created output directories

═══ PHASE 1: DATA PREPROCESSING ═══

📊 Analyzing Dataset...
...
```

### Advanced Options

#### Run Baseline Model (No Synthetic Data)

```bash
# Skip synthetic generation to compare with original paper
python main_pipeline.py --config config.yaml --no-synthetic
```

#### Resume Training from Checkpoint

```bash
# If training was interrupted
python main_pipeline.py --config config.yaml --resume checkpoints/citrusdiff-vit-epoch=50.ckpt
```

#### Run Individual Phases

```bash
# Only data preprocessing
python main_pipeline.py --config config.yaml --phase data

# Only synthetic generation
python main_pipeline.py --config config.yaml --phase synthetic

# Only training
python main_pipeline.py --config config.yaml --phase train

# Only evaluation
python main_pipeline.py --config config.yaml --phase eval
```

---

## 📊 Step 4: Monitor Training

### Option A: Terminal Output

Watch training progress in real-time:
```
Epoch 25/200: 100%|██████████| 123/123 [02:15<00:00, 1.09s/it]
train_loss: 0.2341 | train_acc: 0.9156 | val_acc: 0.9024
```

### Option B: Weights & Biases (Recommended)

Enable W&B logging in `config.yaml`:

```yaml
logging:
  use_wandb: true
  wandb_project: "citrusdiff-vit"
  wandb_entity: "your-wandb-username"  # Create account at wandb.ai
```

Then monitor at: `https://wandb.ai/your-username/citrusdiff-vit`

You'll see:
- Real-time loss curves
- Accuracy metrics
- Learning rate schedule
- GPU utilization
- Sample predictions

---

## 📈 Step 5: View Results

After pipeline completes, results are saved in:

```
data/results/
├── evaluation_results.csv      # Overall metrics
├── mcnemar_test.csv            # Statistical comparison
├── confusion_matrix.png        # Confusion matrix heatmap
├── per_class_metrics.png       # Bar chart of per-class F1/precision/recall
└── visualizations/
    ├── gradcam/                # Grad-CAM explainability images
    │   ├── gradcam_Canker_012.png
    │   ├── gradcam_BlackSpot_034.png
    │   └── ...
    └── dataset_analysis.png    # Dataset statistics
```

### Interpreting Results

**evaluation_results.csv:**
```csv
accuracy,precision_macro,recall_macro,f1_macro
0.9678,0.9642,0.9651,0.9646
```

**Expected Performance:**
- ✅ Accuracy > 96%: Excellent
- ⚠️ Accuracy 92-96%: Good (check per-class metrics)
- ❌ Accuracy < 92%: Something went wrong (check logs)

---

## 🎯 Step 6: Use the Trained Model

### Load Best Checkpoint

```python
import torch
from src.model import CitrusDiffViT
import yaml

# Load config
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Create model
model = CitrusDiffViT(config)

# Load best checkpoint
checkpoint = torch.load('checkpoints/citrusdiff-vit-best.ckpt')
model.load_state_dict(checkpoint['state_dict'])
model.eval()

print("Model loaded successfully!")
```

### Predict on New Image

```python
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch.nn.functional as F

# Load and preprocess image
transform = A.Compose([
    A.Resize(384, 384),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

image = Image.open('path/to/new/leaf.jpg')
image_array = np.array(image.convert('RGB'))
transformed = transform(image=image_array)
image_tensor = transformed['image'].unsqueeze(0)

# Predict
with torch.no_grad():
    logits = model(image_tensor)
    probs = F.softmax(logits, dim=1)
    pred_class = logits.argmax(dim=1).item()
    confidence = probs[0, pred_class].item()

class_names = ['Canker', 'Black_Spot', 'Greening', 'Healthy', 'Leaf_Blast', 'Melanose']
print(f"Prediction: {class_names[pred_class]} ({confidence:.2%} confidence)")
```

---

## ⚙️ Step 7: Customize for Your Needs

### Adjust Training Hyperparameters

Edit `config.yaml`:

```yaml
training:
  max_epochs: 150              # Reduce if overfitting, increase if underfitting
  batch_size: 32               # Reduce if OOM error
  learning_rate: 5.0e-5        # Try 5e-5, 1e-4, 2e-4
  
  early_stopping:
    patience: 15               # Stop if no improvement for N epochs
```

### Change Model Architecture

```yaml
model:
  name: "swin_transformer_v2_small"  # Larger model (50M params)
  # Or: "convnext_tiny" for faster training
```

### Reduce Synthetic Data (Faster Training)

```yaml
diffusion:
  num_synthetic_per_class: 500  # Reduce from 2000 to 500
  controlnet:
    enabled: false              # Faster generation, lower quality
```

### CPU-Only Mode

```yaml
hardware:
  accelerator: "cpu"
  devices: 1

training:
  batch_size: 8                # Much smaller for CPU
  precision: "32"              # No mixed precision on CPU
```

---

## 🐛 Common Issues & Solutions

### Issue 1: CUDA Out of Memory

**Error:** `RuntimeError: CUDA out of memory`

**Solution:**
```yaml
# In config.yaml, reduce batch size
training:
  batch_size: 16  # Or even 8

# Or enable gradient accumulation (effective batch = 16 * 4 = 64)
training:
  batch_size: 16
  accumulate_grad_batches: 4
```

### Issue 2: Synthetic Generation Too Slow

**Error:** Diffusion taking >12 hours

**Solution:**
```yaml
# Disable ControlNet (faster but less precise)
diffusion:
  controlnet:
    enabled: false
  num_synthetic_per_class: 1000  # Reduce from 2000

# Or use smaller model
diffusion:
  model_name: "CompVis/stable-diffusion-v1-4"  # Smaller than 2.1
```

### Issue 3: Model Not Learning

**Symptoms:** Validation accuracy stuck at ~40-50%

**Solutions:**
1. Check data loading:
   ```python
   # Verify images load correctly
   from src.data_preprocessing import DataPreprocessor
   preprocessor = DataPreprocessor(config)
   df = preprocessor.analyze_dataset(Path('/your/dataset'))
   ```

2. Reduce learning rate:
   ```yaml
   training:
     learning_rate: 5.0e-5  # Instead of 1e-4
   ```

3. Check for data leakage:
   ```bash
   # Verify train/val/test splits don't overlap
   python -c "
   import pandas as pd
   train = pd.read_csv('data/train_split.csv')
   test = pd.read_csv('data/test_split.csv')
   overlap = set(train['path']) & set(test['path'])
   print(f'Overlap: {len(overlap)} files')
   "
   ```

### Issue 4: Import Errors

**Error:** `ModuleNotFoundError: No module named 'X'`

**Solution:**
```bash
# Ensure virtual environment is activated
source venv/bin/activate

# Reinstall dependencies
pip install -r requirements.txt

# Or install specific missing package
pip install <package-name>
```

---

## 📞 Getting Help

1. **Check logs:** All phases log to console and to files
2. **Review config:** Ensure `config.yaml` paths are correct
3. **Test components:** Run `python tests/test_all.py`
4. **Check GPU:** `nvidia-smi` to verify GPU availability

**Still stuck?** Open an issue with:
- Full error traceback
- Your `config.yaml` (redact paths)
- Output of `nvidia-smi` (if using GPU)
- Dataset size and structure

---

## 🎓 Understanding the Output

### Confusion Matrix

```
Predicted →
True ↓      Canker  BlackSpot  Greening  Healthy  ...
Canker       95%      2%         1%        0%     ...
BlackSpot     1%     94%         2%        0%     ...
...
```

**Reading:**
- Diagonal = correct predictions (darker = better)
- Off-diagonal = confusion between classes
- Look for high off-diagonal values (indicates confusion)

### Grad-CAM Visualizations

```
[Original Image] [Heatmap] [Overlay]
```

**Interpretation:**
- Red/yellow areas = high importance (model focuses here)
- Blue areas = low importance
- Good: Heatmap highlights actual lesions
- Bad: Heatmap focuses on background/healthy tissue

---

## 🚀 Next Steps

After successful training:

1. **Fine-tune:** Experiment with hyperparameters for even better results
2. **Deploy:** Export model for mobile/edge deployment
3. **Extend:** Add new disease classes or crops
4. **Share:** Publish results and contribute improvements

---

**Congratulations!** You now have a state-of-the-art citrus disease detection system.

