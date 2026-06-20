#!/bin/bash
# Installation and verification script for CitrusDiff-ViT

set -e

echo "================================"
echo "CitrusDiff-ViT Setup & Verification"
echo "================================"
echo ""

# Check Python version
echo "1. Checking Python version..."
python_version=$(python3 --version 2>&1)
echo "   Found: $python_version"
echo ""

# Create virtual environment
echo "2. Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "   ✓ Virtual environment created"
else
    echo "   ✓ Virtual environment already exists"
fi
echo ""

# Activate virtual environment
echo "3. Activating virtual environment..."
source venv/bin/activate
echo "   ✓ Activated"
echo ""

# Install dependencies
echo "4. Installing dependencies..."
echo "   This may take several minutes..."
pip install --upgrade pip > /dev/null 2>&1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1
pip install pytorch-lightning timm albumentations opencv-python scikit-learn > /dev/null 2>&1
pip install pandas numpy matplotlib seaborn rich pyyaml tqdm > /dev/null 2>&1
echo "   ✓ Core dependencies installed"
echo ""

# Verify installation
echo "5. Verifying installation..."
python3 << 'EOF'
import sys
try:
    import torch
    import torchvision
    import pytorch_lightning as pl
    import timm
    import albumentations
    import cv2
    import sklearn
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import yaml
    from rich.console import Console
    
    print("   ✓ PyTorch:", torch.__version__)
    print("   ✓ PyTorch Lightning:", pl.__version__)
    print("   ✓ timm:", timm.__version__)
    print("   ✓ All core packages imported successfully!")
    
    # Quick smoke test
    console = Console()
    console.print("   ✓ Rich console working")
    
    # Test torch
    x = torch.randn(2, 3, 224, 224)
    assert x.shape == (2, 3, 224, 224)
    print("   ✓ Torch tensor operations working")
    
    sys.exit(0)
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)
EOF

if [ $? -eq 0 ]; then
    echo ""
    echo "================================"
    echo "✓ Installation successful!"
    echo "================================"
    echo ""
    echo "Next steps:"
    echo "1. Activate the virtual environment:"
    echo "   source venv/bin/activate"
    echo ""
    echo "2. Prepare your dataset (see README.md)"
    echo ""
    echo "3. Update config.yaml with your dataset path"
    echo ""
    echo "4. Run the pipeline:"
    echo "   python main_pipeline.py --config config.yaml"
    echo ""
else
    echo ""
    echo "✗ Installation verification failed"
    echo "Please check error messages above"
    exit 1
fi
