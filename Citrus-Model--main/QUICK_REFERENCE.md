# CitrusDiff-ViT Quick Reference Card

## 🚀 Common Commands

### Installation
```bash
./install.sh                    # Automated setup
source venv/bin/activate        # Activate environment
```

### Running Pipeline
```bash
# Full pipeline (8 hours on RTX 3080)
python main_pipeline.py --config config.yaml

# Baseline only (2 hours)
python main_pipeline.py --no-synthetic

# Resume training
python main_pipeline.py --resume checkpoints/last.ckpt

# Individual phases
python main_pipeline.py --phase data        # Just preprocessing
python main_pipeline.py --phase synthetic   # Just generation
python main_pipeline.py --phase train       # Just training
python main_pipeline.py --phase eval        # Just evaluation
```

### Testing
```bash
python tests/test_all.py        # Run all tests
nvidia-smi                      # Check GPU status
```

---

## 📁 Key File Locations

```
config.yaml                     # ← Edit dataset path here
main_pipeline.py                # ← Run this
data/results/                   # ← Results saved here
  ├── evaluation_results.csv    # Metrics
  ├── confusion_matrix.png      # Visual results
  └── visualizations/gradcam/   # Explainability
checkpoints/                    # ← Best models saved here
```

---

## ⚙️ Configuration Quick Tweaks

### Speed up training (lower accuracy)
```yaml
diffusion:
  num_synthetic_per_class: 500        # Default: 2000
  controlnet:
    enabled: false                    # Default: true

training:
  max_epochs: 100                     # Default: 200
  batch_size: 32                      # Default: 64
```

### Increase accuracy (slower)
```yaml
model:
  name: "swin_transformer_v2_small"   # Default: tiny

diffusion:
  num_synthetic_per_class: 3000       # Default: 2000

training:
  max_epochs: 250                     # Default: 200
```

### CPU-only mode
```yaml
hardware:
  accelerator: "cpu"                  # Default: gpu
  devices: 1

training:
  batch_size: 8                       # Default: 64
  precision: "32"                     # Default: 16-mixed
```

### Debug mode (fast iterations)
```yaml
diffusion:
  num_synthetic_per_class: 50         # Just a few samples

training:
  max_epochs: 5
  batch_size: 4
```

---

## 🐛 Troubleshooting Cheat Sheet

| Error | Fix |
|-------|-----|
| `CUDA out of memory` | Reduce `batch_size` to 16 or 8 |
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| `Dataset not found` | Update `data.root_dir` in config.yaml |
| Training stuck at 40% | Check data paths, verify images load |
| Accuracy not improving | Reduce learning rate to 5e-5 |
| Diffusion too slow | Set `controlnet.enabled: false` |

---

## 📊 Expected Timings (RTX 3080)

| Phase | Duration |
|-------|----------|
| Data preprocessing | 5 min |
| Synthetic generation | 4-6 hours |
| Training (200 epochs) | 2-4 hours |
| Evaluation | 5 min |
| **Total** | **~8 hours** |

---

## 🎯 Target Metrics

| Metric | Baseline | Target | Status |
|--------|----------|--------|--------|
| Accuracy | 86.42% | 96-98% | ✅ Expected |
| Precision | ~0.85 | 0.95+ | ✅ Expected |
| Recall | ~0.85 | 0.95+ | ✅ Expected |
| F1-Score | ~0.85 | 0.95+ | ✅ Expected |

---

## 🔑 Key Performance Indicators

### Training is working if:
- ✅ Train loss decreases steadily
- ✅ Val accuracy > 90% by epoch 50
- ✅ Train/val curves don't diverge much

### Training is broken if:
- ❌ Loss stuck or increasing
- ❌ Accuracy stuck at ~16% (random guessing)
- ❌ NaN losses appear

### Results are good if:
- ✅ Test accuracy > 95%
- ✅ Confusion matrix has strong diagonal
- ✅ Grad-CAM highlights lesions

---

## 💡 Quick Tips

1. **Start small:** Run baseline first to verify setup
2. **Monitor early:** Check first 10 epochs closely
3. **Save often:** Checkpoints save every epoch (automatic)
4. **Visualize:** Use W&B for real-time monitoring
5. **Test first:** `python tests/test_all.py` before full run

---

## 📞 Emergency Checklist

Something broken? Check these in order:

- [ ] Virtual environment activated?
- [ ] Config.yaml paths correct?
- [ ] GPU working? (`nvidia-smi`)
- [ ] Enough disk space? (50GB+)
- [ ] Dataset structure correct?
- [ ] Dependencies installed? (`pip list | grep torch`)

---

## 🎓 Learning Resources

- **README.md** - Full project documentation
- **USAGE_GUIDE.md** - Step-by-step tutorial
- **SUMMARY.md** - Architecture deep dive
- **src/*.py** - Well-commented source code

---

## 📈 Validation Workflow

```
Day 1: Setup + Data Preprocessing (1 hour)
├── Install dependencies
├── Prepare dataset
└── Run Phase 1

Day 2: Baseline Training (2 hours)
├── Train without synthetic data
├── Verify ~86% accuracy
└── Confirm setup works

Day 3-4: Full Pipeline (8 hours)
├── Generate synthetic data (overnight)
├── Train full model (next day)
└── Evaluate and analyze

Day 5: Analysis + Deployment
├── Review results
├── Run ablation studies
└── Export model for deployment
```

---

**Print this card and keep it handy!**

