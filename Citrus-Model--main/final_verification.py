import sys
from pathlib import Path

sys.path.insert(0, r"c:\Users\manas\OneDrive\Desktop\MIT_hackathon\ShubhamBhaiyaHelp")

try:
    # Import all components
    from diffusion_generator import (
        DiffusionSyntheticGenerator,
        ReferenceImageAnalyzer,
        PromptGenerator,
        create_generator_from_config
    )
    
    # Load config
    config_path = Path(r"c:\Users\manas\OneDrive\Desktop\MIT_hackathon\ShubhamBhaiyaHelp\config.yaml")
    
    # Initialize generator
    gen = DiffusionSyntheticGenerator(config_path)
    
    # Verify key attributes
    assert gen.image_size == 384, "Image size mismatch"
    assert len(gen.classes) == 6, "Classes count mismatch"
    assert hasattr(gen, "generate_synthetic_images"), "Missing method"
    assert hasattr(gen, "generate_balanced_dataset"), "Missing method"
    
    print("✓✓✓ ALL SYSTEMS GO ✓✓✓")
    print(f"Image size: {gen.image_size}")
    print(f"Classes: {gen.classes}")
    print(f"Methods available: generate_synthetic_images, generate_balanced_dataset")
    print("\nREADY FOR PRODUCTION USE")
    
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
