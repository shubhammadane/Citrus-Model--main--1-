import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import yaml

sys.path.insert(0, r'c:\Users\manas\OneDrive\Desktop\MIT_hackathon\ShubhamBhaiyaHelp')

# Create a mock config if config.yaml doesn't exist or is invalid for this test
config_path = Path(r'c:\Users\manas\OneDrive\Desktop\MIT_hackathon\ShubhamBhaiyaHelp\config.yaml')
if not config_path.exists():
    config = {
        'model_id': 'runwayml/stable-diffusion-v1-5',
        'device': 'cpu',
        'cache_dir': 'cache'
    }
    with open(config_path, 'w') as f:
        yaml.dump(config, f)

from diffusion_generator import DiffusionSyntheticGenerator

# Create temporary test images
with tempfile.TemporaryDirectory() as tmpdir:
    tmpdir = Path(tmpdir)
    
    # Create test reference images
    ref_dir = tmpdir / 'refs'
    ref_dir.mkdir()
    
    for i in range(3):
        img = np.random.randint(50, 200, (384, 384, 3), dtype=np.uint8)
        Image.fromarray(img).save(ref_dir / f'ref_{i}.jpg')
    
    ref_images = [str(p) for p in ref_dir.glob('*.jpg')]
    
    # Try to generate
    try:
        gen = DiffusionSyntheticGenerator(config_path)
        
        output_dir = tmpdir / 'output'
        output_dir.mkdir()
        
        print("Starting generation test...")
        generated = gen.generate_synthetic_images(
            class_name='healthy',
            reference_images=ref_images,
            output_dir=output_dir,
            num_images=2,
            use_cache=False
        )
        
        print("✓ Image generation successful!")
        print(f"  Generated {len(generated)} images")
        
        # Verify generated images
        for gen_path in generated:
            gen_path = Path(gen_path)
            if gen_path.exists():
                img = Image.open(gen_path)
                print(f"  ✓ {gen_path.name}: {img.size}")
            else:
                print(f"  ✗ {gen_path.name}: FILE NOT FOUND")
                
    except Exception as e:
        print(f"✗ Generation failed: {e}")
        import traceback
        traceback.print_exc()
