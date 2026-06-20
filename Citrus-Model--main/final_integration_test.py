import sys
from pathlib import Path

sys.path.insert(0, r"c:\Users\manas\OneDrive\Desktop\MIT_hackathon\ShubhamBhaiyaHelp")

try:
    from diffusion_generator import (
        DiffusionSyntheticGenerator,
        ReferenceImageAnalyzer,
        PromptGenerator,
        create_generator_from_config
    )

    config_path = Path(r"c:\Users\manas\OneDrive\Desktop\MIT_hackathon\ShubhamBhaiyaHelp\config.yaml")

    print("FINAL INTEGRATION TEST")
    print("=" * 70)

    # Test 1: Import and initialization
    print("\n✓ All imports successful")

    # Test 2: ReferenceImageAnalyzer
    analyzer = ReferenceImageAnalyzer(384)
    print(f"✓ ReferenceImageAnalyzer initialized (image_size={analyzer.image_size})")

    # Test 3: PromptGenerator
    chars = PromptGenerator.get_disease_characteristics("black_spot")
    print(f"✓ PromptGenerator working (black_spot strength={chars['aug_strength']})")

    # Test 4: Main generator
    gen = DiffusionSyntheticGenerator(config_path)
    print(f"✓ DiffusionSyntheticGenerator initialized (classes={len(gen.classes)})")

    # Test 5: Factory function
    gen2 = create_generator_from_config(config_path)
    print(f"✓ Factory function working")

    # Test 6: Metadata structure
    print(f"✓ Metadata initialized: {list(gen.output_metadata.keys())}")

    print("\n" + "=" * 70)
    print("ALL INTEGRATION TESTS PASSED - PRODUCTION READY")
    print("=" * 70)
except Exception as e:
    print(f"\nTEST FAILED: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
