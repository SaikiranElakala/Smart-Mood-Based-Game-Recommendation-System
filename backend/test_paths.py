from pathlib import Path
from PIL import Image

base_dir = Path(__file__).resolve().parent
assets_dir = base_dir / "assets"

print("Testing Image.open on all assets:")
for f in assets_dir.iterdir():
    if f.suffix.lower() in ['.png', '.jpg', '.jpeg']:
        try:
            img = Image.open(f)
            img.verify() # Verify image integrity
            print(f"  {f.name}: OK")
        except Exception as e:
            print(f"  {f.name}: ERROR - {e}")
