import os
from PIL import Image
from pathlib import Path

# Paths
images_dir = Path("data/interim/tiles/images")
masks_dir = Path("data/interim/tiles/masks")

masks_dir.mkdir(parents=True, exist_ok=True)

# Loop through all images
for img_path in sorted(images_dir.glob("*")):
    img = Image.open(img_path)
    w, h = img.size

    # Create a black mask of the same size
    mask = Image.new("L", (w, h), color=0)  # "L" = grayscale

    out_path = masks_dir / img_path.name
    mask.save(out_path)

    print("Created blank mask:", out_path)

