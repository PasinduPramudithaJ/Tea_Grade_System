
import random
import shutil
from pathlib import Path
from collections import defaultdict

# ==================================================
# 1. CONFIGURATION
# ==================================================
BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "Tea_Dataset"
OUTPUT_DIR = BASE_DIR / "data" /"raw"

GRADES = ["OP", "BOP", "BOPF"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}

RANDOM_SEED = 42

# None = automatically select maximum balanced count
# Example: 500 = select 500 images per grade
IMAGES_PER_CLASS = None

random.seed(RANDOM_SEED)

# ==================================================
# 2. COLLECT IMAGES FROM ALL REGIONS
# ==================================================

grade_images = defaultdict(list)

for region_folder in SOURCE_DIR.iterdir():

    if not region_folder.is_dir():
        continue

    print(f"\nScanning region: {region_folder.name}")

    for grade in GRADES:

        grade_folder = region_folder / grade

        if not grade_folder.is_dir():
            continue

        # Recursively collect images from nested folders
        images = [
            img for img in grade_folder.rglob("*")
            if img.is_file()
            and img.suffix.lower() in IMAGE_EXTENSIONS
        ]

        grade_images[grade].extend(images)

        print(f"  {grade}: {len(images)} images")

# ==================================================
# 3. DISPLAY TOTAL AVAILABLE IMAGES
# ==================================================

print("\n========== ORIGINAL DATASET ==========")

for grade in GRADES:
    print(f"{grade}: {len(grade_images[grade])}")

# ==================================================
# 4. DETERMINE BALANCED DATASET SIZE
# ==================================================

if any(len(grade_images[g]) == 0 for g in GRADES):
    raise ValueError(
        "One or more tea grades have no images. "
        "Check the folder names and source directory."
    )

balanced_count = min(
    len(grade_images[grade]) for grade in GRADES
)

if IMAGES_PER_CLASS is not None:
    balanced_count = min(
        balanced_count,
        IMAGES_PER_CLASS
    )

print(f"\nImages per grade: {balanced_count}")

# ==================================================
# 5. RANDOMLY SELECT IMAGES
# ==================================================

selected_images = {}

for grade in GRADES:

    selected_images[grade] = random.sample(
        grade_images[grade],
        balanced_count
    )

# ==================================================
# 6. CREATE OUTPUT DATASET
# ==================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for grade in GRADES:

    output_folder = OUTPUT_DIR / grade
    output_folder.mkdir(parents=True, exist_ok=True)

    for index, image_path in enumerate(
        selected_images[grade], start=1
    ):

        new_filename = (
            f"{grade}_{index:05d}"
            f"{image_path.suffix.lower()}"
        )

        destination = output_folder / new_filename

        shutil.copy2(image_path, destination)

# ==================================================
# 7. FINAL DATASET SUMMARY
# ==================================================

print("\n========== BALANCED DATASET ==========")

total_images = 0

for grade in GRADES:

    count = len(selected_images[grade])
    total_images += count

    print(f"{grade}: {count} images")

print("--------------------------------------")
print(f"Total images: {total_images}")
print(f"Output directory: {OUTPUT_DIR}")
print("======================================")