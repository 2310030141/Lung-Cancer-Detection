
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
from PIL import Image

DATASET_DIR = Path("raw_data/complete_dataset/dataset/train")

classes = ["bengin", "malignant", "normal"]
extensions = {".jpg", ".jpeg", ".png", ".bmp"}

hash_map = defaultdict(list)
corrupted = []
total = 0

for class_name in classes:
    class_dir = DATASET_DIR / class_name
    images = [
        p for p in class_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]

    print(f"\n{class_name}: {len(images)} images")

    for image_path in images:
        total += 1

        try:
            with Image.open(image_path) as img:
                img.verify()

            file_hash = hashlib.sha256(
                image_path.read_bytes()
            ).hexdigest()

            hash_map[file_hash].append(str(image_path))

        except Exception:
            corrupted.append(str(image_path))

duplicates = {
    key: paths for key, paths in hash_map.items()
    if len(paths) > 1
}

print("\n========== DATASET INSPECTION ==========")
print("Total images:", total)
print("Corrupted images:", len(corrupted))
print("Duplicate groups:", len(duplicates))

if corrupted:
    print("\nCorrupted files:")
    for path in corrupted:
        print(path)

print("\nInspection completed.")
