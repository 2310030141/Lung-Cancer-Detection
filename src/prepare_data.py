
from pathlib import Path
from collections import defaultdict, Counter
from sklearn.model_selection import StratifiedGroupKFold
import hashlib
import shutil
import csv

DATASET_DIR = Path("raw_data/complete_dataset/dataset/train")
OUTPUT_DIR = Path("processed_data")

CLASSES = ["bengin", "malignant", "normal"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Prevent accidental overwriting
if OUTPUT_DIR.exists():
    raise FileExistsError(
        "processed_data already exists. "
        "Rename or remove it before running this script again."
    )

paths = []
labels = []
groups = []

print("Loading dataset...")

# Read images and calculate hashes
for class_name in CLASSES:
    class_dir = DATASET_DIR / class_name

    if not class_dir.exists():
        raise FileNotFoundError(f"Missing folder: {class_dir}")

    for path in sorted(class_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            file_hash = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            paths.append(path)
            labels.append(class_name)
            groups.append(file_hash)

print("Total images:", len(paths))

# Check for duplicate images with conflicting labels
hash_labels = defaultdict(set)

for file_hash, label in zip(groups, labels):
    hash_labels[file_hash].add(label)

conflicts = {
    h: names for h, names in hash_labels.items()
    if len(names) > 1
}

if conflicts:
    print("ERROR: Identical images have different class labels.")
    for h, names in conflicts.items():
        print(h, names)

    raise ValueError(
        "Resolve cross-class duplicate labels before splitting."
    )

# First split: approximately 85% train/validation, 15% test
splitter1 = StratifiedGroupKFold(
    n_splits=7,
    shuffle=True,
    random_state=42
)

train_val_idx, test_idx = next(
    splitter1.split(paths, labels, groups)
)

# Second split: approximately 70% train, 15% validation
remaining_labels = [labels[i] for i in train_val_idx]
remaining_groups = [groups[i] for i in train_val_idx]

splitter2 = StratifiedGroupKFold(
    n_splits=6,
    shuffle=True,
    random_state=42
)

train_local, val_local = next(
    splitter2.split(
        train_val_idx,
        remaining_labels,
        remaining_groups
    )
)

train_idx = train_val_idx[train_local]
val_idx = train_val_idx[val_local]

splits = {
    "train": train_idx,
    "validation": val_idx,
    "test": test_idx
}

# Create folders and copy images
manifest = []

for split_name, indices in splits.items():
    for index in indices:
        source = paths[index]
        class_name = labels[index]

        destination_dir = OUTPUT_DIR / split_name / class_name
        destination_dir.mkdir(parents=True, exist_ok=True)

        destination = destination_dir / source.name

        # Avoid filename collisions
        if destination.exists():
            destination = destination_dir / (
                source.stem + "_" + groups[index][:10] + source.suffix
            )

        shutil.copy2(source, destination)

        manifest.append({
            "split": split_name,
            "class": class_name,
            "source": str(source),
            "destination": str(destination),
            "sha256": groups[index]
        })

# Save a record of the split
OUTPUT_DIR.mkdir(exist_ok=True)

with open(
    OUTPUT_DIR / "split_manifest.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "split", "class", "source",
            "destination", "sha256"
        ]
    )
    writer.writeheader()
    writer.writerows(manifest)

# Display final counts
print("\n========== DATASET SPLIT RESULTS ==========")

for split_name, indices in splits.items():
    print(f"\n{split_name.upper()}: {len(indices)} images")

    counts = Counter(labels[i] for i in indices)

    for class_name in CLASSES:
        print(f"  {class_name}: {counts[class_name]}")

print("\nTotal:", len(manifest))
print("Duplicate groups kept within individual splits.")
print("Manifest saved to:", OUTPUT_DIR / "split_manifest.csv")
print("\nDATASET PREPARATION COMPLETED!")
