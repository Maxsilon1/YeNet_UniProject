
from pathlib import Path
from collections import defaultdict
from PIL import Image
import numpy as np
import hashlib
import json

root = Path(
    "datasets/BOSSbase_1.01_bmp_256x256_cover_images"
)

hashes = defaultdict(list)

files = sorted(root.rglob("*.bmp"))

for i, path in enumerate(files, 1):
    with Image.open(path) as im:
        arr = np.array(im.convert("L"))

    h = hashlib.sha256(arr.tobytes()).hexdigest()
    hashes[h].append(str(path))

    if i % 1000 == 0:
        print(f"Checked {i}/{len(files)}")

duplicates = [
    paths for paths in hashes.values()
    if len(paths) > 1
]

print("\n--- DUPLICATE REPORT ---")

for group in duplicates:
    print("\nDuplicate group:")
    for path in group:
        print("  ", path)

print("\nTotal images:", len(files))
print("Unique images:", len(hashes))
print("Duplicate groups:", len(duplicates))
print("Extra copies:", len(files) - len(hashes))

with open("duplicates.json", "w") as f:
    json.dump(duplicates, f, indent=2)
