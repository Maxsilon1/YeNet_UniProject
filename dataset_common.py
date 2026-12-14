"""Shared lossless image IO for steganography datasets."""
from pathlib import Path
import numpy as np
from PIL import Image

EXTS = {'.bmp', '.png', '.pgm', '.tif', '.tiff'}

def covers(folder):
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    result = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTS)
    if not result:
        raise ValueError(f'No images in {root}')
    return root, result

def read_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('L'), dtype=np.uint8).copy()

def write_image(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f'Refusing overwrite: {path}')
    Image.fromarray(arr.astype(np.uint8)).save(path, format='BMP')
