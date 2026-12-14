"""Dataset pairing tests; no PyTorch or YeNet installation required."""
import ast
import tempfile
import unittest
from pathlib import Path

import numpy as np


source = Path(__file__).with_name('arguments_multi.py').read_text(encoding='utf-8')
tree = ast.parse(source)
names = {'find_images', 'index_by_stem', 'build_image_pairs', 'build_grouped_samples'}
selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
namespace = {'np': np, 'Path': Path, 'IMAGE_EXTENSIONS': {'.bmp', '.png', '.pgm', '.tif', '.tiff'}}
exec(compile(ast.Module(body=selected, type_ignores=[]), '<dataset-only>', 'exec'), namespace)


class PairingTests(unittest.TestCase):
    def test_group_split_and_balance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for subdir in ('cover', 'hugo', 'wow', 's_uniward'):
                (root / subdir).mkdir()
                for i in range(10):
                    (root / subdir / f'{i}.bmp').touch()
            cover, groups = namespace['build_image_pairs'](
                root / 'cover', [root / 'hugo', root / 'wow', root / 's_uniward'], 10)
            (train_files, train_labels), (val_files, val_labels) = namespace['build_grouped_samples'](
                cover, groups, 0.2, 314)
            self.assertEqual((len(train_files), len(val_files)), (48, 12))
            self.assertEqual((int(sum(train_labels)), int(sum(val_labels))), (24, 6))
            train_stems = {Path(p).stem for p in train_files}
            val_stems = {Path(p).stem for p in val_files}
            self.assertFalse(train_stems & val_stems)

    def test_missing_method_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for subdir in ('cover', 'hugo'):
                (root / subdir).mkdir()
            for name in ('1.bmp', '2.bmp'):
                (root / 'cover' / name).touch()
            (root / 'hugo' / '1.bmp').touch()
            with self.assertRaises(ValueError):
                namespace['build_image_pairs'](root / 'cover', [root / 'hugo'], 2)


if __name__ == '__main__':
    unittest.main()
