"""Prepare original 512x512 images using Octave imresize before embedding."""
import argparse
from pathlib import Path
import tempfile
import generate_yenet_reference as g
from octave_backend import OctaveEngine


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--reference-dir', default='reference_octave_checked')
    p.add_argument('--octave-bin')
    a = p.parse_args()
    root, out = Path(a.input_dir).resolve(), Path(a.output_dir).resolve()
    if root == out or root in out.parents or out in root.parents:
        raise ValueError('Input and output trees must not overlap')
    if out.exists():
        raise FileExistsError(out)
    paths = g.files(root)
    targets = [src.relative_to(root).with_suffix('.pgm') for src in paths]
    if len(set(targets)) != len(targets):
        raise ValueError('Output filename collision')
    with OctaveEngine(a.reference_dir, a.octave_bin) as engine:
        out.mkdir(parents=True, exist_ok=False)
        metadata = dict(status='incomplete', backend=engine.version(), method='bicubic', antialiasing=True, size=[256,256], source=str(root), count=len(paths))
        g.atomic_json(out/'preprocess.json', metadata)
        with tempfile.TemporaryDirectory() as td:
            inp, tmp_out = Path(td)/'cover.pgm', Path(td)/'resized.pgm'
            for i,(src, target) in enumerate(zip(paths,targets),1):
                x = g.read_gray(src)
                if x.shape != (512,512):
                    raise ValueError(f'Expected 512x512: {src}')
                g.save_gray(inp,x)
                tmp_out.unlink(missing_ok=True)
                engine.resize(inp,tmp_out)
                y = g.read_gray(tmp_out)
                if y.shape != (256,256):
                    raise ValueError(f'Invalid resize: {src}')
                g.save_gray(out/target,y)
                if i%100==0 or i==len(paths): print(f'{i}/{len(paths)} resized',flush=True)
        g.atomic_json(out/'preprocess.json',dict(metadata,status='complete'))

if __name__ == '__main__':
    main()
