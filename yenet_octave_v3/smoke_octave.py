"""Real Octave smoke test: exercises all three research functions, not a mock."""
import argparse
import tempfile
from pathlib import Path
import numpy as np
import generate_yenet_reference as g
from octave_backend import OctaveEngine


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-dir',default='reference_octave_checked')
    p.add_argument('--cover',help='Optional real 256x256 cover')
    p.add_argument('--octave-bin')
    p.add_argument('--octave-timeout', type=float, default=180)
    a=p.parse_args()
    rng=np.random.default_rng(42)
    x=rng.integers(0,256,(256,256),dtype=np.uint8)
    x[:32,:]=0; x[-32:,:]=255
    images=[('synthetic with boundaries',x)]
    if a.cover: images.append(('real cover',g.preprocess(g.read_gray(Path(a.cover)),'prepared')))
    with OctaveEngine(a.reference_dir,a.octave_bin,a.octave_timeout) as eng:
        print(eng.version(),flush=True)
        for label,x in images:
            for method in g.METHODS:
                for alpha in (0.2,0.4):
                    print(f'START {label}: {method} {alpha:g}, seed=12345',flush=True)
                    y,plus,minus,actual=g.simulate(eng,x,method,alpha,12345)
                    y2,_,_,actual2=g.simulate(eng,x,method,alpha,12345)
                    if not np.array_equal(y,y2) or actual!=actual2:
                        raise RuntimeError(f'Nonreproducible {method} {alpha}')
                    y3,_,_,_=g.simulate(eng,x,method,alpha,12346)
                    if np.array_equal(y,y3): raise RuntimeError('Different seeds gave identical stego')
                    print(f'{label}: {method} {alpha:g}, actual={actual:.8f}, changes={plus+minus}, PASS',flush=True)
        print('START resize test',flush=True)
        with tempfile.TemporaryDirectory() as td:
            inp,out=Path(td)/'512.pgm',Path(td)/'256.pgm'
            g.save_gray(inp,rng.integers(0,256,(512,512),dtype=np.uint8))
            eng.resize(inp,out)
            assert g.read_gray(out).shape==(256,256)
        print('REAL OCTAVE SMOKE TEST PASSED',flush=True)

if __name__=='__main__': main()
