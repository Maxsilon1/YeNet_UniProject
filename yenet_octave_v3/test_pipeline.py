"""Python integration tests only; FakeEngine is NOT a steganographic simulator."""
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import tempfile
import unittest
import numpy as np
import generate_yenet_reference as g
import prepare_reference_matlab as prep

class FakeEngine:
    def __init__(self, fail_at=None):
        self.calls = 0
        self.fail_at = fail_at
    def version(self):
        return 'FAKE ONLY'
    def reference_embed(self, inp, out, method, alpha, seed, nargout):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError('synthetic interruption')
        x = g.read_gray(inp)
        y = x.copy()
        rng = np.random.default_rng(int(seed))
        ix = rng.choice(x.size, size=20, replace=False)
        flat = y.ravel()
        flat[ix] += 1  # synthetic integration fixture, not a simulator
        g.save_gray(Path(out), y)
        return alpha

class TestPipeline(unittest.TestCase):
    def test_prepare_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # supplied archives must be placed beside the tools before running tests
            base = Path(__file__).resolve().parent
            hill = base/'HILL.m'
            for mode in ('strict','checked'):
                ref = root/mode
                prep.prepare(SimpleNamespace(wow=base/'WOW_matlab.zip',uniward=base/'S-UNIWARD_matlab.zip',hill=hill,out=ref,mode=mode))
                for name in ('WOW','S_UNIWARD','HILL'):
                    text=(ref/(name+'.m')).read_text()
                    self.assertIn('YENET_REFERENCE_ENTROPY = actual / n;',text)
                    self.assertNotIn('sum(100*clock)', text)
                    self.assertIn('iterations<300' if mode=='checked' or name=='HILL' else 'iterations<30',text)
                    self.assertIn('rhoP1(cover==255) = '+('Inf;' if mode=='checked' else 'wetCost;'),text)
            covers = root/'covers'; covers.mkdir()
            rng = np.random.default_rng(42)
            for i in range(10):
                x = rng.integers(10,240,(256,256),dtype=np.uint8)
                if i==1: x=g.read_gray(covers/'0.bmp')
                g.save_gray(covers/f'{i}.bmp',x)
            a = SimpleNamespace(cover_dir=str(covers),bows_dir=None,output_dir=str(root/'dataset'),methods=['wow','s_uniward','hill'],bpp=[0.2],preprocess='prepared',format='bmp',seed=42,augment=False,limit=10,duplicate_policy='group',reference_dir=str(root/'checked'),resume=False)
            with self.assertRaisesRegex(RuntimeError,'Source'):
                g.generate(a,FakeEngine(fail_at=8))
            out=Path(a.output_dir)
            self.assertEqual(len(list((out/'checkpoints').glob('*.json'))),2)
            self.assertEqual(json.loads((out/'config.json').read_text())['status'],'incomplete')
            a.resume=True
            fake=FakeEngine(); g.generate(a,fake)
            self.assertEqual(fake.calls,24)
            with (out/'pairs.csv').open() as fp:
                rows=list(csv.DictReader(fp))
            self.assertEqual(len(rows),30)
            self.assertEqual(len({r['embedding_seed'] for r in rows}),30)
            self.assertEqual(json.loads((out/'config.json').read_text())['status'],'complete')
            report=json.loads((out/'duplicate_report.json').read_text())
            self.assertEqual(report['boss_split_counts'],{'train':4,'val':1,'test':5})
            self.assertEqual(report['duplicate_groups'],1)
            fake=FakeEngine(); g.generate(a,fake); self.assertEqual(fake.calls,0)
            # Compare a clean generation to resumed generation, including all seeds/hashes.
            a.resume=False; a.output_dir=str(root/'clean'); g.generate(a,FakeEngine())
            self.assertEqual((out/'pairs.csv').read_bytes(),(Path(a.output_dir)/'pairs.csv').read_bytes())
            # Corruption must be detected rather than silently reused.
            a.output_dir=str(out); a.resume=True
            path=out/rows[0]['stego']; arr=g.read_gray(path); arr[0,0]=0; g.save_gray(path,arr)
            with self.assertRaises(ValueError): g.generate(a,FakeEngine())
    def test_checks(self):
        x=np.zeros((2,2),dtype=np.uint8); y=x.copy(); y[0,0]=255
        with self.assertRaises(ValueError): g.check_pair(x,y)
        with self.assertRaises(ValueError): g.checked_bpp(.355,.2)
        with self.assertRaises(ValueError): g.checked_bpp(float('nan'),.2)

if __name__=='__main__': unittest.main()
