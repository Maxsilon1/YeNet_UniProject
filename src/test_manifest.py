"""Synthetic integration: tests plumbing, NOT actual steganography or accuracy."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import subprocess
import json
import numpy as np
import torch
from train_manifest import load_pairs, PairDataset, ValidationPlateau

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'yenet_octave_v3'))
import generate_yenet_reference as g
from test_pipeline import FakeEngine

class TestManifest(unittest.TestCase):
    def test_plateau(self):
        opt=torch.optim.Adadelta([torch.nn.Parameter(torch.zeros(1))],lr=.4)
        sched=ValidationPlateau(opt,2)
        for loss,acc in [(1,.5),(.9,.5),(.95,.6),(.95,.6),(.95,.6)]:
            sched.step(dict(loss=loss,accuracy=acc))
        self.assertAlmostEqual(opt.param_groups[0]['lr'],.08)
        self.assertEqual(sched.decays,1)
        restored=ValidationPlateau(opt,2); restored.load_state_dict(sched.state_dict())
        self.assertEqual(restored.state_dict(),sched.state_dict())

    def test_pipeline_and_training(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); boss=root/'boss'; bows=root/'bows'; boss.mkdir(); bows.mkdir()
            rng=np.random.default_rng(42)
            for i in range(10):
                x=rng.integers(10,240,(256,256),dtype=np.uint8)
                g.save_gray(boss/f'{i}.bmp',x)
                g.save_gray(bows/f'{i}.bmp',x if i==0 else rng.integers(10,240,(256,256),dtype=np.uint8))
            args=SimpleNamespace(cover_dir=str(boss),bows_dir=str(bows),output_dir=str(root/'dataset'),methods=['wow'],bpp=[.2],preprocess='prepared',format='bmp',seed=42,augment=False,limit=10,duplicate_policy='group',reference_dir=str(BASE/'yenet_octave_v3/reference_octave_checked'),resume=False)
            g.generate(args,FakeEngine())
            with self.assertRaises(ValueError): load_pairs(args.output_dir,'wow',.2,'boss-bows')
            groups,_=load_pairs(args.output_dir,'wow',.2,'boss-bows',True)
            self.assertEqual({k:len(v) for k,v in groups.items()},{'train':14,'val':1,'test':5})
            x,y=PairDataset(groups['train'])[0]; self.assertEqual(tuple(x.shape),(2,1,256,256)); self.assertEqual(y.tolist(),[0,1])
            views=PairDataset(groups['train'],'all'); self.assertEqual(len(views),112)
            base=views[0][0]; delta=base[1]-base[0]
            for k in range(8):
                image,_=views[k]; self.assertTrue(torch.equal(torch.sort((image[1]-image[0]).flatten()).values,torch.sort(delta.flatten()).values))
            groups_boss,_=load_pairs(args.output_dir,'wow',.2,'boss',True)
            self.assertEqual(len(groups_boss['train']),4)
            cmd=[sys.executable,str(BASE/'src/train_manifest.py'),'--dataset',args.output_dir,'--method','wow','--bpp','.2','--profile','boss-bows','--save-dir',str(root/'run'),'--epochs','1','--batch-size','2','--accumulation-steps','3','--workers','0','--device','cpu','--allow-smoke','--augmentation','random','--plateau-patience','2','--tlu-threshold','7']
            subprocess.run(cmd,check=True,timeout=180)
            r=json.loads((root/'run/test_metrics.json').read_text()); self.assertEqual(r['test_count'],10); self.assertAlmostEqual(r['P_E'],1-r['accuracy'])
            subprocess.run(cmd+['--resume'],check=True,timeout=180)
            bad=groups['test'][0][1]; x=g.read_gray(bad); x[0,0]=0; g.save_gray(bad,x)
            with self.assertRaises(ValueError): load_pairs(args.output_dir,'wow',.2,'boss-bows',True)

if __name__=='__main__': unittest.main()
