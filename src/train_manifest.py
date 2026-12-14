"""Train the existing YeNet on the reference generator's immutable split manifest."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
import os
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from YeNet import YeNet


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pixels(path):
    with Image.open(path) as im:
        x = np.asarray(im.convert('L'), dtype=np.uint8)
    if x.shape != (256, 256):
        raise ValueError(f'Invalid image shape: {path}: {x.shape}')
    return x


def safe_path(root, name):
    p = (root / name).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError(f'Missing or unsafe image path: {name}')
    return p


def load_pairs(root, method, bpp, profile, allow_smoke=False):
    root = Path(root).resolve()
    config = json.loads((root / 'config.json').read_text())
    if config.get('status') != 'complete':
        raise ValueError('Dataset generation is not complete')
    if config.get('smoke_limit') is not None and not allow_smoke:
        raise ValueError('Smoke dataset: use --allow-smoke only for testing')
    if method not in config['methods'] or bpp not in config['bpp']:
        raise ValueError('Requested method/payload is not present')
    plan = json.loads((root / 'splits.json').read_text())
    by_id = {p['pair_id']: p for p in plan}
    if len(by_id) != len(plan):
        raise ValueError('Duplicate split IDs')
    expected = {(p['pair_id'], 'r0') for p in plan
                if profile != 'boss' or p['source'] == 'boss'}
    if profile != 'boss' and not any(p['source'] == 'bows2' for p in plan):
        raise ValueError('BOWS2 is missing')
    if profile == 'boss-bows-aug':
        if not config.get('augment_train'):
            raise ValueError('Dataset was not generated with --augment')
        for p in plan:
            if p['split'] == 'train':
                expected.update((p['pair_id'], t) for t in
                                ('r0_flip','r90','r90_flip','r180','r180_flip','r270','r270_flip'))
    groups = defaultdict(list)
    seen = set()
    hash_splits = {}
    path_splits = {}
    manifest = root / 'pairs.csv'
    with manifest.open(newline='', encoding='utf-8') as fp:
        for row in csv.DictReader(fp):
            if row['method'] != method or float(row['bpp']) != bpp:
                continue
            k = (row['pair_id'], row['transform'])
            if k not in expected:
                continue
            if k in seen:
                raise ValueError(f'Duplicate pair: {k}')
            seen.add(k)
            p = by_id[k[0]]
            split = row['split']
            if split not in ('train','val','test') or split != p['split'] or row['source'] != p['source']:
                raise ValueError(f'Manifest/split mismatch: {k}')
            if p['source'] == 'bows2' and split != 'train':
                raise ValueError('BOWS2 outside train')
            if k[1] != 'r0' and split != 'train':
                raise ValueError('Augmentation outside train')
            if abs(float(row['actual_bpp'])-bpp) > bpp/1000 or not np.isfinite(float(row['actual_bpp'])):
                raise ValueError(f'Invalid payload: {k}')
            c, s = safe_path(root, row['cover']), safe_path(root, row['stego'])
            x, y = pixels(c), pixels(s)
            if sha(x.tobytes()) != row['cover_sha256'] or sha(y.tobytes()) != row['stego_sha256']:
                raise ValueError(f'Pixel hash mismatch: {k}')
            if k[1] == 'r0' and row['cover_sha256'] != p['cover_sha256']:
                raise ValueError(f'Split cover hash mismatch: {k}')
            delta = y.astype(np.int16)-x.astype(np.int16)
            if np.any(np.abs(delta)>1) or not np.any(delta):
                raise ValueError(f'Invalid stego modifications: {k}')
            for h in (row['cover_sha256'],row['stego_sha256']):
                if hash_splits.setdefault(h, split) != split:
                    raise ValueError(f'Exact pixel leakage: {k}')
            for f in (c,s):
                if path_splits.setdefault(f, split) != split:
                    raise ValueError(f'Path leakage: {f}')
            groups[split].append((c,s))
    if seen != expected or any(not groups[s] for s in ('train','val','test')):
        raise ValueError(f'Missing pairs: {len(expected-seen)}; empty split or incomplete manifest')
    counts = Counter((p['source'],p['split']) for p in plan)
    if config.get('smoke_limit') is None:
        for split,n in [('train',4000),('val',1000),('test',5000)]:
            if counts['boss',split] != n:
                raise ValueError('Unexpected BOSS split count')
        if profile != 'boss' and counts['bows2','train'] != 10000:
            raise ValueError('Unexpected BOWS2 count')
    print('Verified pairs:', {s:len(groups[s]) for s in ('train','val','test')},flush=True)
    return groups, sha(manifest.read_bytes())


class PairDataset(Dataset):
    def __init__(self, pairs, augmentation='none'):
        self.pairs, self.augmentation = pairs, augmentation
    def __len__(self): return len(self.pairs) * (8 if self.augmentation == 'all' else 1)
    def __getitem__(self, idx):
        tag = idx % 8 if self.augmentation == 'all' else (random.randrange(8) if self.augmentation == 'random' else 0)
        c,s = self.pairs[idx//8 if self.augmentation == 'all' else idx]
        x = np.stack((pixels(c),pixels(s)))[:,None]
        # One D4 transformation for BOTH images; never interpolate or transform val/test.
        x = np.rot90(x, tag//2, axes=(-2,-1))
        if tag%2: x = np.flip(x, axis=-1)
        return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)), torch.tensor([0,1])


class ValidationPlateau:
    """Operational interpretation of the paper's dual validation-metric rule.
    Patience is a declared experiment setting, not a value supplied by Ye et al.
    """
    def __init__(self, optimizer, patience):
        self.optimizer=optimizer
        self.patience=patience
        self.best_loss=float('inf'); self.best_acc=-1.; self.bad=0; self.decays=0
    def step(self, val):
        improved=val['loss'] < self.best_loss or val['accuracy'] > self.best_acc
        self.best_loss=min(self.best_loss,val['loss'])
        self.best_acc=max(self.best_acc,val['accuracy'])
        self.bad=0 if improved else self.bad+1
        if self.bad >= self.patience and self.decays < 3:
            for group in self.optimizer.param_groups: group['lr'] *= .2
            self.decays+=1; self.bad=0
            self.best_loss=float('inf'); self.best_acc=-1.
            print('Validation plateau: LR ->',self.optimizer.param_groups[0]['lr'],flush=True)
    def state_dict(self): return {k:v for k,v in vars(self).items() if k!='optimizer'}
    def load_state_dict(self,state): self.__dict__.update(state)


def evaluate(model, loader, device):
    model.eval()
    loss = 0.; tp=tn=fp=fn=0
    with torch.inference_mode():
        for x,y in loader:
            x,y=x.flatten(0,1).to(device),y.flatten().to(device)
            logits=model(x)
            loss+=nn.functional.cross_entropy(logits,y,reduction='sum').item()
            pred=logits.argmax(1)
            tp+=int(((pred==1)&(y==1)).sum()); tn+=int(((pred==0)&(y==0)).sum())
            fp+=int(((pred==1)&(y==0)).sum()); fn+=int(((pred==0)&(y==1)).sum())
    n=tp+tn+fp+fn
    far=fp/(fp+tn); mdr=fn/(fn+tp)
    return dict(loss=loss/n,accuracy=(tp+tn)/n,P_FA=far,P_MD=mdr,P_E=(far+mdr)/2,
                TP=tp,TN=tn,FP=fp,FN=fn,test_count=n)


def save(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(data,tmp); os.replace(tmp,path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--method',choices=['wow','s_uniward','hill'],required=True)
    p.add_argument('--bpp',type=float,required=True)
    p.add_argument('--profile',choices=['boss','boss-bows','boss-bows-aug'],default='boss-bows')
    p.add_argument('--save-dir',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=4,help='Number of images (even); each pair stays together')
    p.add_argument('--accumulation-steps',type=int,default=1)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=0.4)
    p.add_argument('--weight-decay',type=float,default=5e-4)
    p.add_argument('--augmentation',choices=['none','random','all'],default='none',help='Online paired D4; all = 8 views per epoch')
    p.add_argument('--tlu-threshold',type=float,default=3.)
    p.add_argument('--plateau-patience',type=int,default=0,help='Epochs without improvement in either validation metric; 0 disables')
    p.add_argument('--lr-milestones',type=int,nargs='*',default=[],help='Explicit epoch numbers; no decay by default')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--allow-smoke',action='store_true')
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<2 or a.batch_size%2 or a.accumulation_steps<1 or a.workers<0 or a.seed<0 or a.lr<=0 or a.weight_decay<0 or any(m<1 or m>=a.epochs for m in a.lr_milestones):
        p.error('Invalid training settings')
    if a.plateau_patience < 0 or (a.plateau_patience and a.lr_milestones) or not np.isfinite(a.tlu_threshold) or a.tlu_threshold<=0 or (a.augmentation!='none' and a.profile=='boss-bows-aug'):
        p.error('Invalid or overlapping scheduler/augmentation/TLU settings')
    if a.device=='cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable; check driver/environment. No silent CPU fallback.')
    device=torch.device(a.device)
    torch.set_num_threads(1)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if device.type=='cuda':
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        print(torch.cuda.get_device_name(device),flush=True)
    groups,manifest_hash=load_pairs(a.dataset,a.method,a.bpp,a.profile,a.allow_smoke)
    gen=torch.Generator().manual_seed(a.seed)
    loaders={s:DataLoader(PairDataset(groups[s],a.augmentation if s=='train' else 'none'),batch_size=a.batch_size//2,shuffle=s=='train',
                         generator=gen if s=='train' else None,num_workers=a.workers,
                         pin_memory=device.type=='cuda') for s in groups}
    model=YeNet(trainable=True,T=a.tlu_threshold).to(device)
    opt=torch.optim.Adadelta(model.parameters(),lr=a.lr,rho=.95,eps=1e-8,weight_decay=a.weight_decay)
    scheduler=ValidationPlateau(opt,a.plateau_patience) if a.plateau_patience else torch.optim.lr_scheduler.MultiStepLR(opt,milestones=a.lr_milestones,gamma=.2)
    out=a.save_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    last=out/'last_checkpoint.pth'; bestfile=out/'best_yenet.pth'
    config={k:v for k,v in vars(a).items() if k not in ('resume','dataset','save_dir')}
    config.update(manifest_sha256=manifest_hash,model_sha256=sha(Path(__file__).with_name('YeNet.py').read_bytes()),srm_sha256=sha(Path(__file__).with_name('SRM_Kernels.npy').read_bytes()),trainer_sha256=sha(Path(__file__).read_bytes()))
    start=0; best=float('inf'); history=[]
    if a.resume:
        ck=torch.load(last,map_location='cpu',weights_only=False) # own trusted checkpoint only
        if ck['config']!=config: raise ValueError('Resume configuration differs')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler'])
        start=ck['epoch']; best=ck['best']; history=ck['history']; gen.set_state(ck['loader_rng'])
        torch.set_rng_state(ck['torch_rng']); random.setstate(ck['python_rng']); np.random.set_state(ck['numpy_rng'])
        if device.type=='cuda': torch.cuda.set_rng_state_all(ck['cuda_rng'])
        save(bestfile,ck['best_model'])
    elif any(out.iterdir()):
        raise FileExistsError('Use a new empty --save-dir or --resume')
    (out/'run_config.json').write_text(json.dumps(config,indent=2))
    for epoch in range(start,a.epochs):
        epoch_start=time.monotonic()
        model.train(); opt.zero_grad(set_to_none=True); n=correct=window=0; total_loss=0.
        for i,(x,y) in enumerate(loaders['train'],1):
            x,y=x.flatten(0,1).to(device),y.flatten().to(device)
            logits=model(x); loss=nn.functional.cross_entropy(logits,y,reduction='sum')
            loss.backward(); window+=len(y); n+=len(y); total_loss+=loss.item(); correct+=int((logits.argmax(1)==y).sum())
            if i%a.accumulation_steps==0 or i==len(loaders['train']):
                for param in model.parameters():
                    if param.grad is not None: param.grad.div_(window)
                opt.step(); opt.zero_grad(set_to_none=True); window=0
            if i%100==0: print(f'Epoch {epoch+1}/{a.epochs}: batch {i}/{len(loaders["train"])}',flush=True)
        val=evaluate(model,loaders['val'],device)
        record=dict(epoch=epoch+1,train_loss=total_loss/n,train_accuracy=correct/n,val=val,lr=opt.param_groups[0]['lr'])
        if not np.isfinite(record['train_loss']) or not np.isfinite(val['loss']): raise RuntimeError('Non-finite training or validation loss')
        record['epoch_seconds']=time.monotonic()-epoch_start
        history.append(record); print(json.dumps(record),flush=True)
        if val['P_E']<best:
            best=val['P_E']; save(bestfile,model.state_dict())
        if a.plateau_patience: scheduler.step(val)
        else: scheduler.step()
        save(last,dict(config=config,epoch=epoch+1,best=best,history=history,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),best_model=torch.load(bestfile,map_location='cpu',weights_only=True),loader_rng=gen.get_state(),torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None))
        (out/'history.json').write_text(json.dumps(history,indent=2))
    model.load_state_dict(torch.load(bestfile,map_location=device,weights_only=True))
    report=evaluate(model,loaders['test'],device)
    tmp=out/'test_metrics.json.tmp'; tmp.write_text(json.dumps(report,indent=2)); os.replace(tmp,out/'test_metrics.json'); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
