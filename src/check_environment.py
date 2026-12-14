"""Fail fast before spending hours on the experiment."""
import argparse
import shutil
import subprocess
import sys
import torch
import numpy
import PIL
import scipy
import matplotlib
from YeNet import YeNet

p=argparse.ArgumentParser()
p.add_argument('--cpu',action='store_true',help='Developer-only CPU check')
p.add_argument('--skip-octave',action='store_true',help='Developer-only Python check')
a=p.parse_args()
print(sys.version, 'torch',torch.__version__,'CUDA runtime',torch.version.cuda,'numpy',numpy.__version__,'Pillow',PIL.__version__,'SciPy',scipy.__version__,'matplotlib',matplotlib.__version__,flush=True)
if not a.cpu and not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable. Check nvidia-smi and environment.yml.')
if not a.skip_octave:
    exe=shutil.which('octave-cli')
    if not exe: raise SystemExit('Install octave and octave-image (see SETUP_RU.md).')
    subprocess.run([exe,'--quiet','--eval',"pkg load image; disp(version); pkg describe image; assert(isequal(size(imresize(zeros(512), [256 256])),[256 256]));"],check=True,timeout=60)
device=torch.device('cpu' if a.cpu else 'cuda')
if device.type=='cuda': print(torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0),flush=True)
torch.set_num_threads(1)
model=YeNet().to(device)
x=torch.randint(0,256,(2,1,256,256),device=device).float()
y=model(x); loss=torch.nn.functional.cross_entropy(y,torch.tensor([0,1],device=device)); loss.backward()
assert y.shape==(2,2) and torch.isfinite(y).all() and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
print('YeNet forward/backward PASS',flush=True)
