"""Synthetic CUDA throughput/OOM check, not a real dataset accuracy test."""
import argparse, time
import torch
from YeNet import YeNet

p=argparse.ArgumentParser()
p.add_argument('--batch-size',type=int,default=32)
p.add_argument('--accumulation-steps',type=int,default=1)
p.add_argument('--steps',type=int,default=20)
a=p.parse_args()
if a.batch_size<2 or a.batch_size%2 or a.steps<1 or a.accumulation_steps<1: p.error('Invalid benchmark settings')
if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable')
torch.manual_seed(314); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
model=YeNet().cuda(); opt=torch.optim.Adadelta(model.parameters(),lr=.4,rho=.95,eps=1e-8,weight_decay=.0005)
x=torch.randint(0,256,(a.batch_size,1,256,256),device='cuda').float(); y=torch.arange(a.batch_size,device='cuda')%2

def step():
    opt.zero_grad(set_to_none=True)
    for _ in range(a.accumulation_steps):
        (torch.nn.functional.cross_entropy(model(x),y)/a.accumulation_steps).backward()
    opt.step()

for _ in range(3): step()
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t=time.monotonic()
for _ in range(a.steps): step()
torch.cuda.synchronize(); elapsed=time.monotonic()-t
rate=a.steps*a.batch_size*a.accumulation_steps/elapsed
print(f'GPU: {torch.cuda.get_device_name(0)}; synthetic FP32 training: {rate:.1f} img/s; peak allocated: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB; reserved: {torch.cuda.max_memory_reserved()/2**30:.2f} GiB')
for m in (1,8): print(f'{m}x train views: theoretical lower bound for 100 epochs (no data I/O, validation or test): {28000*m*100/rate/3600:.2f} hours/model')
