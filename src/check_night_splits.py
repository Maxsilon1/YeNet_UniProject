"""Fail if any of the independently generated conditions use a different split."""
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); payload=sys.argv[2]; plans=[]
for b in (['0.4','0.2'] if payload=='0.2' else ['0.4']):
    for m in ['wow','s_uniward','hill']:
        d=root/f'{m}_{b.replace(".","")}'
        c=json.loads((d/'config.json').read_text())
        assert c['status']=='complete' and c['seed']==314 and c['methods']==[m] and c['bpp']==[float(b)] and c['smoke_limit'] is None, d
        plans.append(json.loads((d/'splits.json').read_text()))
if not all(p==plans[0] for p in plans[1:]): raise SystemExit('Conditions have different cover identities/splits')
print('All condition splits agree:',len(plans[0]),'covers',flush=True)
