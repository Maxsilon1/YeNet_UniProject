import os,sys,subprocess,tempfile,pathlib,json
root=pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as t:
 d=pathlib.Path(t); (d/'boss').mkdir(); (d/'bows').mkdir(); fake=d/'fakepython'; events=d/'events'
 fake.write_text('''#!/usr/bin/env python3
import os,sys,json,time
from pathlib import Path
name=Path(sys.argv[1] if sys.argv[1]!='-u' else sys.argv[2]).name
args=sys.argv[1:]
def get(k): return args[args.index(k)+1] if k in args else None
with open(os.environ['MOCK_EVENTS'],'a') as f: f.write(json.dumps([name,get('--methods'),get('--method'),get('--bpp'),get('--tlu-threshold')])+'\\n')
if os.environ.get('MOCK_FAIL')=='1' and name=='generate_yenet_reference.py' and get('--methods')=='hill': sys.exit(5)
'''); fake.chmod(0o755)
 env=dict(os.environ,PYTHON=str(fake),BOSS_DIR=str(d/'boss'),BOWS_DIR=str(d/'bows'),OUT=str(d/'out'),PREFLIGHT='0',MOCK_EVENTS=str(events))
 p=subprocess.run(['bash',str(root/'run_night.sh')],cwd=root,env=env,capture_output=True,text=True); assert p.returncode==0,p.stderr
 rows=[json.loads(l) for l in events.read_text().splitlines()]
 gens=[r for r in rows if r[0]=='generate_yenet_reference.py']; trains=[r for r in rows if r[0]=='train_manifest.py']; assert len(gens)==6 and len(trains)==7
 assert all(r[3]=='0.4' for r in rows[:3]); assert [r[2:] for r in trains]==[[m,'0.4','3'] for m in ['wow','s_uniward','hill']]+[['wow','0.4','7']]+[[m,'0.2','3'] for m in ['wow','s_uniward','hill']]
 assert [r[0] for r in rows]==['generate_yenet_reference.py']*3+['check_night_splits.py']+['train_manifest.py']*4+['generate_yenet_reference.py']*3+['check_night_splits.py']+['train_manifest.py']*3
 events.unlink(); env['MOCK_FAIL']='1'; p=subprocess.run(['bash',str(root/'run_night.sh')],cwd=root,env=env,capture_output=True,text=True); assert p.returncode!=0
 assert all(json.loads(l)[0]=='generate_yenet_reference.py' for l in events.read_text().splitlines())
 print('Mocked Bash: order, 6 generators, 7 trainers, failure prevents training: PASS')
