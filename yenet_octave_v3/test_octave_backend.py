"""Atomic file RPC tests using a mock executable (not real Octave)."""
from pathlib import Path
import tempfile
import unittest
import sys
from octave_backend import OctaveEngine

SCRIPT = '''import json,sys,os,time
from pathlib import Path
assert os.getcwd()==os.environ['YENET_REF_DIR']
root=Path(os.environ['YENET_RPC_DIR'])
def publish(name, result):
    p=root/name; t=p.with_suffix('.tmp')
    t.write_text(json.dumps(result)); t.replace(p)
publish('ready.json',dict(ok=True,version='mock',image_version='mock'))
while not (root/'stop').exists():
    p=root/'request.json'
    if not p.exists():
        time.sleep(.005); continue
    r=json.loads(p.read_text()); p.unlink()
    print('handling',r['id'],flush=True)
    if r['op']=='embed':
        assert Path(r['input']).is_absolute()
        publish('response.json',dict(ok=True,id=r['id'],actual_bpp=r['payload']))
    elif r['op']=='hang':
        while not (root/'stop').exists(): time.sleep(.005)
    elif r['op']=='exit':
        sys.exit(9)
    else:
        publish('response.json',dict(ok=False,id=r['id'],error='test error'))
'''

class TestOctaveBackend(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.exe=self.root/'mock-octave'
        self.exe.write_text('#!'+sys.executable+'\n'+SCRIPT)
        self.exe.chmod(0o755)

    def engine(self):
        return OctaveEngine(self.root,str(self.exe),5)

    def test_protocol(self):
        with self.engine() as engine:
            rpc=engine.rpc
            self.assertEqual(engine.version(),'GNU Octave mock; image mock')
            pid=engine.proc.pid
            for i in range(20):
                self.assertEqual(engine.reference_embed('/tmp/x with space.pgm','/tmp/y.pgm','wow',.2,i),.2)
            self.assertEqual(engine.proc.pid,pid)
        self.assertFalse(rpc.exists())

    def test_error(self):
        with self.engine() as engine:
            with self.assertRaisesRegex(RuntimeError,'test error'): engine.resize('x','y')
            self.assertTrue(engine.closed)

    def test_timeout(self):
        with self.engine() as engine:
            engine.timeout=.15
            with self.assertRaisesRegex(RuntimeError,'timeout.*request 1: hang'):
                engine.call(op='hang')
            self.assertTrue(engine.closed)

    def test_exit(self):
        with self.engine() as engine:
            with self.assertRaisesRegex(RuntimeError,'exited.*code 9'):
                engine.call(op='exit')
            self.assertTrue(engine.closed)
