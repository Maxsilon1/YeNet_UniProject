"""Persistent Octave process with atomic file RPC (no stdin/stdout protocol)."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


class OctaveEngine:
    def __init__(self, reference_dir, executable=None, timeout=180):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be positive and finite')
        self.timeout = timeout
        self.executable = executable or shutil.which('octave-cli') or shutil.which('octave')
        if not self.executable:
            raise RuntimeError('Install GNU Octave and octave-image first')
        self.executable = str(Path(self.executable).resolve()) if os.path.sep in self.executable else self.executable
        self.proc = None
        self.closed = False
        self.seq = 0
        self.temp = tempfile.TemporaryDirectory(prefix='yenet-octave-')
        self.rpc = Path(self.temp.name).resolve()
        self.log_path = self.rpc / 'octave.log'
        self.log = None
        tools = Path(__file__).resolve().parent
        ref = Path(reference_dir).resolve()
        env = os.environ.copy()
        env.update(YENET_REF_DIR=str(ref), YENET_TOOL_DIR=str(tools), YENET_RPC_DIR=str(self.rpc))
        try:
            self.log = self.log_path.open('wb')
            self.proc = subprocess.Popen(
                [self.executable, '--no-gui', '--quiet', '--no-init-file', '--no-site-file',
                 '--eval', "addpath(getenv('YENET_TOOL_DIR'), '-begin'); octave_worker();"],
                cwd=ref, env=env, stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT)
            self.info = self._receive(self.rpc / 'ready.json', 'startup')
        except BaseException:
            self.close()
            raise

    def _tail(self):
        try:
            with self.log_path.open('rb') as f:
                f.seek(max(0, self.log_path.stat().st_size - 8192))
                return f.read().decode('utf-8', errors='replace').strip() or '(no Octave output)'
        except OSError as exc:
            return f'(log unavailable: {exc})'

    def _receive(self, path, context):
        deadline = time.monotonic() + self.timeout
        while True:
            if path.exists():
                result = json.loads(path.read_text(encoding='utf-8'))
                path.unlink()
                if not result.get('ok'):
                    raise RuntimeError(f'Octave [{context}]: {result.get("error", "unknown error")}\n{self._tail()}')
                return result
            rc = self.proc.poll()
            if rc is not None:
                # A worker may publish an error just before exit.
                if path.exists():
                    continue
                raise RuntimeError(f'Octave exited (code {rc}) [{context}]\n{self._tail()}')
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Octave timeout ({self.timeout}s) [{context}]\n{self._tail()}')
            time.sleep(0.01)

    def call(self, **request):
        if self.closed or self.proc.poll() is not None:
            raise RuntimeError('Octave worker is not running')
        self.seq += 1
        request['id'] = self.seq
        context = f"request {self.seq}: {request.get('op')} {request.get('method', '')} {request.get('payload', '')} seed={request.get('seed', '')}"
        path = self.rpc / 'request.json'
        temp = self.rpc / 'request.tmp'
        if path.exists():
            raise RuntimeError('Previous Octave request still pending; restart worker')
        try:
            temp.write_text(json.dumps(request, ensure_ascii=True, allow_nan=False), encoding='utf-8')
            os.replace(temp, path)
            result = self._receive(self.rpc / 'response.json', context)
            if result.get('id') != self.seq:
                raise RuntimeError(f'Octave response ID mismatch [{context}]')
            return result
        except BaseException:
            # Never reuse a possibly desynchronized worker after any failed call.
            self.close()
            raise

    def version(self):
        return f"GNU Octave {self.info['version']}; image {self.info['image_version']}"

    def reference_embed(self, inp, out, method, alpha, seed, nargout=1):
        return self.call(op='embed', input=str(Path(inp).resolve()), output=str(Path(out).resolve()),
                         method=method, payload=alpha, seed=seed)['actual_bpp']

    def resize(self, inp, out):
        self.call(op='resize', input=str(Path(inp).resolve()), output=str(Path(out).resolve()))

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    (self.rpc / 'stop').touch()
                    self.proc.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait()
        finally:
            if self.log is not None:
                self.log.close()
            self.temp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
