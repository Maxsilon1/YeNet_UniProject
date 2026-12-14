#!/usr/bin/env python3
"""Resilient YeNet night queue for Windows and Linux; no changes to generator/trainer."""
import argparse
from collections import deque, Counter
from contextlib import contextmanager
import json
from datetime import datetime
import traceback
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
@contextmanager
def file_lock(path):
    # Keep the file; removing a live lock file could allow two writers.
    with open(path, "a+b") as fp:
        fp.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                # Windows supports locking bytes beyond EOF.
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Another process holds {path}") from exc
            try:
                yield
            finally:
                fp.seek(0)
                msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(f"Another process holds {path}") from exc
            try:
                yield
            finally:
                fcntl.flock(fp, fcntl.LOCK_UN)

ROOT = Path(__file__).resolve().parent
METHODS = ("wow", "s_uniward", "hill")
PRINT_LOCK = threading.Lock()

def say(*args):
    with PRINT_LOCK:
        print(*args, flush=True)

def locate_octave():
    explicit = os.environ.get("OCTAVE_BIN")
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise RuntimeError(f"OCTAVE_BIN does not point to a file: {p}")
        return p
    for name in ("octave-cli.exe", "octave-cli"):
        result = shutil.which(name)
        if result:
            return Path(result).resolve()
    if os.name == "nt":
        candidates = []
        for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"),
                     os.environ.get("LOCALAPPDATA"), r"C:\Octave"):
            if not base:
                continue
            base = Path(base)
            for pattern in ("GNU Octave/**/octave-cli.exe", "Octave*/**/octave-cli.exe"):
                candidates.extend(base.glob(pattern))
            if base.name.lower() == "octave":
                candidates.extend(base.glob("**/octave-cli.exe"))
        candidates = sorted({p.resolve() for p in candidates if p.is_file()}, key=str)
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            raise RuntimeError("Several Octave executables found. Set OCTAVE_BIN to one:\n" +
                               "\n".join(map(str, candidates)))
    raise RuntimeError("Octave CLI not found. See README_WINDOWS_RUN.md and set OCTAVE_BIN.")

def setting_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        raise ValueError(f"{name} must be an integer")

class DeadlineReached(Exception):
    pass

class TerminationRequested(BaseException):
    pass

def terminate_requested(signum, frame):
    raise TerminationRequested("SIGTERM")


class Queue:
    def __init__(self, root=ROOT, hours=None, linux=False):
        self.root = root.resolve()
        self.linux = linux
        self.failures = []
        self.skipped = []
        self.reference_plans = {}
        self.retries = setting_int("RETRIES", 1)
        if not 0 <= self.retries <= 5:
            raise ValueError("RETRIES must be between 0 and 5")
        def folder(name, default):
            p = Path(os.environ.get(name, default)).expanduser()
            return (self.root / p).resolve()
        self.boss = folder("BOSS_DIR", "datasets/BOSSbase_resampled_256")
        self.bows = folder("BOWS_DIR", "datasets/BOWS2_resampled_256")
        self.out = folder("OUT", "night_seed314" if linux else "night_seed314_windows")
        self.logs = self.out / "logs"
        self.ref = self.root / "yenet_octave_v3/reference_octave_checked"
        self.generator = self.root / ("yenet_octave_v3/generate_yenet_reference.py" if linux else
                                      "yenet_octave_v3/generate_yenet_reference_windows.py")
        self.trainer = self.root / "src/train_manifest.py"
        self.batch = setting_int("BATCH", 32)
        self.accum = setting_int("ACCUM", 1)
        self.workers = setting_int("WORKERS", 4)
        self.jobs = setting_int("GEN_JOBS", 3)
        self.extra = 0 if linux else setting_int("EXTRA_T", 0)
        self.extra_method = os.environ.get("EXTRA_METHOD", "wow")
        self.aug = os.environ.get("AUGMENT", "random")
        self.skip_preflight = os.environ.get("PREFLIGHT", "1") == "0"
        if not (self.batch >= 2 and self.batch % 2 == 0 and
                self.accum >= 1 and self.batch * self.accum == 32):
            raise ValueError("Use even BATCH and BATCH*ACCUM=32")
        if self.workers < 0 or self.jobs not in (1, 2, 3):
            raise ValueError("WORKERS >= 0; GEN_JOBS 1, 2 or 3")
        if self.extra < 0 or self.extra == 3 or self.extra_method not in METHODS:
            raise ValueError("EXTRA_T: 0 or positive integer other than 3; valid EXTRA_METHOD")
        if self.aug not in ("none", "random", "all"):
            raise ValueError("AUGMENT must be none, random or all")
        self.deadline = time.monotonic() + hours*3600 if hours is not None else None
        self.env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                        MKL_NUM_THREADS="1", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        self.octave = None
        self.live = []
        self.recent = {}
        self.reported = set()
        self.drain_errors = {}

    def record(self, message, error=False):
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        entry = f"[{stamp}] pid={os.getpid()} {message}"
        with PRINT_LOCK:
            self.logs.mkdir(parents=True, exist_ok=True)
            with (self.logs / "night_run.log").open("a", encoding="utf-8") as f:
                f.write(entry + "\n")
            if error:
                with (self.logs / "errors.log").open("a", encoding="utf-8") as f:
                    f.write(entry + "\n")
            print(entry, flush=True)

    def report_failure(self, proc, name):
        if name in self.reported:
            return
        self.reported.add(name)
        with PRINT_LOCK:
            recent = "".join(self.recent.get(name, ()))
        self.record(f"TASK FAILED {name} exit={proc.returncode}; "
                    f"log={self.logs / (name + '.log')}\n"
                    f"{recent}\n--- END FAILED TASK ---", error=True)

    def plan(self):
        say(f"BOSS={self.boss}\nBOWS={self.bows}\nOUT={self.out}")
        say(f"seed=314 batch={self.batch} accumulation={self.accum} workers={self.workers} "
            f"augmentation={self.aug} CPU generation processes={self.jobs} retries={self.retries}")
        say("1. Generate WOW, S-UNIWARD, HILL 0.4 bpp (20,000 covers each)")
        say("2. Train WOW, S-UNIWARD, HILL 0.4 bpp (100 epochs each)")
        say(f"3. Train {self.extra_method} 0.4 bpp TLU={self.extra} (100 epochs)" if self.extra
            else "3. Optional model disabled")
        say("4. Generate WOW, S-UNIWARD, HILL 0.2 bpp")
        say("5. Train WOW, S-UNIWARD, HILL 0.2 bpp (100 epochs each)")
        say("On task failure: retry from checkpoints, then skip failed task; continue independent tasks.")
        say("Training requires complete datasets with matching verified split plans.")

    def initialize(self):
        for d in (self.boss, self.bows, self.ref):
            if not d.is_dir():
                raise RuntimeError(f"Required directory missing: {d}")
        for p in (self.generator, self.trainer, self.ref/"provenance.json"):
            if not p.is_file():
                raise RuntimeError(f"Required file missing: {p}")
        self.octave = locate_octave()
        self.record(f"Octave: {self.octave}")
        # Preserve Conda's DLL search precedence; use explicit Octave executable.
        self.env["PATH"] = self.env.get("PATH", "") + os.pathsep + str(self.octave.parent)
        self.logs.mkdir(parents=True, exist_ok=True)

    def check_deadline(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise DeadlineReached("Time budget exhausted; only completed checkpoints are guaranteed.")

    def py(self, script, *args):
        return [sys.executable, "-u", str(script), *map(str, args)]

    def common_gen(self):
        return ["--cover-dir", self.boss, "--bows-dir", self.bows,
                "--reference-dir", self.ref, "--preprocess", "prepared",
                "--duplicate-policy", "group", "--seed", 314, "--octave-bin", self.octave]

    def common_train(self):
        return ["--profile", "boss-bows", "--batch-size", self.batch,
                "--accumulation-steps", self.accum, "--workers", self.workers,
                "--seed", 314, "--lr", 0.4, "--weight-decay", 0.0005,
                "--augmentation", self.aug, "--plateau-patience", 5, "--device", "cuda"]

    def drain(self, proc, name, log):
        try:
            for line in proc.stdout:
                with PRINT_LOCK:
                    self.recent[name].append(line)
                log.write(line)
                log.flush()
                say(f"[{name}] {line.rstrip()}")
        except Exception:
            self.drain_errors[name] = traceback.format_exc()
        finally:
            proc.stdout.close()
            log.close()

    def stop_children(self):
        # Only process trees started by this runner. Windows force-stop may lose
        # the current source/epoch, not already published checkpoints.
        for proc, thread, name in list(self.live):
            if proc.poll() is None:
                try:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       timeout=15, check=False)
                    else:
                        os.killpg(proc.pid, signal.SIGTERM)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
        for proc, thread, name in list(self.live):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            thread.join(timeout=3)
        self.live.clear()

    def run_batch(self, tasks, strict=True):
        """Run bounded group; return failed task names, or raise for strict checks."""
        self.check_deadline()
        self.recent = {}
        self.reported = set()
        self.drain_errors = {}
        failed = set()
        try:
            for name, cmd in tasks:
                self.check_deadline()
                cmd = list(map(str, cmd))
                log = (self.logs / (name + ".log")).open("a", encoding="utf-8")
                log.write("\n" + time.strftime("%Y-%m-%d %H:%M:%S") + " " +
                          subprocess.list2cmdline(cmd) + "\n")
                log.flush()
                self.recent[name] = deque(maxlen=80)
                self.record(f"START {name} {subprocess.list2cmdline(cmd)}")
                opts = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                        if os.name == "nt" else {"start_new_session": True})
                try:
                    proc = subprocess.Popen(cmd, cwd=self.root, env=self.env,
                                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                            errors="replace", **opts)
                except OSError as exc:
                    log.close()
                    self.record(f"TASK LAUNCH FAILED {name}: {exc}", error=True)
                    failed.add(name)
                    continue
                except BaseException:
                    log.close()
                    raise
                thread = threading.Thread(target=self.drain, args=(proc, name, log), daemon=True)
                self.live.append((proc, thread, name))
                thread.start()
            while True:
                pending = False
                for p, t, name in self.live:
                    if p.poll() is None:
                        pending = True
                    elif p.returncode and not t.is_alive():
                        self.report_failure(p, name)
                    if name in self.drain_errors:
                        raise RuntimeError(f"Log reader failed for {name}: {self.drain_errors[name]}")
                if not pending:
                    break
                self.check_deadline()
                time.sleep(0.2)
            errors = []
            for p, t, name in self.live:
                t.join(timeout=10)
                if name in self.drain_errors:
                    self.record(f"LOG READER ERROR {name}: {self.drain_errors[name]}", error=True)
                if t.is_alive() or p.returncode or name in self.drain_errors:
                    self.report_failure(p, name)
                    if t.is_alive() or name in self.drain_errors:
                        raise RuntimeError(f"Log reader failed to finish for {name}; aborting queue")
                    failed.add(name)
                    errors.append(f"{name}: exit {p.returncode}; see {self.logs / (name+'.log')}")
                self.record(f"END {name} exit={p.returncode}")
            if strict and failed:
                raise RuntimeError("Failed strict task(s): " + ", ".join(sorted(failed)))
            return failed
        except BaseException as exc:
            try:
                active = ", ".join(f"{n} (pid={p.pid}, exit={p.poll()})" for p, _, n in self.live)
                self.record(f"BATCH INTERRUPTED {type(exc).__name__}: {exc}; jobs={active}", error=True)
            finally:
                self.stop_children()
            raise
        finally:
            self.live.clear()

    def one(self, name, cmd):
        self.run_batch([(name, cmd)])

    def preflight(self):
        self.one("environment", self.py(self.root/"src/check_environment.py", "--skip-octave"))
        self.one("octave_check", [str(self.octave), "--no-gui", "--quiet", "--eval",
                 "pkg load image; disp(version); pkg describe image; "
                 "assert(isequal(size(imresize(zeros(512), [256 256])),[256 256]));"])
        self.one("benchmark_gpu", self.py(self.root/"src/benchmark_gpu.py",
                 "--batch-size", self.batch, "--accumulation-steps", self.accum))
        smoke = Path(tempfile.mkdtemp(prefix="preflight.", dir=self.out))
        self.one("preflight", self.py(self.generator, *self.common_gen(),
                 "--output-dir", smoke/"data", "--methods", *METHODS,
                 "--bpp", "0.4", "0.2", "--limit", 10))
        self.one("preflight", self.py(self.trainer, *self.common_train(),
                 "--dataset", smoke/"data", "--method", "wow", "--bpp", "0.4",
                 "--epochs", 1, "--allow-smoke", "--save-dir", smoke/"run"))
        self.record(f"Preflight passed: {smoke}")

    def dataset(self, bpp, method):
        return self.out/"data"/f"{method}_{bpp.replace('.', '')}"

    def task_failure(self, name, reason):
        self.failures.append(name)
        self.record(f"FINAL FAILURE {name}: {reason}", error=True)

    def skip(self, name, reason):
        self.skipped.append(name)
        self.record(f"SKIPPED {name}: {reason}", error=True)

    def attempts(self, tasks):
        """tasks: name -> command builder. Rebuild --resume on every attempt."""
        pending = dict(tasks)
        success = set()
        for attempt in range(1, self.retries + 2):
            if not pending:
                break
            self.check_deadline()
            self.record(f"ATTEMPT {attempt}/{self.retries+1}: {', '.join(pending)}")
            failed = self.run_batch([(n, build()) for n, build in pending.items()],
                                    strict=False)
            success.update(n for n in pending if n not in failed)
            pending = {n: build for n, build in pending.items() if n in failed}
            if pending and attempt <= self.retries:
                self.record("RETRY: " + ", ".join(pending) +
                            " (same settings; existing checkpoints verified)")
                until = time.monotonic() + 2
                while time.monotonic() < until:
                    self.check_deadline()
                    time.sleep(0.1)
        for n in pending:
            self.task_failure(n, "retry budget exhausted; see task log")
        return success

    def gen_command(self, bpp, method):
        dest = self.dataset(bpp, method)
        args = ["--resume"] if dest.exists() else []
        return self.py(self.generator, *self.common_gen(), "--output-dir", dest,
                       "--methods", method, "--bpp", bpp, *args)

    def complete_plan(self, bpp, method):
        dest = self.dataset(bpp, method)
        c = json.loads((dest/"config.json").read_text(encoding="utf-8"))
        if not (c.get("status") == "complete" and c.get("seed") == 314
                and c.get("methods") == [method] and c.get("bpp") == [float(bpp)]
                and "smoke_limit" in c and c["smoke_limit"] is None):
            raise ValueError(f"Dataset not complete or incorrect config: {dest}")
        plan = json.loads((dest/"splits.json").read_text(encoding="utf-8"))
        counts = Counter((row["source"], row["split"]) for row in plan)
        expected = Counter({("boss","train"):4000, ("boss","val"):1000,
                            ("boss","test"):5000, ("bows2","train"):10000})
        if counts != expected or len({row["pair_id"] for row in plan}) != 20000:
            raise ValueError(f"Unexpected split counts or duplicate pair ID: {dest}")
        hash_splits = {}
        for row in plan:
            if hash_splits.setdefault(row["cover_sha256"], row["split"]) != row["split"]:
                raise ValueError(f"Cover hash crosses splits: {dest}")
        for fn in ("pairs.csv", "statistics.json"):
            if not (dest/fn).is_file():
                raise ValueError(f"Missing final artifact {dest/fn}")
        return plan

    def generate_stage(self, bpp):
        tasks = {f"gen_{m}_{bpp}": (lambda m=m: self.gen_command(bpp, m))
                 for m in METHODS}
        names = list(tasks)
        success = set()
        for start in range(0, len(names), self.jobs):
            success.update(self.attempts({n: tasks[n] for n in names[start:start+self.jobs]}))
        ready = []
        # A failed generator is never eligible for training, even if stale files exist.
        for method in METHODS:
            if f"gen_{method}_{bpp}" not in success:
                continue
            try:
                self.reference_plans[(bpp, method)] = self.complete_plan(bpp, method)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                self.task_failure(f"validate_{method}_{bpp}", str(exc))
            else:
                ready.append(method)
        # Compare full plans (identities, hashes, splits), not just counts.
        # If any disagree, there is no trustworthy automatic choice of reference.
        plans = list(self.reference_plans.values())
        if plans and any(plan != plans[0] for plan in plans[1:]):
            self.task_failure(f"split_check_{bpp}",
                              "Completed condition plans disagree; no training for this stage")
            ready = []
        else:
            self.record(f"SPLIT CHECK {bpp}: {len(ready)} eligible; "
                        f"{len(plans)} verified complete plan(s) compared")
        return set(ready)

    def train_one(self, bpp, method, threshold):
        dest = self.dataset(bpp, method)
        tag = f"{method}_{bpp.replace('.', '')}_{self.aug}_T{threshold}_batch{self.batch}x{self.accum}_w{self.workers}"
        run = self.out/"runs"/tag
        def command():
            args = ["--resume"] if (run/"last_checkpoint.pth").is_file() else []
            return self.py(self.trainer, *self.common_train(), "--dataset", dest,
                           "--method", method, "--bpp", bpp, "--tlu-threshold", threshold,
                           "--epochs", 100, "--save-dir", run, *args)
        self.attempts({"train_"+tag: command})

    def train_stage(self, bpp, ready):
        for method in METHODS:
            if method in ready:
                self.train_one(bpp, method, 3)
            else:
                self.skip(f"train_{method}_{bpp}_T3", "no verified complete matching dataset")
        if bpp == "0.4" and self.extra:
            if self.extra_method in ready:
                self.train_one(bpp, self.extra_method, self.extra)
            else:
                self.skip(f"train_{self.extra_method}_{bpp}_T{self.extra}",
                          "no verified complete matching dataset")

    def run(self):
        if not self.skip_preflight:
            self.preflight()
        for bpp in ("0.4", "0.2"):
            self.record(f"Stage: generate {bpp}")
            ready = self.generate_stage(bpp)
            self.record(f"Stage: train {bpp}")
            self.train_stage(bpp, ready)

    def summary(self):
        self.record("SUMMARY final_failures=" + (", ".join(self.failures) or "none") +
                    "; skipped=" + (", ".join(self.skipped) or "none"),
                    error=bool(self.failures or self.skipped))
        if self.failures or self.skipped:
            self.record("QUEUE FINISHED WITH INCOMPLETE TASKS; rerun same configuration",
                        error=True)
            return 1
        self.record("All requested stages complete")
        return 0

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "preflight", "run", "generate04", "generate02"))
    parser.add_argument("--linux", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--hours", type=float, help="Limit total wall time including preflight")
    args = parser.parse_args()
    if args.hours is not None and not (0 < args.hours < float("inf")):
        parser.error("--hours must be positive and finite")
    if os.name != "nt":
        signal.signal(signal.SIGTERM, terminate_requested)
    queue = None
    status = 1
    # Fallback location also covers errors before Queue construction.
    logs = (ROOT / Path(os.environ.get("OUT", "night_seed314" if args.linux else "night_seed314_windows")).expanduser()).resolve() / "logs"
    def event(message, error=False):
        try:
            if queue is not None:
                queue.record(message, error)
            else:
                logs.mkdir(parents=True, exist_ok=True)
                entry = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] pid={os.getpid()} {message}"
                with (logs/"night_run.log").open("a", encoding="utf-8") as f:
                    f.write(entry + "\n")
                if error:
                    with (logs/"errors.log").open("a", encoding="utf-8") as f:
                        f.write(entry + "\n")
                say(entry)
        except OSError as exc:
            say("LOG WRITE FAILED:", exc, message)
    try:
        if args.mode != "plan":
            logs.mkdir(parents=True, exist_ok=True)
            (logs/"errors.log").touch(exist_ok=True)
            event(f"SESSION START mode={args.mode} hours={args.hours}")
        queue = Queue(hours=args.hours, linux=args.linux)
        queue.plan()
        if args.mode == "plan":
            status = 0
            return status
        event(f"CONFIG BOSS={queue.boss} BOWS={queue.bows} OUT={queue.out} "
              f"seed=314 batch={queue.batch} accumulation={queue.accum} workers={queue.workers} "
              f"jobs={queue.jobs} augmentation={queue.aug} extra_T={queue.extra} "
              f"extra_method={queue.extra_method} skip_preflight={queue.skip_preflight} retries={queue.retries}")
        queue.initialize()
        with file_lock(queue.out/".night.lock"):
            if args.mode == "preflight":
                queue.preflight()
            elif args.mode == "run":
                queue.run()
            elif args.mode == "generate04":
                queue.generate_stage("0.4")
            else:
                # Standalone 0.2 generation: compare with existing completed 0.4 metadata.
                for method in METHODS:
                    config = queue.dataset("0.4", method)/"config.json"
                    if config.is_file():
                        try:
                            c = json.loads(config.read_text(encoding="utf-8"))
                            if c.get("status") == "complete":
                                queue.reference_plans[("0.4", method)] = queue.complete_plan("0.4", method)
                        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                            queue.task_failure(f"validate_{method}_0.4", str(exc))
                queue.generate_stage("0.2")
            status = queue.summary()
        return status
    except DeadlineReached as exc:
        status = 124
        event(f"STOP: TIME LIMIT: {exc}", error=True)
        return status
    except TerminationRequested:
        status = 143
        event("STOP: SIGTERM. Resume using the same parameters.", error=True)
        return status
    except KeyboardInterrupt:
        status = 130
        event("STOP: Ctrl+C. Resume using the same parameters.", error=True)
        return status
    except Exception:
        status = 1
        event("FAILED:\n" + traceback.format_exc(), error=True)
        return status
    finally:
        if args.mode != "plan":
            if queue is not None and (queue.failures or queue.skipped):
                event(f"SESSION TASKS final_failures={queue.failures}; skipped={queue.skipped}",
                      error=True)
            event(f"SESSION END exit={status}", error=status != 0)

if __name__ == "__main__":
    sys.exit(main())
