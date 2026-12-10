"""Run queue: training jobs one after another, each capped, on a shared laptop (plan task 0.1).

    uv run python -m fold.queue QUEUE_FILE [--watch] [--dry-run]

The queue file lists one job per line; `#` starts a comment:

    NAME  MODULE  CONFIG  [key=value ...]
    r0-arith-v1-s0  fold.train_reasoning  configs/reasoning/latent.yaml  seed=0 out_dir=runs/r0/arith-v1-s0

Jobs may be appended while the queue runs: the file is read again before each job. Progress is kept
in QUEUE_FILE.state.jsonl, one event per line, so the queue can be stopped and started again:
finished jobs are skipped and an interrupted job resumes from its checkpoint.

For each job the queue
1. waits until at least `--min-free` GB of memory is available (plan section 2);
2. runs it under systemd with the plan's limits: 1.5 GB of RAM, no swap, 4 threads, nice 10, and
   blocks idle suspend while it runs;
3. if the memory limit kills it, resumes from the last checkpoint at half the batch size and twice
   the gradient accumulation, so the effective batch is unchanged (at most `--max-halvings` times);
4. records the outcome: done, failed, or oom when the batch can no longer be halved.

A job whose output folder already holds a checkpoint that this queue did not write is refused, so an
old run is never overwritten or silently resumed.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .config import apply_overrides

MEMORY_MAX = "1500M"
THREADS = 4
OOM_CODES = {137, -9}  # SIGKILL from the cgroup memory limit, through uv or directly
MODULES = {"fold.train", "fold.train_reasoning"}
# One queue per machine, whatever its queue file: the plan allows one training job at a time.
LOCK = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "fold-queue.lock"


@dataclass
class Job:
    name: str
    module: str
    config: str
    overrides: list[str] = field(default_factory=list)


def parse_queue(text: str) -> list[Job]:
    jobs, names = [], set()
    for n, raw in enumerate(text.splitlines(), 1):
        parts = shlex.split(raw, comments=True)
        if not parts:
            continue
        if len(parts) < 3:
            raise ValueError(f"line {n}: expected NAME MODULE CONFIG [key=value ...]")
        name, module, config, *overrides = parts
        if module not in MODULES:
            raise ValueError(f"line {n}: module must be one of {sorted(MODULES)}")
        if name in names:
            raise ValueError(f"line {n}: job name {name!r} is used twice")
        bad = [o for o in overrides if "=" not in o]
        if bad:
            raise ValueError(f"line {n}: overrides must be key=value, got {bad}")
        names.add(name)
        jobs.append(Job(name, module, config, overrides))
    return jobs


def effective_config(job: Job) -> dict[str, Any]:
    return apply_overrides(yaml.safe_load(Path(job.config).read_text()), job.overrides)


def halve_batch(cfg: dict[str, Any], module: str) -> list[str] | None:
    """Overrides that halve the micro-batch and double accumulation, or None if the batch is 1.

    The text trainer evaluates on `eval_batches` batches of `eval_batch` windows, which defaults to
    the training batch; the total number of windows is kept so validation loss stays comparable.
    """
    o = cfg["optim"]
    bs, accum = o["batch_size"], o.get("accum", 1)
    if bs < 2 or bs % 2:
        return None
    sets = [f"optim.batch_size={bs // 2}", f"optim.accum={accum * 2}"]
    if module == "fold.train":
        d = cfg["data"]
        eb, n = d.get("eval_batch", bs), d.get("eval_batches", 8)
        if eb % 2 == 0:
            sets += [f"data.eval_batch={eb // 2}", f"data.eval_batches={n * 2}"]
    return sets


def mem_available_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


class State:
    """Append-only event log; the latest event of a job decides what happens to it next."""

    def __init__(self, path: Path):
        self.path = path
        self.events: list[dict[str, Any]] = []
        if path.exists():
            self.events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def log(self, **event: Any) -> None:
        # The load average shows when other programs on the shared laptop slowed a job down.
        event = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "load": round(os.getloadavg()[0], 1), **event}
        self.events.append(event)
        with open(self.path, "a") as f:
            f.write(json.dumps(event) + "\n")
        print(json.dumps(event), flush=True)

    def of(self, name: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["job"] == name]

    def status(self, name: str) -> str | None:
        ev = self.of(name)
        return ev[-1]["status"] if ev else None

    def extra_overrides(self, name: str) -> list[str]:
        """Overrides added by earlier batch halvings, which a resumed job must keep."""
        ev = [e for e in self.of(name) if e["status"] == "started"]
        return ev[-1].get("extra", []) if ev else []


def command(job: Job, extra: list[str], resume: bool) -> list[str]:
    cmd = ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={MEMORY_MAX}", "-p", "MemorySwapMax=0",
           "-p", f"CPUQuota={THREADS * 100}%",
           # Keep the laptop from suspending on idle while a job runs; closing the lid still suspends.
           "systemd-inhibit", "--what=sleep:idle", "--who=fold queue", f"--why=training {job.name}", "--mode=block",
           "nice", "-n", "10", "uv", "run", "python", "-m", job.module, job.config]
    if resume:
        cmd.append("--resume")
    return cmd + ["--set", *job.overrides, *extra, f"threads={THREADS}"]


def merge(overrides: list[str], extra: list[str]) -> list[str]:
    """Later overrides win, so earlier halvings are replaced by the newest one key by key."""
    out: dict[str, str] = {}
    for s in overrides + extra:
        k, v = s.split("=", 1)
        out[k] = v
    return [f"{k}={v}" for k, v in out.items()]


class Queue:
    def __init__(self, path: Path, min_free_gb: float = 4.0, max_halvings: int = 2, poll_s: float = 60.0):
        self.path = path
        self.state = State(path.with_name(path.name + ".state.jsonl"))
        self.min_free_gb, self.max_halvings, self.poll_s = min_free_gb, max_halvings, poll_s
        self.child: subprocess.Popen | None = None
        self.stopping = 0  # the signal that asked the queue to stop, if any
        self.lock_path = LOCK

    def next_job(self) -> Job | None:
        for job in parse_queue(self.path.read_text()):
            if self.state.status(job.name) not in ("done", "failed", "oom"):
                return job
        return None

    def wait_for_memory(self, job: Job) -> None:
        warned = False
        while (free := mem_available_gb()) < self.min_free_gb:
            if not warned:
                self.state.log(job=job.name, status="waiting", mem_available_gb=round(free, 1))
                warned = True
            time.sleep(self.poll_s)

    def run_job(self, job: Job) -> str:
        cfg = effective_config(job)
        out = Path(cfg["out_dir"])
        log_path = out.with_name(out.name + ".log")
        started_before = any(e["status"] == "started" for e in self.state.of(job.name))
        if (out / "ckpt.pt").exists() and not started_before:
            self.state.log(job=job.name, status="failed", reason=f"{out} already holds a checkpoint from another run")
            return "failed"
        extra = self.state.extra_overrides(job.name)
        resume = started_before and (out / "ckpt.pt").exists()
        halvings = sum(1 for e in self.state.of(job.name) if e["status"] == "halved")
        interrupted = started_before  # an earlier start of this job never finished
        while True:
            self.wait_for_memory(job)
            out.parent.mkdir(parents=True, exist_ok=True)
            cmd = command(job, extra, resume)
            self.state.log(job=job.name, status="started", resume=resume, extra=extra, log=str(log_path),
                           mem_available_gb=round(mem_available_gb(), 1), interrupted=interrupted)
            interrupted = False
            with open(log_path, "a") as log:
                self.child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                try:
                    rc = self.child.wait()
                finally:  # never leave a job running behind a queue that has gone
                    if self.child.poll() is None:
                        self.child.terminate()
                        self.child.wait()
                    self.child = None
            if self.stopping:
                self.state.log(job=job.name, status="stopped", rc=rc, signal=self.stopping)
                raise SystemExit(128 + self.stopping)
            if rc == 0:
                self.state.log(job=job.name, status="done", out_dir=str(out))
                return "done"
            if rc in OOM_CODES:
                current = apply_overrides(copy.deepcopy(cfg), extra)
                sets = halve_batch(current, job.module) if halvings < self.max_halvings else None
                if sets is None:
                    self.state.log(job=job.name, status="oom", rc=rc, log=str(log_path))
                    return "oom"
                extra = merge(extra, sets)
                halvings += 1
                resume = (out / "ckpt.pt").exists()
                self.state.log(job=job.name, status="halved", rc=rc, extra=extra, resume=resume)
                continue
            self.state.log(job=job.name, status="failed", rc=rc, log=str(log_path))
            return "failed"

    def run(self, watch: bool = False) -> int:
        def stop(signum: int, _frame: Any) -> None:
            # Only signal the job here: the main loop is inside child.wait(), and waiting (or printing)
            # again in a signal handler can deadlock or fail. run_job sees `stopping` and exits.
            # The signal may arrive more than once (from `uv run`, `timeout` and the terminal).
            if self.stopping:
                return
            self.stopping = signum
            os.write(2, f"queue stopping on signal {signum}; start it again to resume\n".encode())
            if self.child is None:
                raise SystemExit(128 + signum)
            self.child.terminate()

        self._lock = open(self.lock_path, "a+")  # noqa: SIM115 - held until run() returns
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.seek(0)
            holder = self._lock.read().strip()
            print(f"another fold queue is running ({holder}); only one job runs at a time", file=sys.stderr)
            return 75
        self._lock.truncate(0)
        self._lock.write(f"pid {os.getpid()}, {self.path}\n")
        self._lock.flush()

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        failures = 0
        try:
            while True:
                job = self.next_job()
                if job is None:
                    if not watch:
                        return 1 if failures else 0
                    time.sleep(self.poll_s)
                    continue
                failures += self.run_job(job) != "done"
        finally:
            self._lock.close()  # releases the lock


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queue", type=Path)
    ap.add_argument("--watch", action="store_true", help="keep waiting for new jobs instead of exiting when done")
    ap.add_argument("--dry-run", action="store_true", help="print the pending jobs' commands and exit")
    ap.add_argument("--min-free", type=float, default=4.0, help="GB of available memory needed to start a job")
    ap.add_argument("--max-halvings", type=int, default=2)
    args = ap.parse_args()
    q = Queue(args.queue, args.min_free, args.max_halvings)
    if args.dry_run:
        for job in parse_queue(args.queue.read_text()):
            status = q.state.status(job.name) or "pending"
            print(f"[{status}] {job.name}: {shlex.join(command(job, q.state.extra_overrides(job.name), False))}")
        return
    sys.exit(q.run(args.watch))


if __name__ == "__main__":
    main()
