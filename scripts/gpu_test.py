"""Integrated GPU test (plan task 0.3): time real training steps on the Intel GPU and on 4 CPU threads.

    python3 scripts/gpu_test.py [--out runs/gpu-test] [--steps 20] [--rounds 2] [--only NAME ...]

Every job runs the trainers' own step (data, loss, backward, clipping, optimiser) on the same batches,
under the plan's limits: 1.5 GB (`--gpu-limit-mb` for the GPU jobs), no swap, 4 threads, nice 10. The
GPU takes its memory from system RAM, so this supervisor watches total available memory 10 times a second and
kills the job if it falls below `--min-free` GB. It also holds the run queue's lock, so that no
training job runs at the same time.

Devices alternate within a round, because other programs load the laptop. The first `--warmup` steps
are not timed: the GPU compiles its kernels then, and reasoning batches keep bringing new shapes.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "r5m": ("reasoning", "configs/reasoning/latent.yaml", []),
    "fold8m": ("text", "configs/text/fold.yaml", []),
}
# name -> (python environment, device, extra overrides)
DEVICES = {
    "cpu": (".venv", "cpu", []),
    "gpu": (".venv-xpu", "xpu", []),
    "gpu-bf16": (".venv-xpu", "xpu", ["amp=bf16"]),
}


# ---------------------------------------------------------------- worker: one model on one device
def worker(args: argparse.Namespace) -> None:
    import torch
    import yaml

    from fold.config import apply_overrides
    from fold.device import autocast, peak_rss_mb, pick_device

    cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.set)
    device = pick_device(cfg)
    torch.manual_seed(0)
    ocfg, bs = cfg["optim"], cfg["optim"]["batch_size"]
    if args.kind == "reasoning":
        from fold.data.reasoning.common import LazyProblems
        from fold.data.reasoning.encode import collate
        from fold.models.reasoning import ReasoningObjective
        from fold.train_reasoning import build

        model, _ = build(cfg)
        model.to(device)
        obj = ReasoningObjective.from_dict(cfg.get("objective"))
        params = list(model.parameters())
        d = cfg["data"]
        data = LazyProblems(Path(d["dir"]) / f"{d['task']}_{d['order']}_train.jsonl")
        gen = torch.Generator().manual_seed(0)

        def loss_of(step: int):
            idx = torch.randint(0, len(data), (bs,), generator=gen).tolist()
            return model.losses(collate([data[i] for i in idx]).to(device), obj, step)[0]
    else:
        from fold.models.build import Objective, build_model
        from fold.train import TokenStream

        model = build_model(cfg["model"]).to(device)
        objective = Objective(model, cfg.get("objective")).to(device)
        params = list(model.parameters()) + list(objective.parameters())
        data = TokenStream(cfg["data"]["train"], cfg["data"]["seq_len"], 0)

        def loss_of(step: int):
            return objective(model, data.batch(bs).to(device), step)[0]

    from fold.train import lr_at, make_optimizer

    opt, amp, accum = make_optimizer(params, ocfg), autocast(device, cfg), ocfg.get("accum", 1)
    times, losses = [], []
    for step in range(args.warmup + args.steps):
        t0 = time.perf_counter()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, ocfg)
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            with amp:
                loss = loss_of(step)
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(params, ocfg.get("grad_clip", 1.0)).item()
        opt.step()
        if device == "xpu":
            torch.xpu.synchronize()
        times.append(time.perf_counter() - t0)
        losses.append(loss.item())
    res = {"warmup_s": [round(t, 3) for t in times[: args.warmup]], "step_s": [round(t, 4) for t in times[args.warmup :]],
           "loss_first": losses[0], "loss_last": losses[-1], "peak_rss_mb": peak_rss_mb(), "torch": torch.__version__}
    if device == "xpu":
        res["gpu_allocated_mb"] = round(torch.xpu.max_memory_allocated() / 2**20)
        res["gpu_reserved_mb"] = round(torch.xpu.max_memory_reserved() / 2**20)
    Path(args.result).write_text(json.dumps(res))


# ---------------------------------------------------------------- supervisor
def mem_available_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def on_mains() -> bool:
    supplies = Path("/sys/class/power_supply").iterdir()
    return any((s / "online").exists() and (s / "online").read_text().strip() == "1" for s in supplies)


def cgroup_peak_mb(unit: str) -> float | None:
    out = subprocess.run(["systemctl", "--user", "show", unit, "-p", "ControlGroup", "--value"],
                         capture_output=True, text=True).stdout.strip()
    try:
        return round(int(Path(f"/sys/fs/cgroup{out}/memory.peak").read_text()) / 2**20) if out else None
    except (OSError, ValueError):
        return None


def run_job(name: str, dev: str, rnd: int, args: argparse.Namespace) -> dict:
    kind, config, overrides = MODELS[name]
    venv, device, extra = DEVICES[dev]
    unit = f"fold-gpu-test-{os.getpid()}-{name}-{dev}-{rnd}.scope"
    result = args.out / f"{name}-{dev}-{rnd}.result.json"
    result.unlink(missing_ok=True)
    rec = {"model": name, "device": dev, "round": rnd, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "mains": on_mains(), "load_before": round(os.getloadavg()[0], 1), "free_before_gb": round(mem_available_gb(), 2)}
    limit_mb = 1500 if device == "cpu" else args.gpu_limit_mb
    rec["limit_mb"] = limit_mb
    if rec["free_before_gb"] < args.min_free + limit_mb / 1024:  # room for the whole job
        return {**rec, "status": "not started: too little free memory"}
    cmd = ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}", "-p", f"MemoryMax={limit_mb}M",
           "-p", "MemorySwapMax=0", "-p", "CPUQuota=400%",
           "systemd-inhibit", "--what=sleep:idle", "--who=fold", "--why=GPU test", "--mode=block", "nice", "-n", "10",
           f"{venv}/bin/python", "scripts/gpu_test.py", "--worker", "--kind", kind, "--config", config,
           "--steps", str(args.steps), "--warmup", str(args.warmup), "--result", str(result),
           "--set", *overrides, *extra, f"device={device}", "threads=4"]
    low, peak, stopped = rec["free_before_gb"], None, None
    t0 = time.time()
    with open(args.out / f"{name}-{dev}-{rnd}.log", "w") as log:
        child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "PYTHONPATH": str(ROOT)})
        n = 0
        while child.poll() is None:
            low = min(low, mem_available_gb())
            if low < args.min_free:
                stopped = "free memory fell below the limit"
            elif time.time() - t0 > args.timeout:
                stopped = "timeout"
            if stopped:
                subprocess.run(["systemctl", "--user", "kill", "--signal=KILL", unit], capture_output=True)
                child.wait()
                break
            if n % 5 == 0:
                peak = cgroup_peak_mb(unit) or peak
            n += 1
            time.sleep(0.1)
    rec |= {"load_after": round(os.getloadavg()[0], 1), "lowest_free_gb": round(low, 2), "job_peak_mb": peak,
            "seconds": round(time.time() - t0, 1)}
    if stopped or child.returncode or not result.exists():
        return {**rec, "status": stopped or f"failed, exit code {child.returncode}"}
    return {**rec, "status": "ok", **json.loads(result.read_text())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("runs/gpu-test"))
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--min-free", type=float, default=4.0)
    ap.add_argument("--gpu-limit-mb", type=int, default=1500, help="memory limit of the GPU jobs")
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds per job")
    ap.add_argument("--only", nargs="*", choices=list(MODELS))
    ap.add_argument("--devices", nargs="*", choices=list(DEVICES), default=list(DEVICES))
    for a in ("--worker",):
        ap.add_argument(a, action="store_true", help=argparse.SUPPRESS)
    for a in ("--kind", "--config", "--result"):
        ap.add_argument(a, help=argparse.SUPPRESS)
    ap.add_argument("--set", nargs="*", default=[], help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args)

    os.chdir(ROOT)
    args.out.mkdir(parents=True, exist_ok=True)
    lock = open(Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "fold-queue.lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("a fold queue is running; only one job runs at a time")
    records = []
    for rnd in range(args.rounds):
        for name in args.only or MODELS:
            for dev in args.devices:
                rec = run_job(name, dev, rnd, args)
                records.append(rec)
                with open(args.out / "results.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
                med = f"{statistics.median(rec['step_s']):.3f} s/step" if rec["status"] == "ok" else ""
                print(name, dev, rnd, rec["status"], med, f"lowest free {rec.get('lowest_free_gb')} GB", flush=True)
    print("\n| Model | Device | Median step | Best step | Job peak | GPU reserved | Lowest free | Speedup |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for name in args.only or MODELS:
        base = None
        for dev in args.devices:
            ok = [r for r in records if r["model"] == name and r["device"] == dev and r["status"] == "ok"]
            if not ok:
                continue
            steps = [t for r in ok for t in r["step_s"]]
            med = statistics.median(steps)
            base = med if dev == "cpu" else base
            print(f"| {name} | {dev} | {med:.3f} s | {min(steps):.3f} s | {max(r['job_peak_mb'] or 0 for r in ok)} MB | "
                  f"{max(r.get('gpu_reserved_mb', 0) for r in ok)} MB | {min(r['lowest_free_gb'] for r in ok)} GB | "
                  f"{f'{base / med:.2f}x' if base else '-'} |")


if __name__ == "__main__":
    main()
