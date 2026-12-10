"""Training-speed table for plan section 2 (task 0.2), from short runs made through the queue.

    uv run python scripts/speed_table.py runs/speed

Each run in the folder trained for a few hundred steps and evaluated once, at its config's real
evaluation settings. Speed per step is the median over log intervals, skipping the first (start-up), and the
best interval shows the speed without contention from other programs;
the trainers take the wall time before evaluating, so no interval includes evaluation. Hours for a
full run add evaluation: for text at the config's cadence, and for reasoning scaled from the measured
cost per test problem to the schedule in configs/reasoning/latent.yaml. The load average comes from
the queue's state file.
"""

from __future__ import annotations

import json
import statistics
from itertools import pairwise
import sys
from pathlib import Path

import yaml

PLAN_EVAL = yaml.safe_load(Path("configs/reasoning/latent.yaml").read_text())["eval"]


def summarise(run: Path, load: dict[str, float]) -> dict:
    rec = json.loads((run / "run.json").read_text())
    cfg = rec["config"]
    lines = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    steps = [(m["step"], m["wall_s"]) for m in lines]
    rates = [(w1 - w0) / (s1 - s0) for (s0, w0), (s1, w1) in pairwise(steps[1:])]
    s_step, best = statistics.median(rates), min(rates)
    eval_s = lines[-1]["eval_s"]
    o = cfg["optim"]
    eff_batch = o["batch_size"] * o.get("accum", 1)
    if "tokens" in rec:  # text: 100M tokens per run
        per_step = eff_batch * cfg["data"]["seq_len"]
        unit, n_steps = f"{per_step / s_step:,.0f} tokens/s", 100e6 / per_step
        best_unit = f"{per_step / best:,.0f}"
        every = cfg.get("eval_every", 100)
        run_eval_s = (n_steps / every) * eval_s
    else:  # reasoning: 400,000 problems per run, scaled from the measured cost per test problem
        unit, n_steps = f"{s_step:.2f} s/step", 400_000 / eff_batch
        best_unit = f"{best:.2f}"
        e = PLAN_EVAL
        done = [v for v in lines[-1].values() if isinstance(v, dict) and "acc" in v]
        measured = sum(v.get("n", cfg["eval"].get("final_n", cfg["eval"]["n"])) for v in done)
        per_problem = eval_s / measured
        n_mid = int(n_steps // e["every"]) - (n_steps % e["every"] == 0)
        run_eval_s = per_problem * len(done) * (n_mid * e["n"] + e["final_n"])
    run_h = (n_steps * s_step + run_eval_s) / 3600
    return {"run": run.name, "params_m": rec["params_model"] / 1e6, "batch": f"{o['batch_size']}x{o.get('accum', 1)}",
            "speed": unit, "best": best_unit, "eval_s": eval_s, "peak_mb": rec["peak_rss_mb"], "run_h": run_h,
            "eval_share": run_eval_s / 3600 / run_h, "load": load.get(run.name)}


def main() -> None:
    folder = Path(sys.argv[1])
    load = {}
    state = folder / "queue.txt.state.jsonl"
    if state.exists():
        for e in map(json.loads, state.read_text().splitlines()):
            if e["status"] in ("started", "done"):
                load.setdefault(e["job"], []).append(e["load"])
    load = {k: max(v) for k, v in load.items()}
    print("| Run | Parameters | Batch | Speed (median) | Best interval | Eval (s) | Peak memory | Full run | Eval share | Load |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for run in sorted(p for p in folder.iterdir() if (p / "run.json").exists()):
        r = summarise(run, load)
        print(f"| {r['run']} | {r['params_m']:.1f}M | {r['batch']} | {r['speed']} | {r['best']} | {r['eval_s']:.0f} | "
              f"{r['peak_mb']:,.0f} MB | {r['run_h']:.1f} h | {r['eval_share']:.0%} | {r['load']} |")


if __name__ == "__main__":
    main()
