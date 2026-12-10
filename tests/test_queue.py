import json
import sys
from pathlib import Path

import pytest
import yaml

from fold import queue as fq


@pytest.fixture(autouse=True)
def private_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(fq, "LOCK", tmp_path / "queue.lock")


def write_config(tmp_path, batch=16, out="run"):
    cfg = {"out_dir": str(tmp_path / out), "optim": {"batch_size": batch, "steps": 10},
           "data": {"seq_len": 8, "eval_batches": 4}}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_parse_queue_reads_jobs_and_rejects_mistakes():
    jobs = fq.parse_queue("# comment\n\na fold.train c.yaml seed=1 out_dir=x  # note\nb fold.train_reasoning d.yaml\n")
    assert [(j.name, j.module, j.config, j.overrides) for j in jobs] == [
        ("a", "fold.train", "c.yaml", ["seed=1", "out_dir=x"]), ("b", "fold.train_reasoning", "d.yaml", [])]
    for bad in ["a fold.train", "a fold.other c.yaml", "a fold.train c.yaml seed", "a fold.train c\na fold.train c"]:
        with pytest.raises(ValueError):
            fq.parse_queue(bad)


def test_halve_batch_keeps_effective_batch_and_eval_windows():
    cfg = {"optim": {"batch_size": 16, "accum": 2}, "data": {"eval_batches": 8}}
    assert fq.halve_batch(cfg, "fold.train") == [
        "optim.batch_size=8", "optim.accum=4", "data.eval_batch=8", "data.eval_batches=16"]
    assert fq.halve_batch(cfg, "fold.train_reasoning") == ["optim.batch_size=8", "optim.accum=4"]
    assert fq.halve_batch({"optim": {"batch_size": 1}}, "fold.train_reasoning") is None


def test_merge_lets_later_overrides_win():
    assert fq.merge(["optim.batch_size=8", "optim.accum=2"], ["optim.batch_size=4", "optim.accum=4"]) == [
        "optim.batch_size=4", "optim.accum=4"]


@pytest.fixture
def fake_runs(monkeypatch):
    """Replace the capped trainer with a script: it fails with the OOM code until the batch is small enough."""
    class Runs:
        fits = 1000  # largest batch that does not get killed

    runs = Runs()
    runs.calls = []

    def command(job, extra, resume):
        sets = dict(s.split("=", 1) for s in job.overrides + extra)
        base = yaml.safe_load(Path(job.config).read_text())
        bs = int(sets.get("optim.batch_size", base["optim"]["batch_size"]))
        out = sets.get("out_dir", base["out_dir"])
        runs.calls.append({"job": job.name, "bs": bs, "resume": resume})
        code = f"import os,sys; os.makedirs({out!r}, exist_ok=True); open({out!r}+'/ckpt.pt','w').close(); " \
               f"sys.exit(137 if {bs} > {runs.fits} else 0)"
        return [sys.executable, "-c", code]

    monkeypatch.setattr(fq, "command", command)
    monkeypatch.setattr(fq, "mem_available_gb", lambda: 100.0)
    return runs


def test_two_jobs_run_in_order_and_are_skipped_once_done(tmp_path, fake_runs):
    cfg = write_config(tmp_path)
    qf = tmp_path / "q.txt"
    qf.write_text(f"a fold.train {cfg} out_dir={tmp_path}/a\nb fold.train {cfg} out_dir={tmp_path}/b\n")
    assert fq.Queue(qf).run() == 0
    assert [c["job"] for c in fake_runs.calls] == ["a", "b"]
    assert fq.Queue(qf).run() == 0  # nothing left to do
    assert len(fake_runs.calls) == 2


def test_oom_halves_batch_and_resumes(tmp_path, fake_runs):
    fake_runs.fits = 4
    cfg = write_config(tmp_path, batch=16)
    qf = tmp_path / "q.txt"
    qf.write_text(f"a fold.train {cfg} out_dir={tmp_path}/a\n")
    assert fq.Queue(qf, max_halvings=2).run() == 0
    assert [(c["bs"], c["resume"]) for c in fake_runs.calls] == [(16, False), (8, True), (4, True)]
    events = [json.loads(line) for line in (tmp_path / "q.txt.state.jsonl").read_text().splitlines()]
    assert [e["status"] for e in events] == ["started", "halved", "started", "halved", "started", "done"]
    assert events[-2]["extra"] == ["optim.batch_size=4", "optim.accum=4", "data.eval_batch=4", "data.eval_batches=16"]


def test_oom_gives_up_after_max_halvings(tmp_path, fake_runs):
    fake_runs.fits = 1
    cfg = write_config(tmp_path, batch=16)
    qf = tmp_path / "q.txt"
    qf.write_text(f"a fold.train {cfg} out_dir={tmp_path}/a\n")
    assert fq.Queue(qf, max_halvings=1).run() == 1
    assert fq.Queue(qf).state.status("a") == "oom"


def test_refuses_an_output_folder_it_did_not_create(tmp_path, fake_runs):
    cfg = write_config(tmp_path)
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "ckpt.pt").write_text("")
    qf = tmp_path / "q.txt"
    qf.write_text(f"a fold.train {cfg} out_dir={tmp_path}/old\n")
    assert fq.Queue(qf).run() == 1
    assert fake_runs.calls == []


def test_interrupted_job_resumes_with_its_halved_batch(tmp_path, fake_runs):
    cfg = write_config(tmp_path, batch=16)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "ckpt.pt").write_text("")
    qf = tmp_path / "q.txt"
    qf.write_text(f"a fold.train {cfg} out_dir={tmp_path}/a\n")
    extra = ["optim.batch_size=8", "optim.accum=2"]
    (tmp_path / "q.txt.state.jsonl").write_text(json.dumps({"job": "a", "status": "started", "extra": extra}) + "\n")
    assert fq.Queue(qf).run() == 0
    assert fake_runs.calls == [{"job": "a", "bs": 8, "resume": True}]


def test_stop_signal_ends_the_job_and_a_restart_resumes_it(tmp_path, monkeypatch):
    import os
    import signal
    import threading

    cfg = write_config(tmp_path)
    out = tmp_path / "a"
    calls = []

    def command(job, extra, resume):
        calls.append(resume)
        code = f"import os,time; os.makedirs({str(out)!r}, exist_ok=True); open({str(out)!r}+'/ckpt.pt','w').close(); " \
               + ("time.sleep(60)" if len(calls) == 1 else "pass")
        return [sys.executable, "-c", code]

    monkeypatch.setattr(fq, "command", command)
    monkeypatch.setattr(fq, "mem_available_gb", lambda: 100.0)
    qf = tmp_path / "q.txt"
    qf.write_text(f"a fold.train {cfg} out_dir={out}\n")
    threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGTERM)).start()
    previous = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    try:
        with pytest.raises(SystemExit) as stopped:
            fq.Queue(qf).run()
    finally:
        signal.signal(signal.SIGTERM, previous[0])
        signal.signal(signal.SIGINT, previous[1])
    assert stopped.value.code == 128 + signal.SIGTERM
    q = fq.Queue(qf)
    assert q.state.status("a") == "stopped"
    try:
        assert q.run() == 0
    finally:
        signal.signal(signal.SIGTERM, previous[0])
        signal.signal(signal.SIGINT, previous[1])
    assert calls == [False, True]
    assert q.state.events[-2]["interrupted"] is True


def test_a_second_queue_refuses_to_start(tmp_path, fake_runs):
    import fcntl

    cfg = write_config(tmp_path)
    qf = tmp_path / "q.txt"
    qf.write_text(f"a fold.train {cfg} out_dir={tmp_path}/a\n")
    with open(fq.LOCK, "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert fq.Queue(qf).run() == 75
    assert fake_runs.calls == []
