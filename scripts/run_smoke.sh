#!/usr/bin/env bash
# Run the three TinyStories smoke tests one after another, with capped resources,
# because this laptop is shared: at most 1.5 GB RAM and 4 cores each, at low priority.
set -u
cd "$(dirname "$0")/.."
mkdir -p runs/smoke
for c in token compressed compressed_v2; do
  systemd-run --user --scope --quiet -p MemoryMax=1500M -p MemorySwapMax=0 -p CPUQuota=400% \
    nice -n 10 uv run python -m fold.train "configs/smoke/$c.yaml" \
    --set optim.steps=500 eval_every=100 threads=4 > "runs/smoke/$c.log" 2>&1 \
    || echo "FAILED: $c (see runs/smoke/$c.log)"
done
for c in token compressed compressed_v2; do
  echo "== $c"
  grep val_loss "runs/smoke/$c.log" | python3 -I -c '
import sys, json
for line in sys.stdin:
    d = json.loads(line)
    extra = {k: round(d[k], 3) for k in ("jepa", "sigreg", "z_eff_rank") if k in d}
    print(d["step"], round(d["val_loss"], 3), extra, d["wall_s"])'
done
