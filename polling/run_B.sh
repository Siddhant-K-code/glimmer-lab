#!/usr/bin/env bash
# Experiment B on Muse Glimmer 1.5: the QwenLM/Qwen4#16 polling curve (Suaroman's synthetic.py, unmodified) at three
# reasoning efforts, then the end-of-context nudge. Glimmer has no "none" effort; its template rejects it.
set -uo pipefail
cd "$(dirname "$0")"
URL=${URL:-http://127.0.0.1:18000}
C=${C:-6}
PY=${PY:-python3}
$PY run_polling.py --url "$URL" --model muse-glimmer-1.5 --efforts low,high,xhigh \
  --polls 0,1,2,5,10,25,50,100 --reasoning both --n 20 --concurrency "$C" --out polling.jsonl
for nudge in user system; do
  $PY run_polling.py --url "$URL" --model muse-glimmer-1.5 --efforts high,xhigh \
    --polls 10,50 --reasoning both --n 20 --nudge "$nudge" --concurrency "$C" --out nudge.jsonl
done
echo B-DONE
