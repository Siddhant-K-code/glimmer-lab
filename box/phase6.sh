#!/usr/bin/env bash
# Phase 6, after phase5.sh, on the as-served server it leaves up: requested length vs returned length by reasoning
# effort (spec/length_check.py).
set -uo pipefail
OUT=~/lab/phase2
PY=~/vllm-env/bin/python
URL=http://127.0.0.1:18000
cd ~/lab || exit 1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
while ! grep -q PHASE5-DONE "$OUT/phase5.log" 2>/dev/null; do sleep 20; done
log "length"
(cd spec && $PY length_check.py --url $URL --n 4 --concurrency 8 --out "$OUT/length.jsonl") 2>&1 | grep -v -i warn
log "PHASE6-DONE"
