#!/usr/bin/env bash
# Phase 7, after phase6.sh, on the as-served server: the raw output of the #149 task with no tools defined
# (agentic/notools_raw.py).
set -uo pipefail
OUT=~/lab/phase2
PY=~/vllm-env/bin/python
cd ~/lab || exit 1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
while ! grep -q PHASE6-DONE "$OUT/phase6.log" 2>/dev/null; do sleep 20; done
log "no-tools raw output"
(cd agentic && $PY notools_raw.py --request first-request-149.json --model-dir ~/models/NVFP4 --n 3 \
   --out "$OUT/notools-raw.jsonl") 2>&1 | grep -v -i warn
log "PHASE7-DONE"
