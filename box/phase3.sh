#!/usr/bin/env bash
# After phase2.sh (S6 leaves the as-served config up: NVFP4, DFlash-2, prefix caching): does Glimmer write its answer
# in its reasoning first (spec/copy_check.py), and can it count the articles in the 131K stack
# (determinism/count_articles.py)? Waits for PHASE2-DONE in the phase-2 log.
set -uo pipefail
OUT=~/lab/phase2
PY=~/vllm-env/bin/python
URL=http://127.0.0.1:18000
while ! grep -q PHASE2-DONE "$OUT/phase2.log"; do sleep 20; done
echo "[$(date -u +%H:%M:%S)] copy check"
(cd ~/lab/spec && $PY copy_check.py --url $URL --n 3 --out "$OUT/copy.jsonl") 2>&1 | grep -v -i warn
echo "[$(date -u +%H:%M:%S)] count articles"
(cd ~/lab/determinism && $PY count_articles.py --url $URL --n 5 --out "$OUT/count.jsonl") 2>&1 | grep -v -i warn
echo "[$(date -u +%H:%M:%S)] PHASE3-DONE"
