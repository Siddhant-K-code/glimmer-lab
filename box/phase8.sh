#!/usr/bin/env bash
# Phase 8, after phase7.sh: what batch-invariant mode costs. Output throughput at concurrency 1, 8 and 32
# (spec/throughput.py, greedy, 512 output tokens each) with and without VLLM_BATCH_INVARIANT=1, DFlash on and off.
set -uo pipefail
OUT=~/lab/phase2
PY=~/vllm-env/bin/python
URL=http://127.0.0.1:18000
cd ~/lab || exit 1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
serve() {
  log "serve: $*"
  if ! env "$@" ~/lab/box/serve.sh; then log "SERVE FAILED: $*"; return 1; fi
}
tput() {
  log "throughput $1"
  (cd spec && $PY throughput.py --url $URL --label "$1" --concurrency 1,8,32 --out "$OUT/throughput.jsonl") \
    2>&1 | grep -v -i warn
}
while ! grep -q PHASE7-DONE "$OUT/phase7.log" 2>/dev/null; do sleep 20; done
tput served-dflash
serve VLLM_BATCH_INVARIANT=1 CKPT=NVFP4 DFLASH=1 PREFIX=1 SEQS=32 && tput batchinv-dflash
serve VLLM_BATCH_INVARIANT=1 CKPT=NVFP4 DFLASH=0 PREFIX=1 SEQS=32 && tput batchinv-nodflash
serve CKPT=NVFP4 DFLASH=0 PREFIX=1 SEQS=32 && tput nodflash
serve CKPT=NVFP4 DFLASH=1 PREFIX=1 SEQS=32
log "PHASE8-DONE"
