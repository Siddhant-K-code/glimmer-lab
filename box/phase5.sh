#!/usr/bin/env bash
# Phase 5, after phase4.sh.
#  1. KV-cache quantisation. Meta's recipe (NVFP4 for the 13 global layers, BF16 for the 39 sliding-window layers,
#     "nvfp4_swa_fp8" in their guide) is not in vLLM 0.35's kv_cache_dtype list, so this measures the two whole-cache
#     options the build has, fp8 and nvfp4, both stricter than the recipe. Same KLD windows and logprob repeatability
#     as phase2.sh S3.
#  2. Greedy determinism with DFlash on and prefix caching off: with both on, the first of five sequential greedy
#     requests differs from the four after it, and with DFlash off it never does; this isolates the prefix cache.
#  3. Depth or content? The same 2,048 tokens from 16K and 30K into the 32K windows, scored on their own
#     (windows-offset.json), under NVFP4 and BF16, to compare with the same tokens scored inside the 32K window.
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
determinism() {
  log "determinism $1"
  (cd determinism && $PY determinism.py --url $URL --lengths "$2" --repeats 5 --label "$1" \
     --out "$OUT/determinism.jsonl") 2>&1 | grep -v -i warn
}
collect() {  # windows label
  (cd kld && $PY collect_logprobs.py --url $URL --windows "$1" --label "$2" --out "$OUT/logprobs") 2>&1 | grep -v -i warn
}
while ! grep -q PHASE4-DONE "$OUT/phase4.log"; do sleep 20; done
for kv in fp8 nvfp4; do
  serve CKPT=NVFP4 KV=$kv DFLASH=0 PREFIX=0 SEQS=32 || continue
  collect "$OUT/windows.json" nvfp4-kv$kv
  (cd determinism && $PY logprob_repeat.py --url $URL --lengths 2048,4096,32768 --repeats 3 --label nvfp4-kv$kv \
     --out "$OUT/logprob_repeat.jsonl") 2>&1 | grep -v -i warn
done
serve CKPT=NVFP4 DFLASH=1 PREFIX=0 SEQS=32 && determinism dflash-noprefix 1024,4096,32768
serve CKPT=NVFP4 DFLASH=0 PREFIX=0 SEQS=32 && collect "$OUT/windows-offset.json" offset-nvfp4-kvauto
serve CKPT=BF16 DFLASH=0 PREFIX=0 SEQS=16 MAXLEN=65536 && collect "$OUT/windows-offset.json" offset-bf16-kvauto
serve CKPT=NVFP4 DFLASH=1 PREFIX=1 SEQS=32
log "PHASE5-DONE"
