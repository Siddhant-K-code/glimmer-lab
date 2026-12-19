#!/usr/bin/env bash
# Phase 4, after phase3.sh, on the as-served server it leaves up (NVFP4, DFlash-2, prefix caching):
#   replay   Claude Code's first request for #149 with parts removed (agentic/cc_replay.py): what makes Glimmer terse?
#   speed    greedy decode speed by content, DFlash on (S6) and off (S7), same prompts (spec/accept_by_channel.py)
#   number   reasoning strengths that separate the number's value from its tokens (strength/run_strength.py)
#   batchinv VLLM_BATCH_INVARIANT=1 with DFlash off and prefix caching off (S8), then with both on (S9): does it make
#            greedy decoding repeatable, and does it survive speculative decoding?
#   S10      back to the as-served config
set -uo pipefail
OUT=~/lab/phase2
PY=~/vllm-env/bin/python
URL=http://127.0.0.1:18000
cd ~/lab || exit 1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
serve() {
  log "serve: $*"
  if ! env "$@" ~/lab/box/serve.sh; then log "SERVE FAILED: $*"; return 1; fi
  curl -s $URL/v1/chat/completions -H content-type:application/json -d '{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"Say OK."}],"max_tokens":8,"chat_template_kwargs":{"reasoning_effort":"low"}}' >/dev/null
}
determinism() {
  log "determinism $1"
  (cd determinism && $PY determinism.py --url $URL --lengths "$2" --repeats 5 --label "$1" \
     --out "$OUT/determinism.jsonl") 2>&1 | grep -v -i warn
}
while ! grep -q PHASE3-DONE "$OUT/phase3.log"; do sleep 20; done

log "replay"
(cd agentic && $PY cc_replay.py --request first-request-149.json --url $URL --n 5 --out "$OUT/replay.jsonl") \
  2>&1 | grep -v -i warn
log "speed, DFlash on, greedy"
(cd spec && $PY accept_by_channel.py --url $URL --model-dir ~/models/NVFP4 --n 2 --efforts low,xhigh --temperature 0 \
   --label dflash-greedy --out "$OUT/speed.jsonl") 2>&1 | grep -v -i warn | tail -40
log "strength numbers"
(cd strength && $PY run_strength.py --url $URL --model-dir ~/models/NVFP4 --kinds mult,count --n 2 --concurrency 12 \
   --strengths 100,163,300,700,999,1000,1630,10000,16300,100000,163000,10000000 --out "$OUT/strength-numbers.jsonl") \
   2>&1 | grep -v -i warn | tail -5

serve CKPT=NVFP4 DFLASH=0 PREFIX=1 SEQS=32 && {
  log "speed, DFlash off, greedy"
  (cd spec && $PY accept_by_channel.py --url $URL --model-dir ~/models/NVFP4 --n 2 --efforts low,xhigh --temperature 0 \
     --label nodflash-greedy --out "$OUT/speed.jsonl") 2>&1 | grep -v -i warn | tail -40
}
serve VLLM_BATCH_INVARIANT=1 CKPT=NVFP4 DFLASH=0 PREFIX=0 SEQS=32 && determinism batchinv-nodflash-noprefix 1024,4096,32768
serve VLLM_BATCH_INVARIANT=1 CKPT=NVFP4 DFLASH=1 PREFIX=1 SEQS=32 && determinism batchinv-dflash-prefix 1024,4096,32768
serve CKPT=NVFP4 DFLASH=1 PREFIX=1 SEQS=32
log "PHASE4-DONE"
