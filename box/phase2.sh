#!/usr/bin/env bash
# Phase 2 on the GPU box, after the agent runs: one server configuration at a time, nothing else on the GPU.
#
#   S1  NVFP4, DFlash-2 on, prefix caching on, per-request spec-decode metrics
#       determinism (greedy, sequential and batched), DFlash acceptance by channel, LLMTraceFX pack x2
#   S2  NVFP4, DFlash off, prefix on       determinism, LLMTraceFX pack x2 (the A/B against S1)
#   S3  NVFP4, DFlash off, prefix off      determinism, prompt-logprob repeatability, KLD windows (nvfp4)
#   S4  NVFP4, DFlash off, prefix off, KV nvfp4_swa_fp8 (Meta's 4-bit KV recipe)   KLD, logprob repeatability
#   S5  BF16,  DFlash off, prefix off      KLD reference, determinism
#   S6  back to S1's serving config
#
#   STEPS="S1 S2 S3 S4 S5 S6" ~/lab/box/phase2.sh     (run under setsid nohup; log in ~/lab/phase2/phase2.log)
set -uo pipefail
STEPS=${STEPS:-S1 S2 S3 S4 S5 S6}
OUT=~/lab/phase2
mkdir -p "$OUT" "$OUT/ltfx" "$OUT/logprobs"
PY=~/vllm-env/bin/python
LTFX=~/.local/bin/llmtracefx-optimizer
URL=http://127.0.0.1:18000
cd ~/lab || exit 1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

serve() {  # env assignments..., then serve.sh
  log "serve: $*"
  if ! env "$@" ~/lab/box/serve.sh; then log "SERVE FAILED: $*"; return 1; fi
  curl -s $URL/v1/chat/completions -H content-type:application/json -d '{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"Say OK."}],"max_tokens":8,"chat_template_kwargs":{"reasoning_effort":"low"}}' >/dev/null
}

determinism() {  # label lengths
  log "determinism $1"
  (cd determinism && $PY determinism.py --url $URL --lengths "$2" --repeats 5 --label "$1" \
     --out "$OUT/determinism.jsonl") 2>&1 | grep -v -i warn
}

specmetrics() {
  curl -s $URL/metrics | grep -E '^vllm:(spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total|generation_tokens_total)\{' \
    | sed -E 's/\{[^}]*\}//' | awk '{printf "\"%s\": %s, ", $1, $2}'
}

ltfx() {  # label rep method depth
  log "llmtracefx $1 rep $2"
  printf '{"speculative_method": "%s", "num_speculative_tokens": %s}\n' "$3" "$4" > "$OUT/ltfx/engine-$1.json"
  local before after
  before=$(specmetrics)
  $LTFX workloads run-api --matrix ~/lab/ltfx/matrix-pack/manifest.json --output-dir "$OUT/ltfx/$1-r$2" \
    --provider vllm-box --endpoint $URL/v1/chat/completions --model-id muse-glimmer-1.5 --api-key-env NO_KEY \
    --temperature 0 --top-logprobs 20 --engine-probe vllm --engine-config "$OUT/ltfx/engine-$1.json" \
    --reasoning-effort low --request-timeout 600 --mode autoregressive --no-resume 2>&1 | tail -4
  after=$(specmetrics)
  echo "{\"label\": \"$1\", \"rep\": $2, \"before\": {${before%, }}, \"after\": {${after%, }}}" >> "$OUT/ltfx/specmetrics.jsonl"
}

export NO_KEY=unused-dummy-7f3a

for step in $STEPS; do
  case $step in
    S1)
      serve CKPT=NVFP4 DFLASH=1 PREFIX=1 SEQS=32 EXTRA="--per-request-spec-decode-metrics detailed" || continue
      determinism dflash-prefix 1024,4096,32768,131072
      log "accept by channel"
      (cd spec && $PY accept_by_channel.py --url $URL --model-dir ~/models/NVFP4 --n 3 --efforts low,xhigh \
         --label dflash15 --out "$OUT/accept.jsonl") 2>&1 | grep -v -i warn | tail -60
      ltfx dflash 1 dflash 15; ltfx dflash 2 dflash 15 ;;
    S1LTFX)  # S1's LLMTraceFX reps on an S1 server that is already up (phase2b.sh)
      ltfx dflash 1 dflash 15; ltfx dflash 2 dflash 15 ;;
    S2)
      serve CKPT=NVFP4 DFLASH=0 PREFIX=1 SEQS=32 || continue
      determinism nodflash-prefix 1024,4096,32768,131072
      ltfx nodflash 1 none 0; ltfx nodflash 2 none 0 ;;
    S3)
      serve CKPT=NVFP4 DFLASH=0 PREFIX=0 SEQS=32 || continue
      determinism nodflash-noprefix 1024,4096,32768,131072
      log "logprob repeat nvfp4"
      (cd determinism && $PY logprob_repeat.py --url $URL --lengths 2048,2049,4096,32768 --repeats 3 \
         --label nvfp4-kvauto --out "$OUT/logprob_repeat.jsonl") 2>&1 | grep -v -i warn
      log "kld windows + nvfp4"
      (cd kld && { [ -f "$OUT/windows.json" ] || $PY collect_logprobs.py --url $URL --make-windows --windows "$OUT/windows.json"; } \
         && $PY collect_logprobs.py --url $URL --windows "$OUT/windows.json" --label nvfp4-kvauto --out "$OUT/logprobs") \
         2>&1 | grep -v -i warn ;;
    S4)
      serve CKPT=NVFP4 KV=nvfp4_swa_fp8 DFLASH=0 PREFIX=0 SEQS=32 || continue
      (cd kld && $PY collect_logprobs.py --url $URL --windows "$OUT/windows.json" --label nvfp4-kvnvfp4 \
         --out "$OUT/logprobs") 2>&1 | grep -v -i warn
      (cd determinism && $PY logprob_repeat.py --url $URL --lengths 2048,4096,32768 --repeats 3 \
         --label nvfp4-kvnvfp4 --out "$OUT/logprob_repeat.jsonl") 2>&1 | grep -v -i warn ;;
    S5)
      serve CKPT=BF16 DFLASH=0 PREFIX=0 SEQS=16 MAXLEN=65536 || continue
      (cd kld && $PY collect_logprobs.py --url $URL --windows "$OUT/windows.json" --label bf16-kvauto \
         --out "$OUT/logprobs") 2>&1 | grep -v -i warn
      determinism bf16-noprefix 1024,4096,32768 ;;
    S6)
      serve CKPT=NVFP4 DFLASH=1 PREFIX=1 SEQS=32 ;;
  esac
done
log "PHASE2-DONE"
