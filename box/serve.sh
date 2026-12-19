#!/usr/bin/env bash
# Serve Muse Glimmer 1.5 on the GPU box with vLLM: the PyPI release, with vllm/model_executor/models/muse_glimmer.py
# replaced by the one from vllm-project/vllm#75696 (Meta's draft 1.5 changes, commit 9a768a06), on one RTX PRO 6000.
#
#   CKPT=NVFP4 KV=auto DFLASH=1 MAXLEN=262144 SEQS=16 PREFIX=1 EXTRA="..." ~/lab/box/serve.sh
#
# CKPT     a directory under ~/models: NVFP4 (Meta's ModelOpt checkpoint) or BF16
# KV       --kv-cache-dtype: auto (BF16) or nvfp4_swa_fp8 (Meta's 4-bit recipe: NVFP4 global, FP8 sliding window)
# DFLASH   1 serves the DFlash-2 drafter from ~/models/<CKPT>-assistant with 15 draft tokens, as Meta's guide does
# PREFIX   1 enables prefix caching, 0 disables it
# TOOL_PARSER  --tool-call-parser (default muse_glimmer); muse_glimmer_notes loads
#          box/muse_glimmer_notes.py, which returns Glimmer's commentary-channel notes as content instead of dropping them
# The server listens on 127.0.0.1:$PORT; the laptop reaches it through an SSH tunnel.
set -euo pipefail
CKPT=${CKPT:-NVFP4}
KV=${KV:-auto}
DFLASH=${DFLASH:-1}
DRAFT_N=${DRAFT_N:-15}
MAXLEN=${MAXLEN:-262144}
SEQS=${SEQS:-16}
PREFIX=${PREFIX:-1}
PORT=${PORT:-18000}
EXTRA=${EXTRA:-}
TOOL_PARSER=${TOOL_PARSER:-muse_glimmer}
TAG=${TAG:-$CKPT-kv$KV-dflash$DFLASH-prefix$PREFIX${TOOL_PARSER#muse_glimmer}}
# shellcheck disable=SC1090
. ~/vllm-env/bin/activate
# vLLM 0.35.0's wheels are built with CUDA 13.2; the box's driver (580) speaks CUDA 13.0, so kernels that ship only
# PTX for sm_120 (Marlin NVFP4, FlashAttention 2) fail with cudaErrorUnsupportedPtxVersion. NVIDIA's forward
# compatibility library (apt: cuda-compat-13-2, 595.112.13) supports this card and fixes it without a reboot.
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
mkdir -p ~/lab/logs
pkill -f "vllm serve" 2>/dev/null || true
while pgrep -f "vllm serve" >/dev/null; do sleep 1; done
args=(--served-model-name muse-glimmer-1.5 --host 127.0.0.1 --port "$PORT"
  --max-model-len "$MAXLEN" --max-num-seqs "$SEQS" --kv-cache-dtype "$KV" --generation-config auto
  --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" --reasoning-parser muse_glimmer
  --language-model-only)
if [ "$TOOL_PARSER" = muse_glimmer_notes ]; then
  args+=(--tool-parser-plugin "$HOME/lab/box/muse_glimmer_notes.py")
fi
if [ "$PREFIX" = 1 ]; then args+=(--enable-prefix-caching); else args+=(--no-enable-prefix-caching); fi
if [ "$DFLASH" = 1 ]; then
  args+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$HOME/models/$CKPT-assistant\",\"num_speculative_tokens\":$DRAFT_N}")
fi
log=~/lab/logs/serve-$TAG-$(date +%H%M%S).log
# shellcheck disable=SC2086
nohup vllm serve "$HOME/models/$CKPT" "${args[@]}" $EXTRA >"$log" 2>&1 &
echo "started $TAG; log $log"
for _ in $(seq 600); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then echo "READY $TAG"; exit 0; fi
  if ! pgrep -f "vllm serve" >/dev/null; then echo "DIED"; tail -40 "$log"; exit 1; fi
  sleep 2
done
echo "TIMEOUT"; tail -40 "$log"; exit 1
