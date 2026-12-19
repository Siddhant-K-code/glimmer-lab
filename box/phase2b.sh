#!/usr/bin/env bash
# Resume phase 2 on the still-running S1 server after fixing accept_by_channel.py's metric field names:
# acceptance by channel, the two LLMTraceFX DFlash-on reps, then S2..S6 from phase2.sh.
set -uo pipefail
OUT=~/lab/phase2
PY=~/vllm-env/bin/python
URL=http://127.0.0.1:18000
cd ~/lab || exit 1
echo "[$(date -u +%H:%M:%S)] accept by channel (fixed parser)"
mv "$OUT/accept.jsonl" "$OUT/accept-broken-parser.jsonl" 2>/dev/null
(cd spec && $PY accept_by_channel.py --url $URL --model-dir ~/models/NVFP4 --n 3 --efforts low,xhigh \
   --label dflash15 --out "$OUT/accept.jsonl") 2>&1 | grep -v -i warn | tail -60
STEPS="S1LTFX S2 S3 S4 S5 S6" ~/lab/box/phase2.sh
