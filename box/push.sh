#!/usr/bin/env bash
# Copy what the GPU box runs from this repo to ~/lab on the box, in the layout the box scripts expect, then run
# box/setup.sh there. The box's own outputs came back to different places in this repo (its ~/lab/phase2 is
# results/phase2, ~/lab/ltfx is results/ltfx-box, ~/lab/logs is logs/box-serve), so this stages the inputs first.
#
#   box/push.sh glimmer                 # glimmer: an ssh host alias for the box
#   ssh glimmer 'bash ~/lab/box/setup.sh'
set -euo pipefail
host=${1:?usage: box/push.sh <ssh host>}
cd "$(dirname "$0")/.."
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/box" "$stage/agentic" "$stage/ltfx"
cp box/setup.sh box/serve.sh box/phase*.sh box/muse_glimmer_notes.py "$stage/box/"
cp -R box/vllm-pr75696 "$stage/box/"
for d in determinism kld polling spec strength; do
  rsync -a --exclude __pycache__ "$d" "$stage/"
done
cp agentic/cc_replay.py agentic/notools_raw.py results/replay/first-request-149.json "$stage/agentic/"
cp spec/glimmer-pack.json "$stage/ltfx/"
cp -R results/ltfx-box/matrix-pack "$stage/ltfx/"
COPYFILE_DISABLE=1 tar cf - -C "$stage" . | ssh "$host" 'mkdir -p ~/lab && tar xf - -C ~/lab'
echo "pushed to $host:~/lab; next: ssh $host 'bash ~/lab/box/setup.sh'"
