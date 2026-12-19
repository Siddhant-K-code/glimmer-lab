#!/usr/bin/env bash
# The whole agent-trace test suite at each task's parent commit, untouched, run the way the agents ran it:
# `python3 -m pytest -q` from the checkout, with the run's venv first on PATH (as run_task.sh sets it up).
# Keeps the output and pytest's own exit code in results/fullsuite-floor/<task>.txt, so a run's claim that "the full
# suite passed" can be checked against failures that were there before it changed anything.
#   agentic/full_suite_floor.sh real-149-hooks-pending-call-ids ...
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/fullsuite-floor
mkdir -p "$out"
venv=${AGENTIC_VENV:-$HOME/.cache/ergo-agentic-venv}
export PATH=$venv/bin:$PATH
# shellcheck source=real_lib.sh
. "$here/real_lib.sh"
for task in "$@"; do
  tmp=$(mktemp -d)
  real_setup "$here/$task" "$tmp"
  start=$(date +%s)
  rc=0
  # SIGHUP back to its default first: under nohup it is ignored in every child, and two test_auto_runner.py subtests
  # that send it to a child then fail (results/fullsuite-floor/sighup-recheck.log). bash cannot undo an ignore it
  # inherited, so python does it before exec'ing pytest.
  (cd "$work" && PATH=$run_venv/bin:$PATH python3 -c 'import os, signal, sys
signal.signal(signal.SIGHUP, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])' python3 -m pytest -q -p no:cacheprovider) >"$out/$task.txt" 2>&1 || rc=$?
  printf '\n# base %s, pytest exit code %s, %s s\n' "$BASE" "$rc" "$(($(date +%s) - start))" >>"$out/$task.txt"
  echo "$task: exit $rc; $(grep -E '^[0-9]+ (passed|failed)|^=+ .*(passed|failed)' "$out/$task.txt" | tail -1)"
  rm -rf "$tmp"
done
