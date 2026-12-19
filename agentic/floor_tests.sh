#!/usr/bin/env bash
# Like noop_floor.sh, but keeps each task's pytest output (results/floor-pytest/<task>.txt), so a run's failing hidden
# tests can be split into ones that already failed on the parent commit and ones the run broke.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/floor-pytest
mkdir -p "$out"
venv=${AGENTIC_VENV:-$HOME/.cache/ergo-agentic-venv}
export PATH=$venv/bin:$PATH
# shellcheck source=real_lib.sh
. "$here/real_lib.sh"
for task in "$@"; do
  tmp=$(mktemp -d)
  real_setup "$here/$task" "$tmp"
  real_grade "$here/$task" "$tmp/pytest.txt" || true
  cp "$tmp/pytest.txt" "$out/$task.txt"
  echo "$task: $tests_passed passed, $tests_failed failed"
  rm -rf "$tmp"
done
