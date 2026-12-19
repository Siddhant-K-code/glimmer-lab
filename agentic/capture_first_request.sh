#!/usr/bin/env bash
# Capture the first /v1/messages request Claude Code sends for a task, exactly as run_task.sh starts it (same repo
# setup, prompt, allowed tools and flags), without a model behind it: a one-shot listener saves the body and returns
# an error, and nothing is written to results/. agentic/cc_replay.py replays the saved body with parts removed.
#   agentic/capture_first_request.sh real-149-hooks-pending-call-ids results/replay/first-request-149.json
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
task=$1 dest=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
port=${PORT:-4199}
venv=${AGENTIC_VENV:-$HOME/.cache/ergo-agentic-venv}
export PATH=$venv/bin:$PATH
# shellcheck source=real_lib.sh
. "$here/real_lib.sh"
tmp=$(mktemp -d)
real_setup "$here/$task" "$tmp"
prompt=$(cat "$here/$task/TASK.md")
export PATH=$run_venv/bin:$PATH
tools=(Read Edit Write Glob Grep "Bash(python3:*)" "Bash(python:*)" "Bash(pytest:*)" "Bash(ls:*)" "Bash(cat:*)"
  "Bash(git diff:*)" "Bash(git status:*)" "Bash(git log:*)" "Bash(grep:*)" "Bash(find:*)" "Bash(head:*)")
python3 - "$port" "$dest" <<'EOF' &
import http.server, sys
port, dest = int(sys.argv[1]), sys.argv[2]
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        b = self.rfile.read(int(self.headers.get("content-length", 0)))
        if b'"messages"' in b and b"in a checkout of" in b:
            open(dest, "wb").write(b)
            self.server.done = True
        self.send_response(400); self.send_header("content-type", "application/json"); self.end_headers()
        self.wfile.write(b'{"type":"error","error":{"type":"invalid_request_error","message":"captured"}}')
    def log_message(self, *a): pass
s = http.server.HTTPServer(("127.0.0.1", port), H); s.done = False; s.timeout = 60
while not s.done:
    s.handle_request()
EOF
listener=$!
sleep 1
cd "$work"
ANTHROPIC_BASE_URL=http://127.0.0.1:$port ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL=glimmer-xhigh \
  ANTHROPIC_SMALL_FAST_MODEL=glimmer-xhigh CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
  timeout 60 claude -p "$prompt" --output-format json --allowedTools "${tools[@]}" --max-turns 1 >/dev/null 2>&1 || true
wait "$listener" 2>/dev/null || true
rm -rf "$tmp"
ls -la "$dest"
