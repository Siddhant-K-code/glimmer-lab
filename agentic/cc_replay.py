#!/usr/bin/env python3
"""Is it Claude Code that makes Muse Glimmer 1.5 think so little?

In experiment A the median request carried 34 (low) to 45 (xhigh) characters of thinking, against roughly 1,800
thinking tokens for a multiplication at xhigh. This replays the first request Claude Code sent for issue #149
(agentic/capture_first_request.sh) straight to vLLM's /v1/messages, the way effort_proxy.py forwards it (served model
name, chat_template_kwargs.reasoning_effort, Claude Code's thinking and output_config removed, model-card sampling),
with parts taken away:

  full         as Claude Code sent it: system prompt, a system-role message, 14 tools, the user turn with reminders
  no_tools     without the tool definitions
  no_system    without the system prompt and the system-role message
  task_only    the task text alone as the only user message, no system prompt, no tools
  task_tools   the task text alone, with the tools

For each reply: thinking characters, answer characters, and the first thing it does (a tool call or text).

  python3 cc_replay.py --request first-request-149.json --url http://127.0.0.1:18000 --n 5 --out replay.jsonl
"""
import argparse
import copy
import json
import re
import time
import urllib.request

VARIANTS = ["full", "no_tools", "no_system", "task_only", "task_tools"]


def task_text(body):
    for m in body["messages"]:
        if m["role"] != "user":
            continue
        blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        for b in blocks:
            if b.get("type") == "text" and "in a checkout of" in b.get("text", ""):
                return b["text"]
    raise SystemExit("task text not found")


def variant(body, name, effort):
    b = copy.deepcopy(body)
    for k in ("thinking", "output_config", "context_management", "metadata"):
        b.pop(k, None)
    b.update(model="muse-glimmer-1.5", stream=False, max_tokens=16000, temperature=1.0, top_p=0.95, top_k=64,
             chat_template_kwargs={"reasoning_effort": effort})
    if name in ("no_tools", "task_only"):
        b.pop("tools", None)
    if name in ("no_system", "task_only", "task_tools"):
        b.pop("system", None)
        b["messages"] = [m for m in b["messages"] if m["role"] != "system"]
    if name in ("task_only", "task_tools"):
        b["messages"] = [{"role": "user", "content": task_text(body)}]
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--request", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--efforts", default="low,xhigh")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out", default="replay.jsonl")
    a = ap.parse_args()
    body = json.load(open(a.request))
    with open(a.out, "a") as fh:
        for i in range(a.n):
            for effort in a.efforts.split(","):
                for name in a.variants.split(","):
                    b = variant(body, name, effort)
                    req = urllib.request.Request(a.url.rstrip("/") + "/v1/messages", data=json.dumps(b).encode(),
                                                 headers={"content-type": "application/json",
                                                          "anthropic-version": "2023-06-01", "x-api-key": "local"})
                    t0 = time.time()
                    try:
                        with urllib.request.urlopen(req, timeout=1800) as r:
                            out = json.loads(r.read())
                        err = None
                    except Exception as e:  # noqa: BLE001
                        out, err = {}, repr(e)[:300]
                    blocks = out.get("content") or []
                    thinking = "".join(x.get("thinking") or "" for x in blocks if x.get("type") == "thinking")
                    text = "".join(x.get("text") or "" for x in blocks if x.get("type") == "text")
                    tools = [x.get("name") for x in blocks if x.get("type") == "tool_use"]
                    rec = {"variant": name, "effort": effort, "i": i, "thinking_chars": len(thinking),
                           "text_chars": len(text), "tools": tools, "stop": out.get("stop_reason"),
                           "usage": out.get("usage"), "secs": round(time.time() - t0, 1), "error": err,
                           "thinking": thinking[:4000], "text": text[:1000],
                           "input_chars": len(json.dumps(b))}
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    print(f"{name:<11} {effort:<6} i={i} thinking={len(thinking):>6} text={len(text):>5} "
                          f"tools={tools} {err or ''} | {re.sub(chr(10), ' ', thinking[:90])!r}", flush=True)


if __name__ == "__main__":
    main()
