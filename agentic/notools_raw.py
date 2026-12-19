#!/usr/bin/env python3
"""What does Glimmer emit when it gets the #149 task with no tools defined?

cc_replay.py saw 17 of 20 no-tool replies end with an empty message after a short thought ("Explore."). That could be
the model stopping, or the server dropping something it could not parse (a tool call to a tool that does not exist).
This sends the task text alone to /v1/chat/completions with the output token ids returned and special tokens kept, and
prints the decoded output, so the raw stream can be read.

  python3 notools_raw.py --request first-request-149.json --model-dir ~/models/NVFP4 --n 3
"""
import argparse
import json
import urllib.request

from transformers import AutoTokenizer

import cc_replay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--efforts", default="low,xhigh")
    ap.add_argument("--out", default="notools-raw.jsonl")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    task = cc_replay.task_text(json.load(open(a.request)))
    with open(a.out, "a") as fh:
        for effort in a.efforts.split(","):
            for i in range(a.n):
                body = {"model": "muse-glimmer-1.5", "messages": [{"role": "user", "content": task}],
                        "max_tokens": 16000, "temperature": 1.0, "top_p": 0.95, "top_k": 64,
                        "chat_template_kwargs": {"reasoning_effort": effort}, "return_token_ids": True,
                        "skip_special_tokens": False}
                req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                             headers={"content-type": "application/json"})
                with urllib.request.urlopen(req, timeout=1800) as r:
                    out = json.loads(r.read())
                ch = out["choices"][0]
                ids = ch.get("token_ids") or []
                raw = tok.decode(ids, skip_special_tokens=False)
                m = ch.get("message") or {}
                rec = {"effort": effort, "i": i, "finish": ch.get("finish_reason"), "n_tokens": len(ids),
                       "content": m.get("content"), "reasoning": (m.get("reasoning") or "")[:400],
                       "tool_calls": m.get("tool_calls"), "raw_tail": raw[-600:]}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"--- {effort} i={i} finish={rec['finish']} tokens={len(ids)} content={rec['content']!r:.80}")
                print(raw[-600:])


if __name__ == "__main__":
    main()
