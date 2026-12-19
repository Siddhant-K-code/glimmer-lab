#!/usr/bin/env python3
"""Does Muse Glimmer 1.5 write its answer in its private reasoning first, then copy it out?

accept_by_channel.py found the DFlash-2 drafter predicting 95 to 99% of some sampled stories at temperature 1.0, which
only makes sense if the answer already sits in the context. For each reply this measures the share of the answer's
word 8-grams (characters for Chinese) that appear verbatim in the reasoning, and the reasoning's length.

  python3 copy_check.py --url http://127.0.0.1:18000 --n 3 --out copy.jsonl
"""
import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from accept_by_channel import PROMPTS  # noqa: E402

KINDS = ["prose_en", "prose_zh", "prose_hi", "code", "json", "math"]


def grams(text, n):
    if re.search(r"[一-鿿]", text):
        toks = [c for c in text if not c.isspace()]
    else:
        toks = re.findall(r"\w+|[^\w\s]", text)
    return [tuple(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1))]


def overlap(answer, reasoning, n=8):
    a = grams(answer, n)
    r = set(grams(reasoning, n))
    return sum(g in r for g in a) / len(a) if a else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--model", default="muse-glimmer-1.5")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--efforts", default="low,xhigh")
    ap.add_argument("--out", default="copy.jsonl")
    a = ap.parse_args()
    with open(a.out, "a") as fh:
        for i in range(a.n):
            for effort in a.efforts.split(","):
                for kind in KINDS:
                    msgs, _ = PROMPTS[kind]
                    body = {"model": a.model, "messages": msgs, "max_tokens": 16000, "temperature": 1.0,
                            "top_p": 0.95, "top_k": 64, "chat_template_kwargs": {"reasoning_effort": effort}}
                    req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions",
                                                 data=json.dumps(body).encode(),
                                                 headers={"content-type": "application/json"})
                    with urllib.request.urlopen(req, timeout=1800) as r:
                        out = json.loads(r.read())
                    m = out["choices"][0]["message"]
                    ans, rsn = m.get("content") or "", m.get("reasoning") or m.get("reasoning_content") or ""
                    rec = {"kind": kind, "effort": effort, "i": i, "answer_chars": len(ans), "reasoning_chars": len(rsn),
                           "overlap8": overlap(ans, rsn), "usage": out.get("usage"), "answer": ans, "reasoning": rsn}
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    print(f"{kind:<9} {effort:<6} i={i} answer={len(ans):>5} reasoning={len(rsn):>6} "
                          f"answer 8-grams in reasoning: {rec['overlap8'] if rec['overlap8'] is None else round(rec['overlap8'], 2)}",
                          flush=True)


if __name__ == "__main__":
    main()
