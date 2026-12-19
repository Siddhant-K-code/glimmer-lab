#!/usr/bin/env python3
"""Output throughput at fixed concurrency, to price a serving configuration (here: vLLM's batch-invariant mode).

Each request is the same kind of work: a short English writing prompt with a different topic per request (so the
prefix cache cannot reuse outputs), greedy, reasoning effort low, ignore_eos with a fixed number of output tokens, so
every configuration decodes the same number of tokens. Reports aggregate output tokens per second for each
concurrency level, and the median time per request.

  python3 throughput.py --url http://127.0.0.1:18000 --label served --concurrency 1,8,32 --out throughput.jsonl
"""
import argparse
import concurrent.futures as cf
import json
import statistics as st
import time
import urllib.request

TOPICS = ["a lighthouse", "a bakery at night", "a moving town", "a radio for ghosts", "a desert train", "an old map",
          "a snow observatory", "a river ferry", "a clock repairer", "a library cat", "a mountain post office",
          "a tide pool", "a night market", "a beekeeper", "a glass factory", "a lost kite"]


def one(url, i, tokens):
    body = {"model": "muse-glimmer-1.5", "max_tokens": tokens, "min_tokens": tokens, "ignore_eos": True,
            "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [{"role": "user", "content": f"Write a long story about {TOPICS[i % len(TOPICS)]} "
                                                     f"(variant {i})."}]}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.loads(r.read())
    return out["usage"]["completion_tokens"], time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--label", required=True)
    ap.add_argument("--concurrency", default="1,8,32")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=2, help="requests per slot at each concurrency")
    ap.add_argument("--out", default="throughput.jsonl")
    a = ap.parse_args()
    one(a.url, 999, 16)  # warm-up
    with open(a.out, "a") as fh:
        for c in [int(x) for x in a.concurrency.split(",")]:
            n = c * a.rounds
            t0 = time.time()
            with cf.ThreadPoolExecutor(c) as ex:
                res = list(ex.map(lambda i: one(a.url, i, a.tokens), range(n)))
            wall = time.time() - t0
            toks = sum(r[0] for r in res)
            rec = {"label": a.label, "concurrency": c, "requests": n, "tokens": toks, "wall_s": round(wall, 2),
                   "tok_per_s": round(toks / wall, 1), "median_request_s": round(st.median(r[1] for r in res), 2)}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
