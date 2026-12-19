#!/usr/bin/env python3
"""Can Muse Glimmer 1.5 count the articles in a 131,072-token stack it was asked to summarise?

The stack is hay.corpus: Wikipedia articles joined by blank lines, no titles, cut to the first N tokens. With
Glimmer's tokenizer, 131,072 tokens hold 7 whole articles (History of the United Kingdom, Roman Empire, Moon, History
of India, Chemistry, Byzantine Empire, History of China) and 58% of an eighth (Industrial Revolution). For Qwen4 the
same cut held 7 and a fifth, and its greedy summaries said five or six.

  summary  Qwen4's prompt, "Summarise the document above in about 150 words.", temperature 0, effort low, 5 runs
  count    "How many separate articles ... COUNT: N", model-card sampling, efforts low and xhigh, 5 runs each

  python3 count_articles.py --url http://127.0.0.1:18000 --out count.jsonl
"""
import argparse
import json
import re
import time

import hay

TOPICS = ["United Kingdom", "Roman Empire", "Moon", "India", "Chemistry", "Byzantine", "China", "Industrial Revolution"]
COUNT_Q = ("\n\nThe document above is several Wikipedia articles joined together, without their titles. How many "
           "separate articles does it contain, counting a cut-off article at the end as one? Name the topic of each "
           "in order, then end with a line of the form COUNT: N.")


def ask(url, model, text, effort, temperature, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "chat_template_kwargs": {"reasoning_effort": effort}}
    if temperature == 0:
        body["temperature"] = 0
    else:
        body.update(temperature=1.0, top_p=0.95, top_k=64)
    t0 = time.time()
    r = hay.post(url, "/v1/chat/completions", body, timeout=3600)
    msg = r["choices"][0]["message"]
    return {"answer": msg.get("content") or "", "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
            "usage": r.get("usage"), "finish": r["choices"][0].get("finish_reason"), "secs": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--model", default="muse-glimmer-1.5")
    ap.add_argument("--tokens", type=int, default=131072)
    ap.add_argument("--cache", default="wiki_corpus.txt")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", default="count.jsonl")
    a = ap.parse_args()
    stack = hay.haystack(a.url, a.model, a.cache, a.tokens)
    jobs = [("summary", "low", 0, stack + "\n\nSummarise the document above in about 150 words.", 4000)]
    jobs += [("count", e, 1, stack + COUNT_Q, 32000) for e in ("low", "xhigh")]
    with open(a.out, "a") as fh:
        for kind, effort, temp, text, mt in jobs:
            for i in range(a.n):
                r = ask(a.url, a.model, text, effort, temp, mt)
                m = re.findall(r"COUNT:\s*(\d+)", r["answer"])
                r.update(kind=kind, effort=effort, temperature=temp, i=i, tokens=a.tokens,
                         count=int(m[-1]) if m else None,
                         topics_named=[t for t in TOPICS if t.lower() in r["answer"].lower()])
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                print(f"{kind:<8} {effort:<6} i={i} count={r['count']} named={len(r['topics_named'])}/8 "
                      f"{r['secs']}s | {r['answer'][:150]!r}", flush=True)


if __name__ == "__main__":
    main()
