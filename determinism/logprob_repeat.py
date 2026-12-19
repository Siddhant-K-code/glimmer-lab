#!/usr/bin/env python3
"""Score the same token window R times and find the first position where the prompt logprobs differ.

For Qwen4 the answer was position 2,052, where its sparse-attention indexer first had to drop a block. Muse Glimmer
1.5 has no indexer and no experts, but 39 of its 52 layers use a 2,048-token sliding window, so position 2,048 is
where those layers start forgetting. Run with prefix caching off, one request at a time, so every run computes the
whole window from scratch.

  python3 logprob_repeat.py --url http://127.0.0.1:18000 --lengths 2048,4096,32768 --repeats 3 --label nvfp4 \
      --out logprob_repeat.jsonl
"""
import argparse
import json
import os

import numpy as np

import hay


def score(url, model, ids):
    r = hay.post(url, "/v1/completions", {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0,
                                          "prompt_logprobs": 1}, timeout=3600)
    plp = r["choices"][0]["prompt_logprobs"]
    actual = np.full(len(ids), np.nan, np.float64)
    top = np.full(len(ids), -1, np.int64)
    for i, entry in enumerate(plp):
        if not entry:
            continue
        for t, v in entry.items():
            if int(t) == ids[i]:
                actual[i] = v["logprob"]
            if (v.get("rank") or 0) == 1:
                top[i] = int(t)
    return actual, top


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--model", default="muse-glimmer-1.5")
    ap.add_argument("--lengths", default="2048,4096,32768")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cache", default="wiki_corpus.txt")
    ap.add_argument("--label", default="default")
    ap.add_argument("--out", default="logprob_repeat.jsonl")
    a = ap.parse_args()
    text = hay.corpus(a.cache)
    all_ids = hay.tokenize(a.url, a.model, text[: 40000 * 6])
    with open(a.out, "a") as fh:
        for n in (int(x) for x in a.lengths.split(",")):
            ids = all_ids[:n]
            runs = [score(a.url, a.model, ids) for _ in range(a.repeats)]
            base, base_top = runs[0]
            for k, (act, top) in enumerate(runs[1:], 2):
                ok = ~np.isnan(base) & ~np.isnan(act)
                same = (base == act) & ok
                diff = np.where(ok & ~same)[0]
                rec = {"label": a.label, "length": n, "run": k, "positions": int(ok.sum()),
                       "bit_identical": int(same.sum()), "share_identical": float(same.sum() / max(ok.sum(), 1)),
                       "first_diff": int(diff[0]) if len(diff) else None,
                       "top1_changes": int(((base_top != top) & ok).sum()),
                       "max_abs_diff": float(np.nanmax(np.abs(base - act))) if ok.any() else None}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(f"{a.label:<14} len={n:<6} run1 vs run{k}: identical {rec['bit_identical']}/{rec['positions']} "
                      f"first_diff={rec['first_diff']} top1_changes={rec['top1_changes']} "
                      f"max|d|={rec['max_abs_diff']}", flush=True)
            np.save(os.path.join(os.path.dirname(a.out) or ".", f"lp-{a.label}-{n}.npy"),
                    np.stack([r[0] for r in runs]))


if __name__ == "__main__":
    main()
