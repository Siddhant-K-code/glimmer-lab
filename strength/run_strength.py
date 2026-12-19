#!/usr/bin/env python3
"""Muse Glimmer 1.5's reasoning effort is a number in the system prompt. What happens at the other numbers?

The chat template turns reasoning_effort into one line of the system message, "Reasoning strength: N.", with
low=8, medium=32, high=256 and xhigh=512, and leaves the line out when the caller's own system message already says
"reasoning strength:". So a system message of exactly "Reasoning strength: N." renders the same prompt the template
would, for any N. `--check` proves that for the four named efforts, token for token, before anything is sent.

Problems have exact integer answers and are generated from a fixed seed:
  mult    the product of two random d-digit numbers, d = 4..8
  count   how many integers in a range satisfy two digit conditions, brute-forced for the answer

Each (problem, strength, sample) is one chat request at the model card's sampling. The record keeps the reasoning
and answer token counts (the model's own tokenizer), the parsed answer and whether it is right.

  python3 run_strength.py --check --model-dir ~/models/NVFP4
  python3 run_strength.py --url http://127.0.0.1:18000 --model-dir ~/models/NVFP4 \
      --strengths 0,1,8,32,128,256,512,1024,4096,16384 --n 2 --concurrency 24 --out strength.jsonl
"""
import argparse
import concurrent.futures as cf
import json
import random
import re
import time
import urllib.request
from pathlib import Path

NAMED = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
SUFFIX = "\n\nWork it out, then give the final answer on the last line as `ANSWER: <integer>`."


def digit_sum(n):
    return sum(map(int, str(n)))


def problems(seed=20261219):
    rnd = random.Random(seed)
    out = []
    for d in (4, 5, 6, 7, 8):
        for _ in range(3):
            a, b = rnd.randrange(10 ** (d - 1), 10 ** d), rnd.randrange(10 ** (d - 1), 10 ** d)
            out.append({"id": f"mult-{d}d-{a}x{b}", "kind": "mult", "difficulty": d,
                        "prompt": f"What is {a} × {b}? Do not use code." + SUFFIX, "answer": a * b})
    for k in range(10):
        lo = rnd.randrange(1000, 5000)
        hi = lo + rnd.choice([500, 1000, 2000, 4000])
        s = rnd.randrange(10, 25)
        m = rnd.choice([3, 7, 11, 13])
        ans = sum(1 for x in range(lo, hi + 1) if digit_sum(x) == s and x % m == 0)
        out.append({"id": f"count-{lo}-{hi}-s{s}-m{m}", "kind": "count", "difficulty": hi - lo,
                    "prompt": (f"How many integers n with {lo} ≤ n ≤ {hi} have a digit sum of exactly {s} and are "
                               f"divisible by {m}? Do not use code.") + SUFFIX, "answer": ans})
    # AIME 2025 I and II (MathArena/aime_2025 on Hugging Face), when aime25.json sits next to this script. Harder
    # problems, so the thinking budget is not capped by the problem. Published before the model's cutoff.
    aime = Path(__file__).with_name("aime25.json")
    if aime.exists():
        for k, p in enumerate(json.loads(aime.read_text())):
            out.append({"id": p["id"], "kind": "aime", "difficulty": k, "prompt": p["problem"] + SUFFIX,
                        "answer": p["answer"]})
    return out


def messages(prompt, strength):
    msgs = [{"role": "user", "content": prompt}]
    if strength is not None:
        msgs.insert(0, {"role": "system", "content": f"Reasoning strength: {strength}."})
    return msgs


def check(model_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    p = problems()[0]["prompt"]
    for name, n in NAMED.items():
        a = tok.apply_chat_template(messages(p, None), add_generation_prompt=True, tokenize=False,
                                    reasoning_effort=name, current_date="2026-12-19")
        b = tok.apply_chat_template(messages(p, n), add_generation_prompt=True, tokenize=False,
                                    current_date="2026-12-19")
        same = tok(a)["input_ids"] == tok(b)["input_ids"]
        print(f"{name:>6} = strength {n:<4} identical tokens: {same}")
        if not same:
            print("--- template\n" + a + "\n--- system message\n" + b)
            raise SystemExit(1)
    print(tok.apply_chat_template(messages(p, 4096), add_generation_prompt=True, tokenize=False,
                                  current_date="2026-12-19"))


def parse_answer(text):
    m = re.findall(r"ANSWER:\s*\**\s*(-?[\d,\s]+)", text or "")
    if not m:
        return None
    digits = re.sub(r"[^\d-]", "", m[-1])
    return int(digits) if digits not in ("", "-") else None


def call(url, body, timeout):
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--model", default="muse-glimmer-1.5")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--strengths", default="0,1,8,32,128,256,512,1024,4096,16384")
    ap.add_argument("--kinds", default="mult,count")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=49152)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--out", default="strength.jsonl")
    a = ap.parse_args()
    if a.check:
        check(a.model_dir)
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    done = set()
    if Path(a.out).exists():
        for line in open(a.out):
            r = json.loads(line)
            if r.get("status") == "ok":
                done.add((r["id"], r["strength"], r["i"]))
    kinds = set(a.kinds.split(","))
    jobs = [(p, int(s), i) for i in range(a.n) for s in a.strengths.split(",") for p in problems()
            if p["kind"] in kinds and (p["id"], int(s), i) not in done]
    random.Random(7).shuffle(jobs)
    print(f"{len(jobs)} requests ({len(done)} already done)", flush=True)

    def one(job):
        p, s, i = job
        body = {"model": a.model, "messages": messages(p["prompt"], s), "max_tokens": a.max_tokens,
                "temperature": 1.0, "top_p": 0.95, "top_k": 64}
        rec = {"id": p["id"], "kind": p["kind"], "difficulty": p["difficulty"], "strength": s, "i": i,
               "answer": p["answer"]}
        try:
            r, secs = call(a.url, body, a.timeout)
        except Exception as e:  # noqa: BLE001 - recorded, not raised
            return rec | {"status": "error", "error": str(e)[:300]}
        ch = r["choices"][0]
        m = ch["message"]
        reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
        content = m.get("content") or ""
        got = parse_answer(content) if parse_answer(content) is not None else parse_answer(reasoning)
        return rec | {"status": "ok", "secs": round(secs, 1), "finish": ch.get("finish_reason"),
                      "completion_tokens": r.get("usage", {}).get("completion_tokens"),
                      "reasoning_tokens": len(tok(reasoning, add_special_tokens=False)["input_ids"]) if reasoning else 0,
                      "content_tokens": len(tok(content, add_special_tokens=False)["input_ids"]) if content else 0,
                      "got": got, "correct": got == p["answer"], "content_tail": content[-200:],
                      "reasoning_head": reasoning[:300]}

    with open(a.out, "a") as fh, cf.ThreadPoolExecutor(a.concurrency) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for k, fut in enumerate(cf.as_completed(futs), 1):
            rec = fut.result()
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if rec["status"] == "ok":
                print(f"[{k}/{len(jobs)}] {rec['id']:<32} s={rec['strength']:<6} think={rec['reasoning_tokens']:>6} "
                      f"{'OK ' if rec['correct'] else 'BAD'} {rec['secs']}s", flush=True)
            else:
                print(f"[{k}/{len(jobs)}] {rec['id']} s={rec['strength']} ERROR {rec['error'][:120]}", flush=True)


if __name__ == "__main__":
    main()
