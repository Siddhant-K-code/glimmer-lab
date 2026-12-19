#!/usr/bin/env python3
"""Does Muse Glimmer 1.5 hit a requested length, and what does it spend to do it?

copy_check.py found xhigh numbering every word of a draft story in its private reasoning ("For(1) thirty-one(2)
years,(3) ...") and returning exactly 250 words, three times out of three, where low returned 250 to 275. This asks
for stories of set lengths at each reasoning effort and records the length returned, the reasoning spent, and whether
the reasoning counted words one by one.

  python3 length_check.py --url http://127.0.0.1:18000 --n 4 --out length.jsonl
"""
import argparse
import concurrent.futures as cf
import json
import re
import time
import urllib.request

TOPICS = ["a lighthouse keeper who finds a message in a bottle", "a night-shift baker who hears the ovens talking",
          "a cartographer who maps a town that keeps moving", "a girl who repairs radios for ghosts"]
TOPICS_HI = ["एक प्रकाशस्तंभ का रखवाला जिसे बोतल में बंद संदेश मिलता है", "एक रात की पाली का नानबाई जिसे भट्टियाँ बोलती सुनाई देती हैं",
             "एक नक्शानवीस जो ऐसे शहर का नक्शा बनाता है जो खिसकता रहता है", "एक लड़की जो भूतों के लिए रेडियो ठीक करती है"]
TASKS = [  # (key, unit, target, prompt template)
    ("en-100", "words", 100, "Write a 100-word story about {t}."),
    ("en-250", "words", 250, "Write a 250-word story about {t}."),
    ("en-500", "words", 500, "Write a 500-word story about {t}."),
    ("hi-200", "words", 200, "हिंदी में 200 शब्दों की एक कहानी लिखिए: {t}।"),
    ("sentence-17", "words", 17, "Write one sentence of exactly 17 words about {t}."),
    ("list-37", "lines", 37, "List exactly 37 different animals, one per line, with nothing else in your reply."),
]


def count(text, unit, lexical=False):
    """Whitespace-separated words (what wc -w reports, and how Glimmer counts in its reasoning: it counts a standalone
    dash as a word), leaving out a first line that is a title. lexical=True counts only tokens with a letter or digit."""
    lines = [ln for ln in text.strip().split("\n") if ln.strip()]
    if unit == "lines":
        return len(lines)
    if lines and (lines[0].lstrip().startswith("#") or re.fullmatch(r"\s*\*\*[^*]+\*\*\s*", lines[0])):
        lines = lines[1:]
    words = "\n".join(lines).split()
    return len([w for w in words if re.search(r"\w", w)]) if lexical else len(words)


def one(url, model, key, unit, target, prompt, effort, i):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 32000,
            "temperature": 1.0, "top_p": 0.95, "top_k": 64, "chat_template_kwargs": {"reasoning_effort": effort}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    m = out["choices"][0]["message"]
    ans, rsn = m.get("content") or "", m.get("reasoning") or m.get("reasoning_content") or ""
    n = count(ans, unit)
    return {"task": key, "unit": unit, "target": target, "effort": effort, "i": i, "count": n,
            "count_lexical": count(ans, unit, lexical=True),
            "off_by": n - target, "exact": n == target, "within_5pct": abs(n - target) <= 0.05 * target,
            "reasoning_chars": len(rsn), "answer_chars": len(ans),
            "numbered_words": len(re.findall(r"\(\d+\)", rsn)) + len(re.findall(r"(?m)^\s*\d+[.):]?\s+\S+\s*$", rsn)),
            "completion_tokens": (out.get("usage") or {}).get("completion_tokens"),
            "finish": out["choices"][0].get("finish_reason"), "secs": round(time.time() - t0, 1),
            "prompt": prompt, "answer": ans, "reasoning": rsn}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--model", default="muse-glimmer-1.5")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--efforts", default="low,medium,high,xhigh")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default="length.jsonl")
    a = ap.parse_args()
    jobs = []
    for i in range(a.n):
        for key, unit, target, tpl in TASKS:
            t = (TOPICS_HI if key.startswith("hi") else TOPICS)[i % len(TOPICS)]
            for effort in a.efforts.split(","):
                jobs.append((key, unit, target, tpl.format(t=t), effort, i))
    with open(a.out, "a") as fh, cf.ThreadPoolExecutor(a.concurrency) as ex:
        futs = {ex.submit(one, a.url, a.model, *j): j for j in jobs}
        for f in cf.as_completed(futs):
            try:
                rec = f.result()
            except Exception as e:  # noqa: BLE001
                j = futs[f]
                rec = {"task": j[0], "target": j[2], "effort": j[4], "i": j[5], "error": repr(e)[:300]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if "error" in rec:
                print(rec, flush=True)
            else:
                print(f"{rec['task']:<7}{rec['effort']:<7}i={rec['i']} count={rec['count']:>4} off={rec['off_by']:>+4} "
                      f"reasoning={rec['reasoning_chars']:>6} numbered={rec['numbered_words']:>4} {rec['secs']}s",
                      flush=True)


if __name__ == "__main__":
    main()
