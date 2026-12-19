#!/usr/bin/env python3
"""Is "Reasoning strength: N." read as a value or as tokens?

Every N above 999 is more than one token in Glimmer's tokenizer (1024 -> "102" "4", 16384 -> "163" "84",
1000000 -> "100" "000" "0"). The probe (box/phase4.sh) sends values that share a leading token with a strength already
measured (100, 1000, 10000, 100000 and 10000000 start with "100"; 163, 1630, 16300 and 163000 with "163") and values
with no such partner (300, 700, 999). For each N: median over problems of (thinking at N) / (thinking at 512 for the
same problem), with a bootstrap interval over problems.

  python3 strength/numbers_summary.py
"""
import collections
import json
import random
import statistics as st
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
TOKENS = {0: ["0"], 8: ["8"], 32: ["32"], 100: ["100"], 128: ["128"], 163: ["163"], 256: ["256"], 300: ["300"],
          512: ["512"], 700: ["700"], 999: ["999"], 1000: ["100", "0"], 1024: ["102", "4"], 1630: ["163", "0"],
          4096: ["409", "6"], 8192: ["819", "2"], 10000: ["100", "00"], 16300: ["163", "00"], 16384: ["163", "84"],
          32768: ["327", "68"], 65536: ["655", "36"], 100000: ["100", "000"], 163000: ["163", "000"],
          1000000: ["100", "000", "0"], 10000000: ["100", "000", "00"]}


def main():
    rows = []
    for name in ("strength", "strength-ext"):
        rows += [json.loads(x) for x in open(RES / "strength" / f"{name}.jsonl")]
    p = RES / "phase2" / "strength-numbers.jsonl"
    rows += [dict(json.loads(x), probe=True) for x in open(p)] if p.exists() else []
    rows = [r for r in rows if r.get("status") == "ok"]
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    acc = collections.defaultdict(list)
    for r in rows:
        by[r["id"]][r["strength"]].append(r["reasoning_tokens"])
        acc[r["strength"]].append(bool(r.get("correct")))
    ids = sorted(by)
    rng = random.Random(0)

    def ratio(n, sample):
        out = [st.median(by[i][n]) / st.median(by[i][512]) for i in sample
               if n in by[i] and 512 in by[i] and st.median(by[i][512]) > 0]
        return st.median(out) if out else None

    out = {}
    for n in sorted({r["strength"] for r in rows}):
        if n == 512 or n not in TOKENS:
            continue
        boots = sorted(x for x in (ratio(n, [rng.choice(ids) for _ in ids]) for _ in range(2000)) if x is not None)
        out[n] = {"tokens": TOKENS[n], "ratio_vs_512": ratio(n, ids),
                  "ci": [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]],
                  "problems": sum(1 for i in ids if n in by[i]), "accuracy": sum(acc[n]) / len(acc[n])}
        print(f"{n:>9}  {'+'.join(TOKENS[n]):<12} thinking vs 512: {out[n]['ratio_vs_512']:.2f} "
              f"[{out[n]['ci'][0]:.2f}, {out[n]['ci'][1]:.2f}]  accuracy {100 * out[n]['accuracy']:.0f}%")
    (RES / "strength-numbers-summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
