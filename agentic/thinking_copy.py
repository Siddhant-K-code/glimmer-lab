#!/usr/bin/env python3
"""How much of each thinking block in a Claude Code session is a verbatim copy of what came before it?

For every thinking block in a run's transcript, the share of its word 8-grams that already appear earlier in the
session (the prompt, tool inputs and results, earlier replies and thinking). Writes results/thinking-copy.json.

  python3 agentic/thinking_copy.py [--glob 'results/agentic/glimmer-*/*/transcript.jsonl'] [--label glimmer]
"""
import argparse
import glob
import json
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "spec"))
from copy_check import grams  # noqa: E402


def texts(content):
    if isinstance(content, str):
        yield "text", content
        return
    for b in content or []:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "thinking":
            yield "thinking", b.get("thinking") or ""
        elif t == "text":
            yield "text", b.get("text") or ""
        elif t == "tool_use":
            yield "tool_use", json.dumps(b.get("input"), ensure_ascii=False)
        elif t == "tool_result":
            c = b.get("content")
            yield "tool_result", c if isinstance(c, str) else "\n".join(
                x.get("text", "") for x in c or [] if isinstance(x, dict))


def run(path):
    seen, out = set(), []
    for line in open(path):
        if not line.strip():
            continue
        e = json.loads(line)
        m = e.get("message") or {}
        for kind, txt in texts(m.get("content")):
            g = grams(txt, 8)
            if kind == "thinking" and txt.strip():
                cov = sum(x in seen for x in g) / len(g) if g else 0.0
                out.append({"chars": len(txt), "copied": cov, "copied_chars": cov * len(txt)})
            seen.update(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", help="label=glob", required=True)
    ap.add_argument("--exclude", default=str(HERE / "logs" / "excluded-runs.txt"))
    ap.add_argument("--out", default=str(HERE / "results" / "thinking-copy.json"))
    a = ap.parse_args()
    ex = {x.strip() for x in open(a.exclude)} if Path(a.exclude).exists() else set()
    res = {}
    for spec in a.arm:
        label, pat = spec.split("=", 1)
        blocks, runs = [], 0
        for t in sorted(glob.glob(pat)):
            if Path(t).parent.name in ex:
                continue
            runs += 1
            blocks += run(t)
        tot = sum(b["chars"] for b in blocks)
        cop = sum(b["copied_chars"] for b in blocks)
        big = [b for b in blocks if b["chars"] >= 1000]
        res[label] = {"runs": runs, "blocks": len(blocks), "thinking_chars": tot,
                      "copied_share_of_chars": cop / tot if tot else None,
                      "blocks_1000plus": len(big),
                      "blocks_1000plus_mostly_copied": sum(b["copied"] >= 0.5 for b in big),
                      "chars_in_1000plus_blocks": sum(b["chars"] for b in big) / tot if tot else None,
                      "median_copied_1000plus": st.median([b["copied"] for b in big]) if big else None}
        print(label, {k: round(v, 3) if isinstance(v, float) else v for k, v in res[label].items()})
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
