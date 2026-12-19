#!/usr/bin/env python3
"""Summarise experiment B: yield rate by effort, history reasoning and earlier polls; how often the new reasoning
copies the hard-coded sentence from the history (an echo), and what the model does after an echo."""
import collections
import json
import sys

PHRASE = "I should wait for the task notification instead of polling"


def main(path="results/polling/polling.jsonl", nudge="results/polling/nudge.jsonl"):
    rs = [json.loads(line) for line in open(path)]
    tab = collections.defaultdict(collections.Counter)
    for r in rs:
        k = (r["effort"], "with" if r["reasoning"] else "none", r["polls"])
        c = tab[k]
        c[r["cls"]] += 1
        c["n"] += 1
        if r["reasoning"] and PHRASE in (r.get("thinking") or ""):
            c["echo"] += 1
            c["echo_poll"] += r["cls"] in ("poll", "bg_check")
    print("yield/n by earlier polls (eN = replies whose reasoning copies the history sentence)")
    for eff in ("low", "high", "xhigh"):
        print("== effort", eff)
        for rsn in ("with", "none"):
            row = []
            for p in (0, 1, 2, 5, 10, 25, 50, 100):
                c = tab[(eff, rsn, p)]
                row.append(f"{p}:{c['yield']}/{c['n']}" + (f"(e{c['echo']})" if rsn == "with" else ""))
            print(f"  {rsn:<5}", " ".join(row))
    with_r = [c for k, c in tab.items() if k[1] == "with"]
    e = sum(c["echo"] for c in with_r)
    ep = sum(c["echo_poll"] for c in with_r)
    w = sum(c["n"] for c in with_r)
    wp = sum(c["n"] for k, c in tab.items() if k[1] == "with" and k[2] > 0)
    print(f"echo replies: {e} of {w} with-reasoning replies ({wp} with at least one earlier poll); "
          f"polled after an echo: {ep} ({ep / max(e, 1):.0%})")
    errs = sum(c["error"] for c in tab.values())
    print("errors:", errs)
    ys = collections.Counter()
    for r in rs:
        ys[(r["reasoning"], r["polls"] >= 10)] += r["cls"] == "yield"
    nr = [json.loads(line) for line in open(nudge)]
    nt = collections.defaultdict(collections.Counter)
    for r in nr:
        k = (r["nudge"], r["effort"], "with" if r["reasoning"] else "none", r["polls"])
        nt[k][r["cls"]] += 1
        nt[k]["n"] += 1
    print("nudge: yield/n")
    for k in sorted(nt):
        print("  ", k, f"{nt[k]['yield']}/{nt[k]['n']}")
    tot = collections.Counter()
    for k, c in nt.items():
        tot[k[0]] += c["yield"]
        tot[k[0] + "_n"] += c["n"]
    base = collections.Counter()
    for k, c in tab.items():
        if k[0] in ("high", "xhigh") and k[2] in (10, 50):
            base["y"] += c["yield"]
            base["n"] += c["n"]
    print(f"same cells without a nudge: {base['y']}/{base['n']}; user nudge {tot['user']}/{tot['user_n']}; "
          f"system nudge {tot['system']}/{tot['system_n']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
