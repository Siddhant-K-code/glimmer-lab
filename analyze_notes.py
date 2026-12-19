"""Experiment A2: does it matter that vLLM drops Glimmer's commentary notes?

    uv run --with matplotlib --with numpy python analyze_notes.py [--fonts DIR]

Before each tool call Glimmer writes a one-line note on its commentary channel. With vLLM 0.35 and the #75696 parsers
the note never reaches Claude Code, so it never goes back into the history (REPORT A). box/muse_glimmer_notes.py
returns it as content; the chat template renders it back as `to=commentary`, where the model put it. The arm
glimmer-low-notes reruns the Glimmer low arm (same five issues, three seeds, caps, effort proxy and server
configuration) on a server with that parser.

Reads what analyze_A.py reads. Writes results/notes-summary.json and prints a comparison. Per-request numbers come from
the effort proxy's log (streaming requests only, the ones that carry the session); fix tests are split per test from
each run's pytest.txt against the parent commit's (results/floor-pytest/).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import statistics as st

import numpy as np

import analyze_A as A

ARMS = {"glimmer-low": "stock parser (notes dropped)", "glimmer-low-notes": "notes returned"}
FAIL_RE = re.compile(r"^(?:FAILED|ERROR) (\S+?)(?: - .*)?$", re.M)


def boot_mean(xs, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.asarray([x for x in xs if x is not None], float)
    bs = rng.choice(xs, (n, len(xs))).mean(1)
    return float(xs.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def boot_diff(a, b, n=10000, seed=1):
    rng = np.random.default_rng(seed)
    a = np.asarray([x for x in a if x is not None], float)
    b = np.asarray([x for x in b if x is not None], float)
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return float(a.mean() - b.mean()), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def failing(path):
    return set(FAIL_RE.findall(path.read_text())) if path.exists() else None


def requests_by_run():
    by = collections.defaultdict(list)
    for q in A.load_jsonl(A.RES / "proxy.jsonl"):
        if q.get("status") == 200 and q.get("stream"):
            by[q.get("run")].append(q)
    return by


def per_request(reqs):
    tool_reqs = [q for q in reqs if q.get("tools")]
    names = collections.Counter(t["name"] for q in reqs for t in q.get("tools") or [])
    total = sum(names.values()) or 1
    bash = [t for q in reqs for t in q.get("tools") or [] if t["name"] == "Bash"]
    return {
        "requests": len(reqs),
        "thinking_chars": [q.get("thinking_chars") or 0 for q in reqs],
        "text_chars_tool": [q.get("text_chars") or 0 for q in tool_reqs],
        "out_tok": [(q.get("usage") or {}).get("output_tokens", 0) for q in reqs],
        "tool_reqs": len(tool_reqs),
        "tool_reqs_with_note": sum(bool(q.get("text_chars")) for q in tool_reqs),
        "calls": total if names else 0,
        "calls_per_req": [len(q.get("tools") or []) for q in tool_reqs],
        "tool_share": {k: v / total for k, v in names.items()},
        "pytest_calls": sum("pytest" in (t.get("input") or "") for t in bash),
        "notes": [q.get("text_head") or "" for q in tool_reqs if q.get("text_chars")],
    }


def med(xs):
    xs = list(xs)
    return st.median(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts")
    ap.parse_args()
    runs = [r for r in A.load_glimmer(include_notes=True) if r["label"] in ARMS]
    by_run = requests_by_run()
    floor = {t: failing(A.RES / "floor-pytest" / f"{t}.txt") for t in A.TASKS}

    out = {"arms": {}, "per_task": {}, "per_test": {}, "notes_examples": {}}
    for label in ARMS:
        rs = [r for r in runs if r["label"] == label]
        pr = [per_request(by_run.get(f"{label}/{r['run']}", [])) for r in rs]
        allq = lambda k: [x for p in pr for x in p[k]]
        shares = collections.Counter()
        for p in pr:
            for k, v in p["tool_share"].items():
                shares[k] += v * p["calls"]
        ncalls = sum(p["calls"] for p in pr) or 1
        rec, ci = boot_mean([r["recovered"] for r in rs])
        out["arms"][label] = {
            "what": ARMS[label], "runs": len(rs), "recovered": rec, "recovered_ci": ci,
            "strict_passes": sum(bool(r.get("pass")) for r in rs),
            "median_turns": med(r.get("turns") for r in rs if r.get("turns") is not None),
            "median_requests": med(p["requests"] for p in pr),
            "median_in_tok": med(r.get("in_tok") for r in rs if r.get("in_tok")),
            "median_wall_s": med(r.get("wall_s") for r in rs),
            "median_model_s": med(r.get("model_secs") for r in rs if r.get("model_secs")),
            "timeouts": sum(bool(r.get("timed_out")) for r in rs),
            "thinking_chars_per_request_median": med(allq("thinking_chars")),
            "thinking_chars_per_request_p90": float(np.percentile(allq("thinking_chars"), 90)) if allq("thinking_chars") else None,
            "requests_without_thinking": (sum(x == 0 for x in allq("thinking_chars")) / len(allq("thinking_chars"))
                                          if allq("thinking_chars") else None),
            "thinking_chars_per_run_median": med(sum(p["thinking_chars"]) for p in pr),
            "out_tok_per_request_median": med(allq("out_tok")),
            "tool_requests_with_note": (sum(p["tool_reqs_with_note"] for p in pr) / (sum(p["tool_reqs"] for p in pr) or 1)),
            "note_chars_median": med(x for x in allq("text_chars_tool") if x),
            "calls_per_tool_request_mean": float(np.mean(allq("calls_per_req"))) if allq("calls_per_req") else None,
            "tool_share": {k: v / ncalls for k, v in shares.most_common()},
            "pytest_calls_per_run_median": med(p["pytest_calls"] for p in pr),
            "bg_checks": sum(r.get("bg_checks") or 0 for r in rs),
            "bg_tasks": sum(r.get("bg_tasks") or 0 for r in rs),
        }
        out["notes_examples"][label] = {r["run"]: p["notes"][:6] for r, p in zip(rs, pr) if p["notes"]}
        for t in A.TASKS:
            ts = [r for r in rs if r["task"] == t]
            out["per_task"].setdefault(A.SHORT[t], {})[label] = {
                "runs": len(ts), "recovered": A.mean([r["recovered"] for r in ts]),
                "values": [r["recovered"] for r in ts], "median_turns": med(r.get("turns") for r in ts if r.get("turns"))}
            if not floor[t]:
                continue
            for r in ts:
                f = failing(A.RES / "agentic" / label / r["run"] / "pytest.txt")
                if f is None:
                    continue
                for test in sorted(floor[t]):
                    d = out["per_test"].setdefault(f"{A.SHORT[t]} {test}", {}).setdefault(label, [0, 0])
                    d[0] += test not in f
                    d[1] += 1

    a, b = out["arms"]["glimmer-low-notes"], out["arms"]["glimmer-low"]
    if a["runs"] and b["runs"]:
        notes_rs = [r["recovered"] for r in runs if r["label"] == "glimmer-low-notes"]
        base_rs = [r["recovered"] for r in runs if r["label"] == "glimmer-low"]
        out["difference_recovered"] = dict(zip(("mean", "ci"), boot_diff(notes_rs, base_rs)))
        pt = out["per_test"]
        out["per_test_summary"] = {
            "tests": len(pt),
            "fixed_by_all_both": sum(all(v[0] == v[1] for v in d.values()) and len(d) == 2 for d in pt.values()),
            "fixed_by_none_both": sum(all(v[0] == 0 for v in d.values()) and len(d) == 2 for d in pt.values()),
            "differ_by_2_or_more": [k for k, d in pt.items() if len(d) == 2 and
                                    abs(d["glimmer-low-notes"][0] - d["glimmer-low"][0]) >= 2],
        }
    (A.RES / "notes-summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    keys = ["runs", "recovered", "recovered_ci", "strict_passes", "median_turns", "median_requests", "median_in_tok",
            "median_wall_s", "median_model_s", "timeouts", "thinking_chars_per_request_median",
            "thinking_chars_per_request_p90", "requests_without_thinking", "thinking_chars_per_run_median",
            "out_tok_per_request_median", "tool_requests_with_note", "note_chars_median", "calls_per_tool_request_mean",
            "pytest_calls_per_run_median", "bg_tasks", "bg_checks"]
    fmt = lambda v: (f"{v:.3f}" if isinstance(v, float) else
                     "[" + ", ".join(f"{x:.2f}" for x in v) + "]" if isinstance(v, list) else str(v))
    print(f"{'':36}" + "".join(f"{l:>24}" for l in ARMS))
    for k in keys:
        print(f"{k:36}" + "".join(f"{fmt(out['arms'][l][k]):>24}" for l in ARMS))
    for l in ARMS:
        print(l, "tool share", {k: round(v, 2) for k, v in list(out["arms"][l]["tool_share"].items())[:6]})
    if "difference_recovered" in out:
        print("difference in recovered (notes - stock):", out["difference_recovered"])
        print("per test:", out["per_test_summary"])
    for t, d in out["per_task"].items():
        print(t, {l: (round(v["recovered"], 2) if v["recovered"] is not None else None, v["median_turns"])
                  for l, v in d.items()})


if __name__ == "__main__":
    main()
