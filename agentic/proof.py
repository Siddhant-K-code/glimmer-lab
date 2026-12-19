#!/usr/bin/env python3
"""What did each agent session prove before it said it was done, and was it right?

Reads every run imported by agentic/import_all.py (results/imported/: Glimmer, Qwen4 and Sonnet transcripts, each
imported with `agent-strace import`) and its grade (the fix's own tests, copied in after the run). For each run:

- code edits: Edit, Write, MultiEdit and NotebookEdit calls, plus Bash commands that write files (redirects into a
  path, sed -i, write_text, heredocs into cat);
- test runs: Bash commands that run pytest, and what the last one printed (passed, failed, error counts);
- whether the last test run came after the last edit to a non-test source file (the session's own evidence covers
  its final code) and whether that run was green;
- the hidden grade: fix tests recovered and strict pass.

Also runs `agent-strace lint --all --format json` on each arm's sessions and counts the findings by rule.

    uv run --with numpy --with matplotlib python agentic/proof.py   # writes results/proof.jsonl, proof-summary.json
"""
import collections
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
WRITE_RX = re.compile(r"(?:^|[^2&])>>?\s*[\w./~-]+\.(?:py|toml|md|json|cfg|txt)\b|sed\s+-i|write_text\(|"
                      r"open\([^)]*['\"][wa]['\"]|cat\s*>>?|tee\s")
TEST_RX = re.compile(r"\bpytest\b|unittest")
SUMMARY_RX = re.compile(r"(\d+) (passed|failed|errors?|error)")

sys.path.insert(0, str(HERE))


def events(trace_dir: Path):
    out = []
    for f in sorted(trace_dir.glob("*/events.ndjson")):
        for line in f.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    out.sort(key=lambda e: e.get("timestamp") or 0)
    return out


def is_test_file(path: str) -> bool:
    p = path.rsplit("/", 1)[-1]
    return "/tests/" in path or p.startswith("test_") or p.endswith("_test.py") or p == "conftest.py"


def analyse(evs):
    pending = {}
    edits, src_edits, tests = [], [], []
    for i, e in enumerate(evs):
        d = e.get("data") or {}
        t = e.get("event_type")
        if t == "tool_call":
            name = d.get("tool_name") or d.get("name") or ""
            args = d.get("arguments") or d.get("tool_input") or {}
            if not isinstance(args, dict):
                args = {}
            key = d.get("tool_use_id") or d.get("call_id") or e.get("event_id")
            pending[key] = (i, name, args)
            if name in EDIT_TOOLS:
                path = args.get("file_path") or args.get("notebook_path") or ""
                edits.append(i)
                if path.endswith(".py") and not is_test_file(path):
                    src_edits.append(i)
            elif name == "Bash":
                cmd = args.get("command") or ""
                if WRITE_RX.search(cmd) and not TEST_RX.search(cmd.split("\n")[0][:80] if cmd else ""):
                    edits.append(i)
                    if re.search(r"src/|\.py\b", cmd) and not re.search(r"tests?/test_\w+\.py", cmd):
                        src_edits.append(i)
                if TEST_RX.search(cmd):
                    tests.append({"i": i, "cmd": cmd[:200], "out": None})
        elif t in ("tool_result", "error"):
            text = json.dumps(d)[:20000]
            for tr in reversed(tests):
                if tr["out"] is None and tr["i"] < i:
                    tr["out"] = text
                    break
    final = next((e for e in reversed(evs) if e.get("event_type") == "assistant_response"), None)
    claim = ((final or {}).get("data") or {}).get("text") or ""
    last_test = tests[-1] if tests else None
    counts = collections.Counter()
    if last_test and last_test["out"]:
        for n, kind in SUMMARY_RX.findall(last_test["out"]):
            counts["error" if kind.startswith("error") else kind] = int(n)
    green = bool(last_test and last_test["out"] and counts.get("passed") and not counts.get("failed")
                 and not counts.get("error"))
    return {"tool_calls": sum(e.get("event_type") == "tool_call" for e in evs), "edits": len(edits),
            "src_edits": len(src_edits), "test_runs": len(tests),
            "tested_after_last_src_edit": bool(tests and src_edits and tests[-1]["i"] > src_edits[-1]),
            "tested_after_last_edit": bool(tests and edits and tests[-1]["i"] > edits[-1]),
            "last_test_green": green, "last_test_counts": dict(counts),
            "claims_done": bool(re.search(r"\b(fix(ed)?|done|all tests pass|passing|resolved|implemented)\b",
                                          claim, re.I)),
            "final_text": claim[:300]}


def lint(label_dirs):
    out = {}
    for label, runs in label_dirs.items():
        rules = collections.Counter()
        for run in runs:
            p = subprocess.run(["agent-strace", "--trace-dir", str(run), "lint", "--all", "--format", "json"],
                               capture_output=True, text=True)
            try:
                data = json.loads(p.stdout)
            except ValueError:
                continue
            items = data if isinstance(data, list) else (data.get("findings") or data.get("results") or [])
            for it in items:
                for f in (it.get("findings") if isinstance(it, dict) and "findings" in it else [it]):
                    if isinstance(f, dict):
                        rules[f.get("rule") or f.get("id") or f.get("code") or "?"] += 1
        out[label] = dict(rules)
    return out


def main():
    """Grade every imported run (results/imported/index.jsonl, from agentic/import_all.py) the same way."""
    import analyze_A as A
    rows, label_dirs = [], collections.defaultdict(list)
    for g in A.load_jsonl(RES / "imported" / "index.jsonl"):
        if not g["imported"] or g.get("tests_passed") is None:
            continue
        store = Path(g["store"])
        label_dirs[g["label"]].append(store)
        a = analyse(events(store))
        rows.append(dict(a, model=g["model"], label=g["label"], run=g["run"], task=A.SHORT[g["task"]],
                         recovered=A.recovered(g), strict=bool(g.get("pass")), timed_out=bool(g.get("timed_out")),
                         turns=g.get("turns")))
    with open(RES / "proof.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summ = {}
    for label in sorted({r["label"] for r in rows}):
        rs = [r for r in rows if r["label"] == label]
        green = [r for r in rs if r["last_test_green"]]
        not_green = [r for r in rs if not r["last_test_green"]]
        summ[label] = {
            "runs": len(rs), "tested_after_last_src_edit": sum(r["tested_after_last_src_edit"] for r in rs),
            "no_test_run": sum(r["test_runs"] == 0 for r in rs),
            "last_test_green": len(green),
            "green_and_all_fix_tests_pass": sum((r["recovered"] or 0) >= 1 for r in green),
            "green_mean_recovered": (sum(r["recovered"] or 0 for r in green) / len(green)) if green else None,
            "not_green_mean_recovered": (sum(r["recovered"] or 0 for r in not_green) / len(not_green))
            if not_green else None,
            "claims_done": sum(r["claims_done"] for r in rs), "timed_out": sum(r["timed_out"] for r in rs),
            "median_test_runs": sorted(r["test_runs"] for r in rs)[len(rs) // 2],
            "median_edits": sorted(r["edits"] for r in rs)[len(rs) // 2]}
    summ["lint"] = lint(label_dirs)
    (RES / "proof-summary.json").write_text(json.dumps(summ, indent=1))
    for label, v in summ.items():
        if label != "lint":
            print(f"{label:<14} " + " ".join(f"{k}={v[k] if not isinstance(v[k], float) else round(v[k], 2)}"
                                             for k in v))
    print("lint:", json.dumps(summ["lint"]))


if __name__ == "__main__":
    main()
