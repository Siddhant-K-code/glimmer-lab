#!/usr/bin/env python3
"""Import every graded agent run's Claude Code transcript into its own agent-strace store, so Glimmer, Qwen4 and
Sonnet sessions go through the same pipeline (`agent-strace import`), and write one graded index.

Glimmer: results/agentic.jsonl, transcript copied into each run directory by run_task.sh.
Qwen4: qwen-lab's results/agentic.jsonl (7 Dec), transcripts still in ~/.claude/projects (looked up by session ID).
Sonnet: the Ergo study's results/summary.json runs (2 Dec), same lookup. Runs whose transcript is gone are listed
as missing, not dropped silently.

    python3 agentic/import_all.py --qwen-lab ../_refs/qwen-lab --ergo PATH/ergo-routing
Writes results/imported/<label>/<run>/ (agent-strace stores) and results/imported/index.jsonl.
"""
import argparse
import glob
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
TASKS = {"real-149-hooks-pending-call-ids", "real-576-hook-result-json", "real-578-import-tool-pairing",
         "real-566-import-refuse-non-claude", "real-564-import-usage-cost-otlp"}


def load_jsonl(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-lab", type=Path, required=True)
    ap.add_argument("--ergo", type=Path, required=True)
    a = ap.parse_args()
    idx = {os.path.basename(p)[:-6]: p for p in glob.glob(os.path.expanduser("~/.claude/projects/*/*.jsonl"))}
    ex = HERE / "logs" / "excluded-runs.txt"
    excluded = {x.strip() for x in ex.read_text().splitlines() if x.strip() and not x.startswith("#")} if ex.exists() \
        else set()
    runs = []
    for r in load_jsonl(RES / "agentic.jsonl"):
        if r["label"].startswith("glimmer-") and r["task"] in TASKS and r["run"] not in excluded:
            runs.append(dict(r, model="Glimmer", transcript=str(RES / "agentic" / r["label"] / r["run"]
                                                                 / "transcript.jsonl")))
    for r in load_jsonl(a.qwen_lab / "results" / "agentic.jsonl"):
        if r["label"].startswith("qwen4-") and r["task"] in TASKS:
            runs.append(dict(r, model="Qwen4", transcript=idx.get(r.get("session_id"))))
    for r in json.loads((a.ergo / "results" / "summary.json").read_text())["runs"]:
        if r.get("arm") == "Sonnet" and r.get("kind") == "real" and r["task"] in TASKS:
            run = r.get("run") or Path(r.get("dir") or r["session_id"]).name
            runs.append(dict(r, label="sonnet", run=run, model="Sonnet", transcript=idx.get(r.get("session_id"))))
    out = RES / "imported"
    out.mkdir(parents=True, exist_ok=True)
    missing = 0
    with open(out / "index.jsonl", "w") as fh:
        for r in runs:
            t = r.get("transcript")
            store = out / r["label"] / r["run"]
            ok = bool(t and Path(t).exists())
            if ok and not any(store.glob("*/events.ndjson")):
                store.mkdir(parents=True, exist_ok=True)
                p = subprocess.run(["agent-strace", "--trace-dir", str(store), "import", t], capture_output=True,
                                   text=True)
                ok = p.returncode == 0
                if not ok:
                    print("import failed:", r["label"], r["run"], p.stderr[-300:])
            missing += not ok
            keep = {k: r.get(k) for k in ("model", "label", "run", "task", "pass", "tests_passed", "tests_failed",
                                          "timed_out", "turns", "wall_s", "session_id", "tests_edited")}
            fh.write(json.dumps(dict(keep, store=str(store), imported=ok)) + "\n")
    print(f"{len(runs)} runs, {len(runs) - missing} imported, {missing} without a transcript")


if __name__ == "__main__":
    main()
