"""Experiment D: how much of Muse Glimmer 1.5's output the DFlash-2 drafter writes, by what the model is writing.

    uv run --with matplotlib --with numpy python charts_D.py --fonts fonts/

Reads results/phase2/accept.jsonl (spec/accept_by_channel.py: one request at a time, vLLM's per-request
speculative-decoding metrics, every verification step credited to the channel of the tokens it emitted) and
results/phase2/ltfx/specmetrics.jsonl (vLLM's counters around each LLMTraceFX pass). Writes
results/dflash-summary.json and results/charts/dflash-channels.svg|png.

Tokens per step = (accepted drafts + 1) / verification steps: how many tokens one forward pass of the 30B model
emits. With 15 draft tokens the ceiling is 16.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics as st
from pathlib import Path

import house as H

RES = H.HERE / "results"
SOURCE = "Muse Glimmer 1.5 NVFP4 + DFlash-2 (15 draft tokens), vLLM 0.35 on 1x RTX PRO 6000; one request at a time"
# (prompt, effort, channel) -> label, drawn in descending order of tokens per step. "*" pools.
ROWS = [(("copy", "*", "answer"), "Repeat a paragraph word for word"),
        (("prose_en", "xhigh", "answer"), "Story in English (xhigh)"),
        (("prose_hi", "xhigh", "answer"), "Story in Hindi (xhigh)"),
        (("prose_zh", "xhigh", "answer"), "Story in Chinese (xhigh)"),
        (("prose_en", "low", "answer"), "Story in English (low)"),
        (("tool_write_code", "*", "tool"), "Tool call: write a Python file"),
        (("json", "*", "answer"), "JSON extracted from a paragraph"),
        (("prose_zh", "low", "answer"), "Story in Chinese (low)"),
        (("code", "xhigh", "answer"), "Python code with tests (xhigh)"),
        (("tool_bash", "*", "tool"), "Tool call: a shell command"),
        (("math", "*", "answer"), "Multiplication, worked answer"),
        (("code", "low", "answer"), "Python code with tests (low)"),
        (("*", "*", "reasoning"), "Private reasoning (to=self), all prompts"),
        (("prose_hi", "low", "answer"), "Story in Hindi (low)")]


def load(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def summarise(rows):
    cells = collections.defaultdict(collections.Counter)
    speed = collections.defaultdict(list)
    for r in rows:
        speed[(r["prompt"], r["effort"])].append(r["completion_tokens"] / max(r["secs"], 1e-6))
        for ch, v in r["per_channel"].items():
            for key in ("*", r["prompt"]):
                for eff in ("*", r["effort"]):
                    for k in ("tokens", "steps", "accepted", "proposed"):
                        cells[(key, eff, ch)][k] += v[k]
    out = {"channels": {}, "tok_per_s": {f"{p}/{e}": st.median(v) for (p, e), v in speed.items()}}
    for (p, eff, ch), c in cells.items():
        if c["steps"]:
            out["channels"][f"{p}/{eff}/{ch}"] = {"tokens": c["tokens"], "steps": c["steps"],
                                            "tokens_per_step": (c["accepted"] + c["steps"]) / c["steps"],
                                            "acceptance_rate": c["accepted"] / max(1, c["proposed"]),
                                            "drafter_share": c["accepted"] / max(1, c["accepted"] + c["steps"])}
    tot = collections.Counter()
    for r in rows:
        for v in r["per_channel"].values():
            tot["accepted"] += v["accepted"]
            tot["steps"] += v["steps"]
    out["overall_tokens_per_step"] = (tot["accepted"] + tot["steps"]) / max(1, tot["steps"])
    return out


def chart(plt, s):
    rows = [(lab, s["channels"].get(f"{p}/{e}/{ch}")) for (p, e, ch), lab in ROWS]
    rows = sorted(((lab, c) for lab, c in rows if c), key=lambda x: -x[1]["tokens_per_step"])
    fig, ax = plt.subplots(figsize=(H.WIDTH, 0.42 * len(rows) + 1.4))
    vals = [c["tokens_per_step"] for _, c in rows]
    ax.barh(range(len(rows)), [16] * len(rows), 0.62, color=H.TRACK)
    ax.barh(range(len(rows)), vals, 0.62,
            color=[H.STONE if "reasoning" in lab.lower() else H.TEAL_DARK if "xhigh" in lab else H.TEAL
                   for lab, _ in rows])
    for i, (v, (_, c)) in enumerate(zip(vals, rows)):
        ax.text(v + 0.2, i, f"{v:.1f}   {100 * c['acceptance_rate']:.0f}% of drafts kept", va="center",
                fontsize=10.5, color=H.INK)
    H.bar_axis(ax, [lab for lab, _ in rows], xmax=16, pct=False)
    ax.set_xticks([1, 4, 8, 12, 16], ["1", "4", "8", "12", "16"])
    ax.set_xlabel("Tokens per forward pass of the 30B model (ceiling 16)")
    H.finish(fig, "dflash-channels", "At xhigh, Glimmer writes the story twice",
             "Tokens emitted per forward pass of the 30B model with DFlash-2 drafting 15 at a time, by what the model "
             "is writing. At xhigh the answer is a copy of a draft in its private reasoning, so the drafter predicts "
             "nearly all of it, even in Hindi. Written fresh, Hindi gets 1.7. 3 samples each, temperature 1.0.",
             source=SOURCE)
    plt.close(fig)


SPEED_PROMPTS = [("prose_en", "250-word story, English"), ("prose_zh", "250-character story, Chinese"),
                 ("prose_hi", "200-word story, Hindi"), ("code", "Python function with tests"),
                 ("math", "6-digit multiplication"), ("json", "JSON extraction"), ("copy", "Repeat a paragraph"),
                 ("tool_write_code", "Tool call that writes a file"), ("tool_bash", "Tool call that runs a command")]


def summarise_speed(rows):
    """Greedy decode speed per prompt and effort, DFlash on against off (spec/accept_by_channel.py --temperature 0)."""
    out = {}
    for p, _ in SPEED_PROMPTS:
        for eff in ("low", "xhigh"):
            cell = {}
            for lab in ("dflash-greedy", "nodflash-greedy"):
                rs = [r for r in rows if r["label"] == lab and r["prompt"] == p and r["effort"] == eff and r["secs"] > 0]
                if rs:
                    cell[lab] = {"tok_per_s": sum(r["completion_tokens"] for r in rs) / sum(r["secs"] for r in rs),
                                 "tokens": rs[0]["completion_tokens"]}
            if len(cell) == 2:
                cell["speedup"] = cell["dflash-greedy"]["tok_per_s"] / cell["nodflash-greedy"]["tok_per_s"]
            out[f"{p}/{eff}"] = cell
    on = [r for r in rows if r["label"] == "dflash-greedy"]
    off = [r for r in rows if r["label"] == "nodflash-greedy"]
    if on and off:
        out["all"] = {"speedup": (sum(r["completion_tokens"] for r in on) / sum(r["secs"] for r in on))
                      / (sum(r["completion_tokens"] for r in off) / sum(r["secs"] for r in off))}
    return out


def chart_speed(plt, sp):
    from matplotlib.patches import Patch
    rows = [(p, lab) for p, lab in SPEED_PROMPTS if any("speedup" in sp.get(f"{p}/{e}", {}) for e in ("low", "xhigh"))]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(H.WIDTH, 0.55 * len(rows) + 1.7))
    colors = {"low": H.STONE, "xhigh": H.TEAL}
    top = 0
    for j, eff in enumerate(("low", "xhigh")):
        for i, (p, _) in enumerate(rows):
            v = sp.get(f"{p}/{eff}", {}).get("speedup")
            if v is None:
                continue
            y = i + (j - 0.5) * 0.36
            ax.barh(y, v, 0.34, color=colors[eff])
            ax.text(v + 0.05, y, f"{v:.1f}x", va="center", fontsize=10, color=H.INK)
            top = max(top, v)
    H.bar_axis(ax, [lab for _, lab in rows], xmax=top * 1.15, pct=False)
    ax.axvline(1, color=H.RULE, linewidth=1)
    ax.set_xlabel("Decode speed with DFlash-2, relative to without")
    H.finish(fig, "dflash-speedup", "What the drafter buys depends on what Glimmer is writing",
             "Greedy decoding, one request at a time, output tokens per second with DFlash-2 (15 draft tokens) "
             "against the same server without it.", source=SOURCE,
             legend=([Patch(color=colors[e]) for e in colors], list(colors)))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    a = ap.parse_args()
    rows = load(RES / "phase2" / "accept.jsonl")
    s = summarise(rows)
    spec = load(RES / "phase2" / "ltfx" / "specmetrics.jsonl")
    s["ltfx_passes"] = []
    for r in spec:
        b, e = r["before"], r["after"]
        d = {k.split(":")[1]: e.get(k, 0) - b.get(k, 0) for k in e}
        if d.get("spec_decode_num_drafts_total"):
            d["tokens_per_step"] = 1 + d["spec_decode_num_accepted_tokens_total"] / d["spec_decode_num_drafts_total"]
        s["ltfx_passes"].append(dict(d, label=r["label"], rep=r["rep"]))
    (RES / "dflash-summary.json").write_text(json.dumps(s, indent=1))
    print(f"overall tokens/step {s['overall_tokens_per_step']:.2f}")
    for (p, e, ch), lab in ROWS:
        c = s["channels"].get(f"{p}/{e}/{ch}")
        if c:
            print(f"{lab:<44} {c['tokens_per_step']:5.2f} tok/step  accept {c['acceptance_rate']:.3f}  "
                  f"{c['tokens']} tokens")
    for k, v in sorted(s["tok_per_s"].items()):
        print(f"  {k:<22} {v:6.0f} tok/s")
    for p in s["ltfx_passes"]:
        print("ltfx", p)
    sp = summarise_speed(load(RES / "phase2" / "speed.jsonl")) if (RES / "phase2" / "speed.jsonl").exists() else {}
    s["greedy_speed"] = sp
    (RES / "dflash-summary.json").write_text(json.dumps(s, indent=1))
    for k, v in sp.items():
        if "speedup" in v and k != "all":
            print(f"  speed {k:<22} on {v['dflash-greedy']['tok_per_s']:6.0f} off {v['nodflash-greedy']['tok_per_s']:6.0f} "
                  f"tok/s  {v['speedup']:.2f}x")
    if "all" in sp:
        print(f"  speed overall {sp['all']['speedup']:.2f}x")
    plt = H.setup_style(a.fonts)
    chart(plt, s)
    chart_speed(plt, sp)


if __name__ == "__main__":
    main()
