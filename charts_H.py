"""Experiments D (the copy) and H (requested length): charts and summaries.

    uv run --with matplotlib --with numpy python charts_H.py --fonts fonts/

Reads results/phase2/copy.jsonl (spec/copy_check.py) and results/phase2/length.jsonl (spec/length_check.py). Writes
results/length-summary.json and results/charts/{copy-overlap,length-hit}.svg|png.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import house as H

RES = H.HERE / "results"
SOURCE = "Muse Glimmer 1.5 on 1x RTX PRO 6000, vLLM 0.35; model-card sampling (temperature 1.0)"
EFFORTS = ["low", "medium", "high", "xhigh"]
KINDS = [("prose_en", "250-word story, English"), ("prose_zh", "250-character story, Chinese"),
         ("prose_hi", "200-word story, Hindi"), ("code", "Python function with tests"),
         ("json", "JSON extraction"), ("math", "6-digit multiplication")]
TASKS = [("en-100", "Story, 100 words"), ("en-250", "Story, 250 words"), ("en-500", "Story, 500 words"),
         ("hi-200", "Story, 200 words, Hindi"), ("sentence-17", "One sentence, exactly 17 words"),
         ("list-37", "Exactly 37 animals, one per line")]


def load(name):
    p = RES / "phase2" / name
    return [json.loads(x) for x in open(p)] if p.exists() else []


def chart_copy(plt, rows):
    from matplotlib.lines import Line2D
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(H.WIDTH, 4.6))
    colors = {"low": H.STONE, "xhigh": H.TEAL}
    for i, (kind, _) in enumerate(KINDS):
        for j, eff in enumerate(("low", "xhigh")):
            vals = [r["overlap8"] for r in rows if r["kind"] == kind and r["effort"] == eff and r["overlap8"] is not None]
            y = i + (j - 0.5) * 0.3
            xs = sorted(100 * v for v in vals)
            # nudge equal values apart horizontally so all three dots show
            xs = [x - 1.6 * sum(1 for p in xs[:k] if abs(p - x) < 1.5) for k, x in enumerate(xs)]
            ax.scatter(xs, [y] * len(xs), s=70, color=colors[eff], zorder=3, edgecolor=H.PAPER, linewidth=1.2)
    ax.set_yticks(range(len(KINDS)), [lab for _, lab in KINDS])
    ax.set_ylim(len(KINDS) - 0.4, -0.6)
    ax.set_xlim(-4, 104)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of the answer's 8-word runs that already appear in the private reasoning")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], marker="o", linestyle="", color=colors[e], markersize=8) for e in colors]
    H.finish(fig, "copy-overlap", "At xhigh, the answer is a copy of a private draft",
             "Each dot is one reply. At xhigh, Glimmer writes the story in its reasoning, often several times, then "
             "copies the last draft out word for word.", source=SOURCE, legend=(handles, ["Low", "Xhigh"]))
    plt.close(fig)


NUMBERED = re.compile(r"[^\W\d_]\S*?\(?\d{1,4}\)?(?=\s|$)")
NUMBERED_LINES = re.compile(r"(?m)^\s*\d{1,4}[.):]?\s+\S+\s*$")


def numbered_words(reasoning):
    """Words written with their running number, in the three forms Glimmer uses: "For(1)", "He1", and one per line
    as "1 word"."""
    return len(NUMBERED.findall(reasoning or "")) + len(NUMBERED_LINES.findall(reasoning or ""))


def summarise_length(rows):
    out = {}
    for key, _ in TASKS:
        for eff in EFFORTS:
            rs = [r for r in rows if r.get("task") == key and r.get("effort") == eff and "count" in r]
            if not rs:
                continue
            out.setdefault(key, {})[eff] = {
                "n": len(rs), "exact": sum(r["exact"] for r in rs),
                "within_5pct": sum(r["within_5pct"] for r in rs),
                "median_abs_off": st.median(abs(r["off_by"]) for r in rs),
                "counts": sorted(r["count"] for r in rs),
                "median_reasoning_chars": st.median(r["reasoning_chars"] for r in rs),
                "median_completion_tokens": st.median(r["completion_tokens"] or 0 for r in rs),
                "counted_word_by_word": sum(numbered_words(r.get("reasoning")) >= 0.5 * r["target"] for r in rs),
                "median_secs": st.median(r["secs"] for r in rs)}
    return out


def chart_length(plt, rows, s):
    from matplotlib.lines import Line2D
    tasks = [(k, lab) for k, lab in TASKS if k in s]
    if not tasks:
        return
    ncol = min(3, len(tasks))
    nrow = (len(tasks) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(H.WIDTH, 2.6 * nrow + 1.4), sharey=True, squeeze=False)
    axes = list(axes.flat)
    for ax in axes[len(tasks):]:
        ax.set_visible(False)
    for ax, (key, lab) in zip(axes, tasks):
        target = next(r["target"] for r in rows if r.get("task") == key)
        for i, eff in enumerate(EFFORTS):
            rs = [r for r in rows if r.get("task") == key and r.get("effort") == eff and "count" in r]
            xs = [100 * r["off_by"] / target for r in rs]
            cols = [H.TEAL if r["exact"] else H.STONE for r in rs]
            # jitter identical values vertically so stacked dots stay visible
            seen = defaultdict(int)
            ys = []
            for x in xs:
                ys.append(i + 0.13 * (seen[round(x, 1)] - 1.5))
                seen[round(x, 1)] += 1
            ax.scatter(xs, ys, s=46, color=cols, zorder=3, edgecolor=H.PAPER, linewidth=1)
            if eff in s[key]:
                ax.text(1.03, i, f"{s[key][eff]['exact']}/{s[key][eff]['n']}", transform=ax.get_yaxis_transform(),
                        ha="left", va="center", fontsize=10, color=H.TEAL_DARK if s[key][eff]['exact'] else H.MUTED,
                        fontweight="bold" if s[key][eff]['exact'] else "normal")
        ax.axvline(0, color=H.RULE, linewidth=1, zorder=1)
        ax.set_title(lab, fontsize=11)
        ax.set_yticks(range(len(EFFORTS)), [e.capitalize() for e in EFFORTS])
        ax.set_ylim(len(EFFORTS) - 0.4, -0.6)
        lim = max(12, max((abs(100 * r["off_by"] / target) for r in rows if r.get("task") == key and "count" in r),
                          default=10) * 1.15)
        ax.set_xlim(-lim, lim)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Off target, %")
    handles = [Line2D([], [], marker="o", linestyle="", color=c, markersize=7) for c in (H.TEAL, H.STONE)]
    H.finish(fig, "length-hit", "Ask for 500 words at high effort and you get exactly 500",
             "Length returned against length asked for, one dot per reply; on the right, replies exactly on target. "
             "Glimmer numbers the words of its draft in private, then trims; at high and xhigh, 24 of 24 English "
             "stories came back exact.", source=SOURCE,
             legend=(handles, ["Exactly on target", "Off target"]))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    a = ap.parse_args()
    copy, length = load("copy.jsonl"), load("length.jsonl")
    s = summarise_length(length)
    (RES / "length-summary.json").write_text(json.dumps(s, indent=1))
    for key, by in s.items():
        for eff, d in by.items():
            print(f"{key:<7}{eff:<7} exact {d['exact']}/{d['n']} within5% {d['within_5pct']}/{d['n']} "
                  f"counts {d['counts']} reasoning {d['median_reasoning_chars']:.0f} chars, "
                  f"{d['median_completion_tokens']:.0f} tokens, word-by-word {d['counted_word_by_word']}/{d['n']}, "
                  f"{d['median_secs']:.1f}s")
    plt = H.setup_style(a.fonts)
    chart_copy(plt, copy)
    chart_length(plt, length, s)


if __name__ == "__main__":
    main()
