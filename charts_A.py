"""Experiment A charts: Muse Glimmer 1.5 as a Claude Code backend next to Qwen4, Ergo and Sonnet on the same five
closed agent-trace issues, plus what each session's own tests proved (agentic/proof.py).

    uv run --with matplotlib --with numpy python charts_A.py --fonts fonts/

Reads results/agentic-summary.json (analyze_A.py) and results/proof.jsonl. Writes
results/charts/agentic-{recovered,work,proof}.svg|png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import house as H

RES = H.HERE / "results"
ORDER = ["Glimmer low", "Glimmer xhigh", "Qwen4 off", "Qwen4 low", "Qwen4 high", "Qwen4 xhigh", "Ergo medium",
         "Sonnet"]
SOURCE = ("Glimmer: NVFP4 on 1x RTX PRO 6000, 19 Dec 2026. Qwen4 (7 Dec), Ergo and Sonnet (2 Dec): same tasks, "
          "grading and caps")


def color(arm):
    return {"Glimmer low": H.TEAL_MID, "Glimmer xhigh": H.TEAL_DARK, "Sonnet": H.INK2}.get(arm, H.STONE)


def chart_recovered(plt, s):
    arms = [a for a in ORDER if a in {r["arm"] for r in s["arms"]}]
    by = {r["arm"]: r for r in s["arms"]}
    fig, ax = plt.subplots(figsize=(H.WIDTH, 4.4))
    vals = [100 * by[a]["recovered"] for a in arms]
    ax.barh(range(len(arms)), vals, 0.62, color=[color(a) for a in arms])
    for i, (a, v) in enumerate(zip(arms, vals)):
        ax.text(v + 0.6, i, f"{v:.0f}%  ({by[a]['runs']} runs)", va="center", fontsize=10.5, color=H.INK)
    H.bar_axis(ax, arms, xmax=45, pct=False)
    ax.set_xticks([0, 10, 20, 30, 40], ["0%", "10%", "20%", "30%", "40%"])
    H.finish(fig, "agentic-recovered", "A 30B dense model on one GPU fixes as much as Sonnet",
             "Five closed agent-trace issues, fixed after Glimmer's knowledge cutoff. Of the fix's tests that fail on "
             "the parent commit, the mean share each run makes pass. No arm fully fixed any issue.",
             source=SOURCE)
    plt.close(fig)


def chart_work(plt, s):
    arms = [a for a in ORDER if a in {r["arm"] for r in s["arms"]}]
    by = {r["arm"]: r for r in s["arms"]}
    fig, axes = plt.subplots(1, 2, figsize=(H.WIDTH, 4.4), sharey=True)
    for ax, key, title, fmt, scale in ((axes[0], "median_turns", "Median model turns", "{:.0f}", 1),
                                       (axes[1], "median_in_tok", "Median input tokens per run", "{:.1f}M", 1e6)):
        vals = [(by[a].get(key) or 0) / scale for a in arms]
        ax.barh(range(len(arms)), vals, 0.62, color=[color(a) for a in arms])
        for i, v in enumerate(vals):
            ax.text(v, i, "  " + fmt.format(v), va="center", fontsize=10, color=H.INK)
        H.bar_axis(ax, arms, xmax=max(vals) * 1.3, pct=False)
        if ax is axes[1]:
            ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_title(title)
    H.finish(fig, "agentic-work", "Glimmer low needs half the turns of xhigh, and does as well",
             "Model turns and total input tokens per run (Claude Code resends the whole context each turn). Qwen4 runs "
             "sit at the 100-turn cap.", source=SOURCE)
    plt.close(fig)


def chart_proof(plt, rows):
    models = [("Glimmer", "Glimmer (low + xhigh)"), ("Qwen4", "Qwen4 (all efforts)"), ("Sonnet", "Sonnet")]
    fig, ax = plt.subplots(figsize=(H.WIDTH, 4.0))
    ys, labels = [], []
    for i, (m, label) in enumerate(models):
        rs = [r for r in rows if r["model"] == m]
        g = [r for r in rs if r["last_test_green"]]
        ng = [r for r in rs if not r["last_test_green"]]
        for j, (sub, name, c) in enumerate(((g, "last test run green", H.TEAL), (ng, "not green", H.STONE))):
            y = i * 2.6 + j
            v = 100 * sum(r["recovered"] or 0 for r in sub) / max(1, len(sub))
            ax.barh(y, v, 0.8, color=c)
            ax.text(max(v, 0) + 0.8, y, f"{v:.0f}%  ({len(sub)} runs)", va="center", fontsize=10.5, color=H.INK)
            ys.append(y)
            labels.append(f"{label}: {name}")
    ax.set_yticks(ys, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 60)
    ax.set_xticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    full = sum(1 for r in rows if r["last_test_green"] and (r["recovered"] or 0) >= 1)
    green = sum(1 for r in rows if r["last_test_green"])
    H.finish(fig, "agentic-proof", "A green test run is a hint, not a proof",
             f"Fix tests recovered, split by whether the session's own last test run passed (from agent-strace traces). "
             f"{full} of {green} green sessions had fixed every failing fix test.", source=SOURCE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    a = ap.parse_args()
    s = json.loads((RES / "agentic-summary.json").read_text())
    rows = [json.loads(line) for line in (RES / "proof.jsonl").read_text().splitlines() if line.strip()]
    plt = H.setup_style(a.fonts)
    chart_recovered(plt, s)
    chart_work(plt, s)
    chart_proof(plt, rows)


if __name__ == "__main__":
    main()
