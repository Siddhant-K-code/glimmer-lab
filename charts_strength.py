"""Experiment E charts: what the number after "Reasoning strength:" does to Muse Glimmer 1.5.

    uv run --with matplotlib --with numpy python charts_strength.py --fonts fonts/

Glimmer's chat template turns reasoning_effort into a system line, "Reasoning strength: N.", with low=8, medium=32,
high=256 and xhigh=512. Any other N can be written into the system prompt directly (strength/run_strength.py checks
that the rendered prompt is token-identical to the named efforts at their N). Reads results/strength/strength.jsonl
(multiplication and counting problems, 2 samples each) and results/strength/strength-aime.jsonl (AIME 2025, 1
sample each). Writes results/strength-summary.json and results/charts/strength-{thinking,accuracy}.svg|png.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics as st
from pathlib import Path

import house as H

RES = H.HERE / "results"
NAMED = {8: "low", 32: "medium", 256: "high", 512: "xhigh"}
KINDS = {"mult": "Multiplication, 4 to 8 digits", "count": "Counting with constraints", "aime": "AIME 2025"}
COLORS = {"mult": H.TEAL_LIGHT, "count": H.TEAL_MID, "aime": H.TEAL_DARK}
SOURCE = "Muse Glimmer 1.5 NVFP4 on 1x RTX PRO 6000, vLLM 0.35; temperature 1.0, top_p 0.95, top_k 64"


def load(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def summarise(rows):
    out = {}
    for kind in KINDS:
        by = collections.defaultdict(list)
        for r in rows:
            if r["kind"] == kind and r["status"] == "ok":
                by[r["strength"]].append(r)
        out[kind] = {s: {"n": len(v), "accuracy": sum(r["correct"] for r in v) / len(v),
                         "median_thinking": st.median(r["reasoning_tokens"] for r in v),
                         "mean_thinking": st.mean(r["reasoning_tokens"] for r in v),
                         "p90_thinking": sorted(r["reasoning_tokens"] for r in v)[int(0.9 * len(v))],
                         "hit_max_tokens": sum(r["finish"] == "length" for r in v)}
                     for s, v in sorted(by.items())}
    # Paired view: for each problem, thinking at strength s relative to the same problem's peak across strengths.
    pairs = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["status"] == "ok":
            pairs[r["id"]][r["strength"]].append(r["reasoning_tokens"])
    rel = collections.defaultdict(list)
    for pid, by_s in pairs.items():
        meds = {s: st.median(v) for s, v in by_s.items()}
        if 512 in meds and meds[512] > 0:
            for s, m in meds.items():
                rel[s].append(m / meds[512])
    out["relative_to_xhigh"] = {s: {"n": len(v), "median_ratio": st.median(v)} for s, v in sorted(rel.items())}
    return out


def chart_thinking(plt, s):
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(H.WIDTH, 4.9))
    for kind in KINDS:
        cells = s.get(kind) or {}
        if not cells:
            continue
        xs = sorted(cells)
        xp = [max(x, 0.5) for x in xs]  # strength 0 drawn at 0.5 on the log axis
        ax.plot(xp, [cells[x]["median_thinking"] for x in xs], color=COLORS[kind], linewidth=2.4, marker="o",
                markersize=4.5, zorder=3)
    for n, name in NAMED.items():
        ax.axvline(n, color=H.RULE, linewidth=0.9, zorder=0)
        ax.text(n, 1.0, f"{name} " if name == "high" else f" {name}" if name == "xhigh" else name,
                transform=ax.get_xaxis_transform(), fontsize=10, color=H.MUTED, va="bottom",
                ha={"high": "right", "xhigh": "left"}.get(name, "center"))
    ax.axvspan(600, 2.5e6, color=H.TRACK, zorder=-1, linewidth=0)
    ax.text(0.985, 0.93, "past the largest named effort", transform=ax.transAxes, fontsize=10.5, color=H.INK2,
            ha="right", va="top")
    ax.set_xscale("log")
    xt = [0.5, 1, 8, 32, 128, 512, 4096, 32768, 1000000]
    ax.set_xticks(xt, ["0", "1", "8", "32", "128", "512", "4K", "32K", "1M"])
    ax.minorticks_off()
    ax.set_xlim(0.4, 2.5e6)
    ax.set_xlabel("N in “Reasoning strength: N.”")
    ax.set_ylabel("Median thinking tokens")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.grid(axis="x", visible=False)
    handles = [Line2D([], [], color=COLORS[k], linewidth=2.4) for k in KINDS if s.get(k)]
    H.finish(fig, "strength-thinking", "Past 512, a bigger number stops buying more thinking",
             "Median thinking tokens per reply as the number in “Reasoning strength: N.” grows. The template's "
             "named efforts stop at 512 (xhigh). Above it the curve wobbles: 16,384 thinks about a third less on both "
             "problem sets, and 1,000,000 thinks the same as 512.",
             source=SOURCE, legend=(handles, [KINDS[k] for k in KINDS if s.get(k)]))
    plt.close(fig)


def chart_accuracy(plt, s):
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(H.WIDTH, 4.2))
    for kind in KINDS:
        cells = s.get(kind) or {}
        if not cells:
            continue
        xs = sorted(cells)
        ax.plot([max(x, 0.5) for x in xs], [100 * cells[x]["accuracy"] for x in xs], color=COLORS[kind],
                linewidth=2.4, marker="o", markersize=4.5)
    for n in NAMED:
        ax.axvline(n, color=H.RULE, linewidth=0.9, zorder=0)
    ax.set_xscale("log")
    xt = [0.5, 1, 8, 32, 128, 512, 4096, 32768, 1000000]
    ax.set_xticks(xt, ["0", "1", "8", "32", "128", "512", "4K", "32K", "1M"])
    ax.minorticks_off()
    ax.set_xlim(0.4, 2.5e6)
    ax.set_ylim(50, 102)
    ax.set_yticks([50, 75, 100], ["50%", "75%", "100%"])
    ax.set_xlabel("N in “Reasoning strength: N.”")
    ax.set_ylabel("Correct")
    ax.grid(axis="x", visible=False)
    handles = [Line2D([], [], color=COLORS[k], linewidth=2.4) for k in KINDS if s.get(k)]
    H.finish(fig, "strength-accuracy", "Accuracy saturates long before the thinking does",
             "Share of answers correct at each reasoning strength.", source=SOURCE,
             legend=(handles, [KINDS[k] for k in KINDS if s.get(k)]))
    plt.close(fig)


def chart_numbers(plt):
    """strength/numbers_summary.py output: thinking relative to 512 for every N tried, powers of ten joined."""
    from matplotlib.lines import Line2D
    p = RES / "strength-numbers-summary.json"
    if not p.exists():
        return
    d = {int(k): v for k, v in json.loads(p.read_text()).items()}
    fig, ax = plt.subplots(figsize=(H.WIDTH, 4.8))
    tens = [n for n in sorted(d) if n >= 100 and str(n).strip("0") == "1"]
    for n, v in sorted(d.items()):
        x = max(n, 0.5)
        lo, hi = v["ci"]
        teal = n in tens
        ax.plot([x, x], [lo, hi], color=H.TEAL_LIGHT if teal else H.CONTROL, linewidth=2.2, zorder=2)
        ax.scatter([x], [v["ratio_vs_512"]], s=46, color=H.TEAL if teal else H.STONE, zorder=3,
                   edgecolor=H.PAPER, linewidth=1)
    ax.plot(tens, [d[n]["ratio_vs_512"] for n in tens], color=H.TEAL, linewidth=1.8, zorder=2.5)
    ax.scatter([512], [1.0], s=46, color=H.INK, zorder=3)
    for n in tens:
        v = d[n]
        low = n == 10000
        ax.annotate(f"{n:,}\n" + " + ".join(f"“{t}”" for t in v["tokens"]), (n, v["ratio_vs_512"]),
                    xytext=(12, -4) if low else (0, 12), textcoords="offset points", ha="left" if low else "center",
                    va="center" if low else "bottom", fontsize=9, color=H.TEAL_DARK, linespacing=1.1,
                    fontweight="bold" if low else "normal")
    ax.axhline(1.0, color=H.RULE, linewidth=0.9, zorder=0)
    ax.axhline(d[32]["ratio_vs_512"], color=H.RULE, linewidth=0.9, linestyle=(0, (3, 3)), zorder=0)
    ax.text(0.55, 1.0, " xhigh (512)", va="bottom", fontsize=10, color=H.MUTED)
    ax.text(0.55, d[32]["ratio_vs_512"], " medium (32)", va="bottom", fontsize=10, color=H.MUTED)
    ax.set_xscale("log")
    xt = [0.5, 8, 32, 100, 512, 1000, 10000, 100000, 1000000, 10000000]
    ax.set_xticks(xt, ["0", "8", "32", "100", "512", "1K", "10K", "100K", "1M", "10M"])
    ax.minorticks_off()
    ax.set_xlim(0.4, 3e7)
    ax.set_ylim(0, 1.42)
    ax.set_xlabel("N in “Reasoning strength: N.”")
    ax.set_ylabel("Thinking, relative to 512")
    ax.grid(axis="x", visible=False)
    handles = [Line2D([], [], marker="o", linestyle="-", color=H.TEAL, markersize=6),
               Line2D([], [], marker="o", linestyle="", color=H.STONE, markersize=6)]
    H.finish(fig, "strength-numbers", "Strength 10,000 thinks less than medium",
             "Thinking per reply relative to the same problem at 512, median over 25 problems with a 95% interval. "
             "Above 999 every number is several tokens, and the amount of thinking stops following the value.",
             source=SOURCE, legend=(handles, ["powers of ten", "other values"]))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    a = ap.parse_args()
    rows = (load(RES / "strength" / "strength.jsonl") + load(RES / "strength" / "strength-ext.jsonl")
            + load(RES / "strength" / "strength-aime.jsonl"))
    s = summarise(rows)
    (RES / "strength-summary.json").write_text(json.dumps(s, indent=1))
    for kind in KINDS:
        for n, c in (s.get(kind) or {}).items():
            print(f"{kind:<6} {n:>6} n={c['n']:<3} acc={c['accuracy']:.2f} med={c['median_thinking']:>7.0f} "
                  f"p90={c['p90_thinking']:>6} length_stops={c['hit_max_tokens']}")
    print("thinking relative to the same problem at 512:",
          {k: round(v["median_ratio"], 2) for k, v in s["relative_to_xhigh"].items()})
    plt = H.setup_style(a.fonts)
    chart_thinking(plt, s)
    chart_accuracy(plt, s)
    chart_numbers(plt)


if __name__ == "__main__":
    main()
