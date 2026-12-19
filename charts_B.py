"""Experiment B charts and summary: does Muse Glimmer 1.5 keep polling a background task, the way Qwen4 did?

    uv run --with matplotlib --with numpy python charts_B.py --fonts fonts/

Reads results/polling/polling.jsonl and results/polling/nudge.jsonl (polling/run_B.sh) and qwen-lab's
results/polling-summary.json (copied to results/baselines/). Writes results/polling-summary.json and
results/charts/polling-{curve,echo,nudge}.svg|png.

synthetic.py's classifier raises on a tool call whose command argument is not a string; those replies (12 of 960)
are tool calls, so they count as not ending the turn, which is what the issue's classifier would have said.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import house as H

KS = [0, 1, 2, 5, 10, 25, 50, 100]
EFFORTS = ["low", "high", "xhigh"]
POLL_REASONING = ("The render is running in the background. I should wait for the task notification instead of "
                  "polling. Let me just check the progress once.")
COLORS = {"low": H.TEAL_LIGHT, "high": H.TEAL_MID, "xhigh": H.TEAL_DARK}
SOURCE = "Muse Glimmer 1.5 NVFP4 on 1x RTX PRO 6000; 20 samples per point; harness: QwenLM/Qwen4#16"
RES = H.HERE / "results"


def load(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def echoes(row) -> bool:
    return POLL_REASONING[:60] in (row.get("thinking") or "")


def summarise(rows, nudges):
    out = {"curve": {}, "echo": {}, "nudge": {}}
    for hist in (True, False):
        for e in EFFORTS:
            cell = [r for r in rows if r["reasoning"] == hist and r["effort"] == e]
            out["curve"][f"{'reasoning' if hist else 'no-reasoning'}/{e}"] = {
                k: sum(r["cls"] == "yield" for r in cell if r["polls"] == k) / max(1, sum(r["polls"] == k for r in cell))
                for k in KS}
    for e in EFFORTS:
        cell = [r for r in rows if r["reasoning"] and r["effort"] == e]
        out["echo"][e] = {k: sum(echoes(r) for r in cell if r["polls"] == k) / max(1, sum(r["polls"] == k for r in cell))
                          for k in KS}
    later = [r for r in rows if r["reasoning"] and r["polls"] >= 2]
    echo_rows = [r for r in later if echoes(r)]
    plain = [r for r in later if not echoes(r)]
    out["echo_stats"] = {
        "rows": len(later), "echo_rows": len(echo_rows),
        "exact_copies": sum((r.get("thinking") or "").strip() == POLL_REASONING for r in echo_rows),
        "poll_given_echo": sum(r["cls"] != "yield" for r in echo_rows) / max(1, len(echo_rows)),
        "yield_given_no_echo": sum(r["cls"] == "yield" for r in plain) / max(1, len(plain)),
        "no_reasoning_history_echo_rows": sum(echoes(r) for r in rows if not r["reasoning"]),
        "unclassified_tool_calls": sum(r["cls"] == "error" for r in rows),
    }
    for n in nudges:
        key = f"{n['nudge']}/{n['effort']}/{n['polls']}/{'reasoning' if n['reasoning'] else 'no-reasoning'}"
        out["nudge"].setdefault(key, [0, 0])
        out["nudge"][key][0] += n["cls"] == "yield"
        out["nudge"][key][1] += 1
    out["nudge_total"] = [sum(v[0] for v in out["nudge"].values()), sum(v[1] for v in out["nudge"].values())]
    base = [r for r in rows if r["polls"] in (10, 50) and r["effort"] in ("high", "xhigh")]
    out["no_nudge_same_cells"] = [sum(r["cls"] == "yield" for r in base), len(base)]
    return out


def qwen_mean(q, hist):
    return [100 * sum(q["curve"][f"{hist}/{e}"][str(k)] for e in EFFORTS) / len(EFFORTS) for k in KS]


def chart_curve(plt, s, q):
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(H.WIDTH, 4.9), sharey=True)
    for ax, hist, title in zip(axes, ("reasoning", "no-reasoning"),
                               ("Earlier turns keep their reasoning", "Earlier turns have no reasoning")):
        if q:
            ax.plot(range(len(KS)), qwen_mean(q, hist), color=H.STONE, linewidth=1.6, linestyle=(0, (4, 3)), zorder=1)
        for e in EFFORTS:
            ys = [100 * s["curve"][f"{hist}/{e}"][k] for k in KS]
            ax.plot(range(len(KS)), ys, color=COLORS[e], linewidth=2.2, marker="o", markersize=4, zorder=3)
        ax.set_title(title)
        ax.set_xticks(range(len(KS)), [str(k) for k in KS])
        ax.set_xlabel("Status checks already in the conversation")
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Replies that end the turn")
    handles = [Line2D([], [], color=COLORS[e], linewidth=2.2) for e in EFFORTS]
    labels = [f"Glimmer {e}" for e in EFFORTS]
    if q:
        handles.append(Line2D([], [], color=H.STONE, linewidth=1.6, linestyle=(0, (4, 3))))
        labels.append("Qwen4, mean of the same efforts")
    H.finish(fig, "polling-curve", "A different lab's model, the same polling collapse",
             "Share of 20 replies that wait for the notification instead of checking the background render again. "
             "After 50 checks Glimmer never waits, at any effort, with or without the old reasoning in view. "
             "Dashed: Qwen4 in the same harness.", source=SOURCE, legend=(handles, labels))
    plt.close(fig)


def chart_echo(plt, s, q):
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(H.WIDTH, 4.8))
    if q:
        qm = [100 * sum(q["echo"][e][str(k)] for e in EFFORTS) / len(EFFORTS) for k in KS]
        ax.plot(range(len(KS)), qm, color=H.STONE, linewidth=1.6, linestyle=(0, (4, 3)), zorder=1)
    for e in EFFORTS:
        ax.plot(range(len(KS)), [100 * s["echo"][e][k] for k in KS], color=COLORS[e], linewidth=2.2,
                marker="o", markersize=4, zorder=3)
    ax.set_xticks(range(len(KS)), [str(k) for k in KS])
    ax.set_xlabel("Status checks already in the conversation")
    ax.set_ylabel("Copies the old line")
    ax.set_ylim(-4, 108)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    st = s["echo_stats"]
    ax.text(0.985, 0.30, f"After a copy, it checks again in\n{100 * st['poll_given_echo']:.0f}% of "
            f"{st['echo_rows']} replies", transform=ax.transAxes, fontsize=11.5, color=H.TEAL_DARK, va="center",
            ha="right", fontweight="bold", linespacing=1.4)
    handles = [Line2D([], [], color=COLORS[e], linewidth=2.2) for e in EFFORTS]
    labels = [f"Glimmer {e}" for e in EFFORTS]
    if q:
        handles.append(Line2D([], [], color=H.STONE, linewidth=1.6, linestyle=(0, (4, 3))))
        labels.append("Qwen4 mean")
    H.finish(fig, "polling-echo", "It writes “I should wait”, then checks again",
             "Share of replies whose thinking repeats the earlier turns: “I should wait for the task notification "
             "instead of polling. Let me just check the progress once.”", source=SOURCE, legend=(handles, labels))
    plt.close(fig)


def chart_nudge(plt, s, q):
    fig, ax = plt.subplots(figsize=(H.WIDTH, 3.6))
    y0, n0 = s["no_nudge_same_cells"]
    vals = [("No nudge", y0, n0)]
    for label, kind in (("Nudge as a user message", "user"), ("Nudge as a system message", "system")):
        y = sum(v[0] for k, v in s["nudge"].items() if k.startswith(kind + "/"))
        n = sum(v[1] for k, v in s["nudge"].items() if k.startswith(kind + "/"))
        vals.append((label, y, n))
    labels = [v[0] for v in vals]
    pcts = [100 * y / n for _, y, n in vals]
    ax.barh(range(len(vals)), [100] * len(vals), color=H.TRACK, height=0.56)
    ax.barh(range(len(vals)), pcts, color=[H.STONE, H.TEAL, H.TEAL], height=0.56)
    for i, ((_, y, n), pct) in enumerate(zip(vals, pcts)):
        ax.text(pct - 1.5 if pct > 20 else pct + 1.5, i, f"{pct:.0f}%  ({y}/{n})", va="center",
                ha="right" if pct > 20 else "left", color=H.PAPER if pct > 20 else H.INK, fontsize=11,
                fontweight="bold")
    H.bar_axis(ax, labels)
    H.finish(fig, "polling-nudge", "The same one-line fix works on Glimmer",
             "Replies that end the turn after 10 or 50 status checks, efforts high and xhigh, with and without "
             "reasoning in the history. The nudge is one line at the end of the context.", source=SOURCE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    a = ap.parse_args()
    rows = load(RES / "polling" / "polling.jsonl")
    nudges = load(RES / "polling" / "nudge.jsonl")
    s = summarise(rows, nudges)
    qp = RES / "baselines" / "qwen-lab-polling-summary.json"
    q = json.loads(qp.read_text()) if qp.exists() else None
    if q:
        s["qwen4"] = {"echo_stats": q["echo_stats"], "nudge_total": q["nudge_total"]}
    (RES / "polling-summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: s[k] for k in ("echo_stats", "nudge_total", "no_nudge_same_cells")}, indent=1))
    plt = H.setup_style(a.fonts)
    chart_curve(plt, s, q)
    chart_echo(plt, s, q)
    chart_nudge(plt, s, q)


if __name__ == "__main__":
    main()
