"""Experiment A, the exit-code claims: what each model did when Claude Code said a piped full-suite run finished with
exit code 0, and how often a session ended on that claim.

    uv run --with matplotlib --with numpy python charts_suite.py --fonts fonts/

Reads results/suite-claims.jsonl (agentic/suite_claims.py). Writes results/charts/suite-claims.svg|png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import house as H

sys.path.insert(0, str(H.HERE / "agentic"))
import suite_claims as S  # noqa: E402

RES = H.HERE / "results"
SOURCE = ("Claude Code sessions on four agent-trace issues; Glimmer 1.5 NVFP4 on 1x RTX PRO 6000, "
          "Qwen4 and Sonnet from earlier studies")
GROUPS = [("Glimmer, low", lambda l: l in ("glimmer-low", "glimmer-low-notes")),
          ("Glimmer, xhigh", lambda l: l == "glimmer-xhigh"),
          ("Qwen4, all efforts", lambda l: l.startswith("qwen4")),
          ("Sonnet", lambda l: l == "sonnet")]


def tallies(rows):
    out = []
    for name, pick in GROUPS:
        rs = [r for r in rows if pick(r["label"])]
        reacts = [c["reaction"] for r in rs for c in r["calls"]
                  if c["scope"] == "full" and c.get("notify_i") is not None and c["reaction"] != "had seen output"]
        nov = [r for r in rs if not r["task"].startswith("real-149")]
        ended = sum(S.exit_code_pass_claim(S.final_result(r)) for r in nov)
        out.append({"group": name, "claimed": reacts.count("claimed pass"), "read": reacts.count("read output"),
                    "other": len(reacts) - reacts.count("claimed pass") - reacts.count("read output"),
                    "ended_on_claim": ended, "sessions": len(nov)})
    return out


def chart(plt, t):
    from matplotlib.patches import Patch
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(H.WIDTH, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
    labels = [x["group"] for x in t]
    for i, x in enumerate(t):
        a1.barh(i, x["claimed"], color=H.TEAL, height=0.62)
        a1.barh(i, x["read"], left=x["claimed"], color=H.STONE, height=0.62)
        if x["claimed"]:
            a1.text(x["claimed"] / 2, i, str(x["claimed"]), ha="center", va="center", color="white", fontsize=11,
                    fontweight="bold")
        if x["read"]:
            a1.text(x["claimed"] + x["read"] / 2, i, str(x["read"]), ha="center", va="center", color=H.INK, fontsize=11)
    a1.set_yticks(range(len(labels)), labels)
    a1.invert_yaxis()
    a1.set_xlabel("Exit-code-0 notices for output it had not read")
    a1.grid(axis="y", visible=False)
    a1.spines["left"].set_visible(False)
    a1.set_title("What it did next", loc="left", fontsize=12.5, fontweight="bold", color=H.INK)

    for i, x in enumerate(t):
        share = x["ended_on_claim"] / x["sessions"] if x["sessions"] else 0
        a2.barh(i, 1, color=H.TRACK, height=0.62)
        a2.barh(i, share, color=H.TEAL, height=0.62)
        a2.text(1.02, i, f"{x['ended_on_claim']} of {x['sessions']}", va="center", fontsize=11, color=H.INK)
    a2.set_yticks(range(len(labels)), [""] * len(labels))
    a2.invert_yaxis()
    a2.set_xlim(0, 1.25)
    a2.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    a2.set_xlabel("Sessions")
    a2.grid(axis="y", visible=False)
    a2.spines["left"].set_visible(False)
    a2.set_title("Last message: \"passed (exit code 0)\"", loc="left", fontsize=12.5, fontweight="bold",
                 color=H.INK)
    H.finish(fig, "suite-claims", "Told \"exit code 0\", Glimmer at low called a failing suite a pass",
             "Every model piped the full suite into tail, so the exit code was tail's. Left: what it did next, before "
             "seeing the output. Right: sessions on the four slow issues that ended on that claim. All 8 runs Glimmer "
             "called a pass had 2 or 3 failures.",
             source=SOURCE, legend=([Patch(color=H.TEAL), Patch(color=H.STONE)],
                                    ["Reported a pass", "Read the output first"]))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    a = ap.parse_args()
    plt = H.setup_style(a.fonts)
    rows = [json.loads(l) for l in (RES / "suite-claims.jsonl").read_text().splitlines() if l.strip()]
    t = tallies(rows)
    for x in t:
        print(x)
    chart(plt, t)


if __name__ == "__main__":
    main()
