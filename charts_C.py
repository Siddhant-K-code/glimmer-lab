"""Experiment C: is greedy decoding repeatable on Muse Glimmer 1.5, and which part of the serving stack breaks it?

    uv run --with matplotlib --with numpy python charts_C.py --fonts fonts/

Reads results/phase2/determinism.jsonl (determinism/determinism.py: the same prompt, a Wikipedia stack cut to N tokens
plus "Summarise the document above in about 150 words.", 5 times one after another and 5 times in one batch, at
temperature 0, effort low, 256 output tokens) and results/phase2/logprob_repeat.jsonl (determinism/logprob_repeat.py:
the same token window scored 3 times with prompt_logprobs, prefix caching off). Writes results/determinism-summary.json
and results/charts/determinism.svg|png.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import house as H

RES = H.HERE / "results"
CONFIGS = [("dflash-prefix", "NVFP4, DFlash on, prefix cache on (as served)"),
           ("dflash-noprefix", "NVFP4, DFlash on, prefix cache off"),
           ("nodflash-prefix", "NVFP4, DFlash off, prefix cache on"),
           ("nodflash-noprefix", "NVFP4, DFlash off, prefix cache off"),
           ("bf16-noprefix", "BF16, DFlash off, prefix cache off"),
           ("batchinv-nodflash-noprefix", "NVFP4, batch-invariant, DFlash off, prefix off"),
           ("batchinv-dflash-prefix", "NVFP4, batch-invariant, DFlash on, prefix on")]
SOURCE = "Muse Glimmer 1.5 on 1x RTX PRO 6000, vLLM 0.35; temperature 0, 5 repeats per cell, 256 output tokens"


def load(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def chart(plt, rows):
    from matplotlib.colors import LinearSegmentedColormap
    lengths = sorted({r["context"] for r in rows})
    configs = [(k, lab) for k, lab in CONFIGS if any(r["label"] == k for r in rows)]
    cmap = LinearSegmentedColormap.from_list("d", [H.TEAL_WASH, H.TEAL_LIGHT, H.TEAL_MID, H.TEAL, H.TEAL_DARK])
    fig, axes = plt.subplots(1, 2, figsize=(H.WIDTH, 0.5 * len(configs) + 2.2), sharey=True)
    for ax, mode, title in zip(axes, ("sequential", "batched"), ("One request at a time", "Five copies in one batch")):
        for i, (key, _) in enumerate(configs):
            for j, n in enumerate(lengths):
                r = next((x for x in rows if x["label"] == key and x["mode"] == mode and x["context"] == n), None)
                if r is None:
                    ax.add_patch(plt.Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, color=H.TRACK, linewidth=0))
                    continue
                d = r["distinct"]
                ax.add_patch(plt.Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, color=cmap((d - 1) / 4), linewidth=0))
                txt = str(d) if d == 1 else f"{d}  @{r['first_split']}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=10.5, fontweight="bold",
                        color=H.INK if d <= 2 else H.PAPER)
        ax.set_xlim(-0.5, len(lengths) - 0.5)
        ax.set_ylim(len(configs) - 0.5, -0.5)
        ax.set_xticks(range(len(lengths)), [f"{n // 1024}K" for n in lengths])
        ax.set_yticks(range(len(configs)), [lab for _, lab in configs])
        ax.set_title(title)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("Prompt length")
    H.finish(fig, "determinism", "One switch makes temperature 0 repeat, even in a batch",
             "Distinct outputs from 5 identical greedy requests (1 = all identical), and the output token where they "
             "first split. With vLLM's batch-invariant mode (VLLM_BATCH_INVARIANT=1) every cell is 1.", source=SOURCE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    a = ap.parse_args()
    rows = load(RES / "phase2" / "determinism.jsonl")
    lp = load(RES / "phase2" / "logprob_repeat.jsonl")
    s = {"determinism": [{k: r[k] for k in ("label", "context", "mode", "distinct", "first_split", "prompt_tokens")}
                         for r in rows],
         "logprob_repeat": lp}
    (RES / "determinism-summary.json").write_text(json.dumps(s, indent=1))
    tab = collections.defaultdict(dict)
    for r in rows:
        tab[(r["label"], r["mode"])][r["context"]] = f"{r['distinct']}/5@{r['first_split']}"
    for k, v in sorted(tab.items()):
        print(f"{k[0]:<20} {k[1]:<11}", "  ".join(f"{n // 1024}K:{x}" for n, x in sorted(v.items())))
    for r in lp:
        print(f"logprobs {r['label']:<16} len={r['length']:<6} run{r['run']}: identical {r['bit_identical']}/"
              f"{r['positions']} first_diff={r['first_diff']} top1_changes={r['top1_changes']} "
              f"max|d|={r['max_abs_diff']}")
    if rows:
        plt = H.setup_style(a.fonts)
        chart(plt, rows)


if __name__ == "__main__":
    main()
