"""Experiment F: how far the 4-bit weights and Meta's 4-bit KV recipe move Muse Glimmer 1.5's next-token
distribution, by kind of text and by position relative to the 2,048-token sliding window.

    uv run --with matplotlib --with numpy python charts_F.py --fonts fonts/

Reads results/phase2/logprobs/{bf16-kvauto,nvfp4-kvauto,nvfp4-kvnvfp4}.npz (kld/collect_logprobs.py: top-20 prompt
logprobs on the same token windows, prefix caching off, one request at a time). BF16 weights with a BF16 KV cache are
the reference. KLD(ref || test) is computed over the reference's top 20 plus one bucket for the rest (kld/compare.py),
so it is a close estimate, not the full-vocabulary value. Writes results/kld-summary.json and
results/charts/kld-{by-text,by-position}.svg|png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import house as H

sys.path.insert(0, str(H.HERE / "kld"))
from compare import kld  # noqa: E402

RES = H.HERE / "results"
REF = "bf16-kvauto"
TESTS = [("nvfp4-kvauto", "NVFP4 weights, BF16 KV cache (as served)"),
         ("nvfp4-kvfp8", "NVFP4 weights, FP8 KV cache"),
         ("nvfp4-kvnvfp4", "NVFP4 weights, NVFP4 KV cache in every layer")]
OFFSETS = [("english", 16384), ("english", 30720), ("python", 16384), ("python", 30720)]
TEXTS = [("english-2k", "English"), ("python-2k", "Python"), ("maths-2k", "Maths (LaTeX)"),
         ("toolcalls-2k", "Tool-call JSON"), ("chinese-2k", "Chinese"), ("hindi-2k", "Hindi")]
BINS = [(0, 512), (512, 2048), (2048, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]
SOURCE = "Muse Glimmer 1.5 on 1x RTX PRO 6000, vLLM 0.35; reference: BF16 weights, BF16 KV cache"


def load(label):
    p = RES / "phase2" / "logprobs" / f"{label}.npz"
    return np.load(p) if p.exists() else None


def per_position(ref, run, w):
    k = kld(ref[f"{w}/ids"], ref[f"{w}/lps"], run[f"{w}/ids"], run[f"{w}/lps"])
    top_ref, top_run = ref[f"{w}/ids"][:, 0], run[f"{w}/ids"][:, 0]
    flip = (top_ref != top_run) & (top_ref >= 0)
    return k, flip


def summarise():
    ref = load(REF)
    out = {"by_text": {}, "by_position": {}, "ppl": {}}
    if ref is None:
        return out
    windows = sorted({k.split("/")[0] for k in ref.files})
    for label, _ in [(REF, "")] + TESTS:
        run = load(label)
        if run is None:
            continue
        for w in windows:
            out["ppl"].setdefault(w, {})[label] = float(np.exp(-np.nanmean(run[f"{w}/actual"])))
        if label == REF:
            continue
        for w in windows:
            k, flip = per_position(ref, run, w)
            ok = ~np.isnan(k)
            out["by_text"].setdefault(w, {})[label] = {"kld_mean": float(k[ok].mean()),
                                                      "kld_median": float(np.median(k[ok])),
                                                      "kld_p99": float(np.percentile(k[ok], 99)),
                                                      "top1_flips": float(flip[ok].mean())}
            if w.endswith("32k"):
                rows = []
                for lo, hi in BINS:
                    sl = slice(lo, hi)
                    kk, ff = k[sl], flip[sl]
                    m = ~np.isnan(kk)
                    rows.append({"from": lo, "to": hi, "kld_mean": float(kk[m].mean()), "top1_flips": float(ff[m].mean())})
                out["by_position"].setdefault(w, {})[label] = rows
    return out


def depth_vs_content():
    """The same 2,048 tokens from 16K and 30K into the 32K windows, scored inside the window and on their own, under
    NVFP4 and BF16 (box/phase5.sh). If the NVFP4-vs-BF16 gap is as large alone as in the window, the content explains
    the growth with position; if it shrinks alone, depth does."""
    ref, run = load(REF), load("nvfp4-kvauto")
    ref_a, run_a = load("offset-bf16-kvauto"), load("offset-nvfp4-kvauto")
    out = {}
    if any(x is None for x in (ref, run, ref_a, run_a)):
        return out
    for src, a in OFFSETS:
        w, wa = f"{src}-32k", f"{src}-at{a // 1024}k-alone"
        if f"{wa}/actual" not in ref_a.files:
            continue
        sl = slice(a + 256, a + 2048)  # skip the first 256 tokens of the alone window, which have little context
        in_win = float(np.nanmean(-run[f"{w}/actual"][sl]) - np.nanmean(-ref[f"{w}/actual"][sl]))
        alone = float(np.nanmean(-run_a[f"{wa}/actual"][256:]) - np.nanmean(-ref_a[f"{wa}/actual"][256:]))
        k_in = kld(ref[f"{w}/ids"][sl], ref[f"{w}/lps"][sl], run[f"{w}/ids"][sl], run[f"{w}/lps"][sl])
        k_al = kld(ref_a[f"{wa}/ids"][256:], ref_a[f"{wa}/lps"][256:], run_a[f"{wa}/ids"][256:], run_a[f"{wa}/lps"][256:])
        out[wa] = {"nll_gap_in_window": in_win, "nll_gap_alone": alone,
                   "kld_in_window": float(np.nanmean(k_in)), "kld_alone": float(np.nanmean(k_al)),
                   "bf16_nll_in_window": float(np.nanmean(-ref[f"{w}/actual"][sl])),
                   "bf16_nll_alone": float(np.nanmean(-ref_a[f"{wa}/actual"][256:]))}
    return out


def context_benefit():
    """Per case: how much the earlier 16K or 30K tokens lower the loss on the next 1,792 tokens (alone minus in the
    window, nats per token), for BF16 and NVFP4, with block-bootstrap intervals (blocks of 64 tokens)."""
    ref, run = load(REF), load("nvfp4-kvauto")
    ref_a, run_a = load("offset-bf16-kvauto"), load("offset-nvfp4-kvauto")
    if any(x is None for x in (ref, run, ref_a, run_a)):
        return {}
    rng = np.random.default_rng(0)

    def ci(x, b=64):
        nb = len(x) // b
        blk = x[:nb * b].reshape(nb, b).mean(1)
        bs = [rng.choice(blk, nb).mean() for _ in range(4000)]
        return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    out = {}
    for src, a in OFFSETS:
        w, wa = f"{src}-32k", f"{src}-at{a // 1024}k-alone"
        sl = slice(a + 256, a + 2048)
        ben = {"bf16": -ref_a[f"{wa}/actual"][256:] + ref[f"{w}/actual"][sl],
               "nvfp4": -run_a[f"{wa}/actual"][256:] + run[f"{w}/actual"][sl]}
        out[wa] = {k: {"mean": float(v.mean()), "ci": ci(v)} for k, v in ben.items()}
        out[wa]["difference"] = {"mean": float((ben["bf16"] - ben["nvfp4"]).mean()), "ci": ci(ben["bf16"] - ben["nvfp4"])}
    return out


def chart_context(plt, cb):
    from matplotlib.patches import Patch
    if not cb:
        return
    cases = [("english-at16k-alone", "English, 16K in"), ("english-at30k-alone", "English, 30K in"),
             ("python-at16k-alone", "Python, 16K in"), ("python-at30k-alone", "Python, 30K in")]
    cases = [(k, lab) for k, lab in cases if k in cb]
    fig, ax = plt.subplots(figsize=(H.WIDTH, 4.2))
    colors = {"bf16": H.STONE, "nvfp4": H.TEAL}
    for i, (k, _) in enumerate(cases):
        for j, m in enumerate(("bf16", "nvfp4")):
            v = cb[k][m]
            x = i + (j - 0.5) * 0.36
            ax.bar(x, v["mean"], 0.34, color=colors[m])
            ax.plot([x, x], v["ci"], color=H.INK2, linewidth=1.2)
            ax.text(x, max(v["ci"][1], v["mean"]) + 0.006, f"{v['mean']:.3f}", ha="center", va="bottom",
                    fontsize=10, color=H.INK)
    ax.axhline(0, color=H.RULE, linewidth=1)
    ax.set_xticks(range(len(cases)), [lab for _, lab in cases])
    ax.set_ylabel("Loss saved by the earlier context\n(nats per token)")
    ax.grid(axis="x", visible=False)
    H.finish(fig, "kld-context", "In English, 4-bit loses most of what the long context was worth",
             "The same 1,792 tokens scored inside a 32K window and on their own: how much the earlier 16K or 30K "
             "tokens lower the loss, for BF16 and NVFP4 weights (BF16 KV cache), with 95% intervals. In Python, 4-bit "
             "keeps all of it.",
             source=SOURCE, legend=([Patch(color=colors[m]) for m in colors], ["BF16 weights", "NVFP4 weights"]))
    plt.close(fig)


def chart_text(plt, s):
    from matplotlib.patches import Patch
    rows = [(w, lab) for w, lab in TEXTS if w in s["by_text"]]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(H.WIDTH, 0.75 * len(rows) + 1.8))
    tests = [(l, lab) for l, lab in TESTS if any(l in s["by_text"][w] for w, _ in rows)]
    colors = [H.TEAL, H.TEAL_LIGHT, H.STONE][:len(tests)]
    k = len(tests)
    for j, (label, _) in enumerate(tests):
        vals = [100 * s["by_text"][w].get(label, {}).get("top1_flips", np.nan) for w, _ in rows]
        ys = [i + (j - (k - 1) / 2) * 0.8 / k for i in range(len(rows))]
        ax.barh(ys, vals, 0.78 / k, color=colors[j])
        for y, v in zip(ys, vals):
            if not np.isnan(v):
                ax.text(v + 0.1, y, f"{v:.1f}%", va="center", fontsize=10, color=H.INK)
    H.bar_axis(ax, [lab for _, lab in rows], xmax=max(5, 1.25 * max(
        100 * s["by_text"][w].get(l, {}).get("top1_flips", 0) for w, _ in rows for l, _ in tests)), pct=False)
    ax.set_xlabel("Positions where the most likely next token changes")
    H.finish(fig, "kld-by-text", "Where 4-bit changes Glimmer's mind",
             "Share of positions in a 2,048-token window where the top next token differs from BF16 weights with a "
             "BF16 cache.", source=SOURCE,
             legend=([Patch(color=c) for c in colors], [lab for _, lab in tests]))
    plt.close(fig)


def chart_position(plt, s):
    from matplotlib.lines import Line2D
    if not s["by_position"]:
        return
    fig, ax = plt.subplots(figsize=(H.WIDTH, 4.4))
    styles = {"english-32k": "-", "python-32k": "--"}
    colors = {TESTS[0][0]: H.TEAL, TESTS[1][0]: H.TEAL_LIGHT, TESTS[2][0]: H.STONE}
    for w, by in s["by_position"].items():
        for label, rows in by.items():
            ax.plot(range(len(rows)), [r["kld_mean"] for r in rows], color=colors[label], linestyle=styles.get(w, "-"),
                    linewidth=2.2, marker="o", markersize=4)
    ax.axvline(1.5, color=H.RULE, linewidth=1)
    ax.text(1.55, 0.97, " sliding window ends (2,048)", transform=ax.get_xaxis_transform(), fontsize=10,
            color=H.MUTED, va="top")
    ax.set_xticks(range(len(BINS)), [f"{lo // 1024 if lo >= 1024 else lo}{'K' if lo >= 1024 else ''}-"
                                     f"{hi // 1024}K" if hi >= 1024 else f"{lo}-{hi}" for lo, hi in BINS])
    ax.set_xlabel("Token position in a 32K window")
    ax.set_ylabel("Mean KLD vs BF16 (nats)")
    ax.grid(axis="x", visible=False)
    present = [l for l, _ in TESTS if any(l in by for by in s["by_position"].values())]
    handles = [Line2D([], [], color=colors[l], linewidth=2.2) for l in present] + \
              [Line2D([], [], color=H.INK2, linestyle=st) for st in styles.values()]
    H.finish(fig, "kld-by-position", "Does 4-bit drift grow once tokens leave the window?",
             "Mean KLD from BF16 by position, in a 32K-token English and Python window. 39 of 52 layers only see the "
             "last 2,048 tokens.", source=SOURCE,
             legend=(handles, [{"nvfp4-kvauto": "BF16 cache", "nvfp4-kvfp8": "FP8 cache",
                                "nvfp4-kvnvfp4": "NVFP4 cache"}[l] for l in present] + ["English", "Python"]))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    a = ap.parse_args()
    s = summarise()
    s["depth_vs_content"] = depth_vs_content()
    s["context_benefit"] = context_benefit()
    (RES / "kld-summary.json").write_text(json.dumps(s, indent=1))
    for w, d in s["depth_vs_content"].items():
        print(w, {k: round(v, 4) for k, v in d.items()})
    for w, by in sorted(s["by_text"].items()):
        print(w, {l: {k: round(v, 4) for k, v in d.items()} for l, d in by.items()},
              "ppl", {l: round(v, 3) for l, v in s["ppl"].get(w, {}).items()})
    for w, by in s["by_position"].items():
        for l, rows in by.items():
            print(w, l, [(r["from"], round(r["kld_mean"], 4), round(100 * r["top1_flips"], 1)) for r in rows])
    plt = H.setup_style(a.fonts)
    chart_text(plt, s)
    chart_position(plt, s)
    chart_context(plt, s["context_benefit"])


if __name__ == "__main__":
    main()
