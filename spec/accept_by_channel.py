#!/usr/bin/env python3
"""How much of Muse Glimmer 1.5's output does its DFlash-2 drafter write, split by what the model is writing?

Glimmer writes every reply as messages to recipients: private reasoning goes `to=self`, the answer `to=user`,
a tool call `to=<tool name>` with an <atem:function_calls> block. The server runs with
`--per-request-spec-decode-metrics detailed`, so each response carries the ordered accepted/proposed counts of every
verification step. Each step emits its accepted drafts plus one token from the target model, so the steps tile the
completion. With `return_token_ids` the tokens can be walked, each assigned to the channel it belongs to, and each
step credited to the channel of the tokens it emitted.

One request at a time, so the timings are clean. Sampling is the model card's (temperature 1.0, top_p 0.95,
top_k 64) unless --temperature is given.

  python3 accept_by_channel.py --url http://127.0.0.1:18000 --model-dir ~/models/NVFP4 --n 3 --out accept.jsonl
"""
import argparse
import json
import time
import urllib.request
from collections import defaultdict

FIB = "Create a file fib.py that prints the first 30 Fibonacci numbers, one per line, using an iterative loop."
WIKI_PARAGRAPH = (
    "The Moon is Earth's only natural satellite. It orbits around Earth at an average distance of 384,399 km, "
    "about 30 times Earth's diameter. The Moon's orbital period, the lunar month, is 29.5 days. The Moon is "
    "tidally locked to Earth, so one side always faces Earth. Its gravitational pull produces the tides and slowly "
    "lengthens Earth's day. The Moon is thought to have formed about 4.5 billion years ago from the debris of a "
    "giant impact between Earth and a Mars-sized body called Theia.")
TOOLS_WRITE = [{"type": "function", "function": {
    "name": "write_file", "description": "Write a file to disk, replacing it if it exists.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                   "required": ["path", "content"]}}}]
TOOLS_BASH = [{"type": "function", "function": {
    "name": "bash", "description": "Run a shell command and return its output.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]

PROMPTS = {
    "tool_write_code": ([{"role": "user", "content": FIB}], TOOLS_WRITE),
    "tool_bash": ([{"role": "user", "content": "Find the five largest Python files under src/ and show their line "
                                               "counts."}], TOOLS_BASH),
    "code": ([{"role": "user", "content": "Write a Python function parse_duration(s) that parses ISO 8601 durations "
                                          "like 'P1DT2H30M' into seconds, with a docstring and three pytest tests. "
                                          "Code only."}], None),
    "json": ([{"role": "user", "content": "Return only a JSON object with keys name, orbit_km, period_days, "
                                          "formed_years_ago and impactor, filled from this text:\n\n"
                                          + WIKI_PARAGRAPH}], None),
    "prose_en": ([{"role": "user", "content": "Write a 250-word story about a lighthouse keeper who finds a "
                                              "message in a bottle."}], None),
    "prose_zh": ([{"role": "user", "content": "用中文写一篇大约250字的故事：一位灯塔看守人在海边发现了一个漂流瓶。"}], None),
    "prose_hi": ([{"role": "user", "content": "हिंदी में लगभग 200 शब्दों की एक कहानी लिखिए: एक प्रकाशस्तंभ का "
                                              "रखवाला समुद्र किनारे एक बोतल में बंद संदेश पाता है।"}], None),
    "math": ([{"role": "user", "content": "What is 739214 × 58307? Show your working briefly, then give the "
                                          "answer."}], None),
    "copy": ([{"role": "user", "content": "Repeat the following paragraph exactly, word for word, and nothing else:"
                                          "\n\n" + WIKI_PARAGRAPH}], None),
}


def channels(tok, ids):
    """Label each generated token: reasoning, answer, commentary, tool or control (headers and special tokens).

    Generation starts right after '<|start|>assistant', so the first tokens are a header such as ' to=self'."""
    labels = []
    state, header = "header", ""
    for t in ids:
        piece = tok.decode([t])
        if piece == "<|start|>":
            state, header = "header", ""
            labels.append("control")
        elif piece == "<|message|>":
            r = header.split("to=")[-1].strip() if "to=" in header else ""
            state = {"self": "reasoning", "user": "answer", "commentary": "commentary"}.get(r, "tool" if r else "answer")
            labels.append("control")
        elif piece in ("<|eom|>", "<|eot|>", "<|end_of_text|>"):
            state = "after"
            labels.append("control")
        elif state == "header":
            header += piece
            labels.append("control")
        elif state == "after":
            labels.append("control")
        else:
            labels.append(state)
    return labels


def rle(labels):
    """Run-length encoding of the channel labels, to keep each record small."""
    out = []
    for lab in labels:
        if out and out[-1][0] == lab:
            out[-1][1] += 1
        else:
            out.append([lab, 1])
    return out


def find_steps(obj):
    """Find the per-step accepted/proposed arrays wherever this vLLM build put them."""
    m = (obj.get("metrics") or {}).get("speculative_decoding") or obj.get("speculative_decoding") or {}
    acc = m.get("per_step_accepted") or m.get("accepted") or m.get("accepted_per_step")
    prop = m.get("per_step_drafted") or m.get("proposed") or m.get("proposed_per_step")
    return m, acc, prop


def run_one(url, body, timeout=1800):
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return out, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--model", default="muse-glimmer-1.5")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    ap.add_argument("--efforts", default="low,xhigh")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--label", default="dflash15")
    ap.add_argument("--out", default="accept.jsonl")
    ap.add_argument("--show-first", action="store_true", help="print the first raw response's metrics and exit")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    with open(a.out, "a") as fh:
        for i in range(a.n):
            for effort in a.efforts.split(","):
                for name in a.prompts.split(","):
                    msgs, tools = PROMPTS[name]
                    body = {"model": a.model, "messages": msgs, "max_tokens": a.max_tokens,
                            "return_token_ids": True, "chat_template_kwargs": {"reasoning_effort": effort}}
                    if a.temperature is None:
                        body.update(temperature=1.0, top_p=0.95, top_k=64)
                    else:
                        body.update(temperature=a.temperature)
                    if tools:
                        body.update(tools=tools, tool_choice="auto")
                    out, secs = run_one(a.url, body)
                    ch = out["choices"][0]
                    if a.show_first:
                        print(json.dumps({k: v for k, v in out.items() if k != "choices"}, indent=1)[:4000])
                        print(json.dumps({k: v for k, v in ch.items() if k not in ("token_ids", "message")})[:2000])
                        return
                    ids = ch.get("token_ids") or []
                    labels = channels(tok, ids)
                    m, acc, prop = find_steps(out)
                    if acc is None and find_steps(ch)[1] is not None:
                        m, acc, prop = find_steps(ch)
                    per = defaultdict(lambda: {"tokens": 0, "steps": 0, "accepted": 0, "proposed": 0})
                    for lab in labels:
                        per[lab]["tokens"] += 1
                    # vLLM 0.35 counts every emitted token in a step (accepted drafts + 1); whatever the steps do not cover
                    # comes first, from the prefill.
                    pos = max(0, len(ids) - sum(x + 1 for x in (acc or [])))
                    for k in range(len(acc or [])):
                        emitted = acc[k] + 1
                        span = labels[pos:pos + emitted] or labels[-1:]
                        lab = max(set(span), key=span.count)
                        per[lab]["steps"] += 1
                        per[lab]["accepted"] += acc[k]
                        per[lab]["proposed"] += prop[k] if prop else 0
                        pos += emitted
                    rec = {"label": a.label, "prompt": name, "effort": effort, "i": i, "secs": round(secs, 3),
                           "completion_tokens": out.get("usage", {}).get("completion_tokens"),
                           "n_ids": len(ids), "steps_tokens_covered": pos, "summary": {k: v for k, v in m.items()
                           if not isinstance(v, list)}, "per_channel": per,
                           "per_step_accepted": acc, "labels_rle": rle(labels),
                           "finish": ch.get("finish_reason"),
                           "answer_head": ((ch.get("message") or {}).get("content") or "")[:160]}
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    tot_acc = sum(v["accepted"] for v in per.values())
                    tot_steps = sum(v["steps"] for v in per.values())
                    print(f"{name:<16} {effort:<6} {rec['completion_tokens']:>6} tok {secs:6.1f}s "
                          f"{rec['completion_tokens'] / max(secs, 1e-6):6.1f} tok/s  tokens/step "
                          f"{(tot_acc + tot_steps) / max(tot_steps, 1):.2f}  " + "  ".join(
                              f"{k}:{(v['accepted'] + v['steps']) / max(v['steps'], 1):.2f}" for k, v in per.items()
                              if v["steps"]), flush=True)


if __name__ == "__main__":
    main()
