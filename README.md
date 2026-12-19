# glimmer-lab

Experiments on [Muse Glimmer 1.5](https://huggingface.co/collections/meta-models/muse-glimmer-15) (30B dense, Apache 2.0), served by vLLM on one rented NVIDIA RTX PRO 6000 (96 GB) the day after release: Meta's NVFP4 checkpoint with the DFlash-2 drafter, and the BF16 checkpoint as the reference. Same card, harnesses and tasks as [qwen-lab](https://github.com/Siddhant-K-code/qwen-lab), so the two read side by side.

Write-up: [Learnings from self-hosting Muse Glimmer: it kept pace with Sonnet](https://siddhantkhare.com/writing/self-hosting-muse-glimmer). Full numbers: [REPORT.md](REPORT.md).

![At xhigh, the answer is a copy of a private draft](results/charts/copy-overlap.png)

## What it found

| | Question | Answer |
|---|---|---|
| D | Why does the DFlash-2 drafter predict a story sampled at temperature 1.0, 15 tokens at a time? | At xhigh Glimmer writes the answer in its private reasoning first, often several times, and copies the last draft out: 95 to 100% of every xhigh story's 8-word runs are already in the reasoning. The drafter predicts the copy at 15.0 to 15.6 tokens per 16-token step. Greedy decode is 5.1 times as fast with the drafter overall, from 2.5x on text written fresh to 9.3x on a copy. Asking for a word count is what turns the copying on. Under load the drafter costs throughput: 0.45 times at 32 requests at once. |
| H | Does it hit a requested length? | At high and xhigh, exactly: all 24 English stories of 100, 250 and 500 words. At low, 5 of 12, and one "500-word story" ran to 831. It numbers every word of its draft in private ("For(1) thirty-one(2) years,(3) ...", or "1 बुधिया / 2 नाम" in Hindi), then trims and counts again. |
| A | How does it do as the model behind Claude Code, at low and xhigh? | Level with Sonnet within noise: 28% (low) and 25% (xhigh) of the hidden fix tests recovered, against Sonnet's 25% and Qwen4's best 23%. Low matches xhigh with half the turns and under a third of the input tokens. Its first thought is "Explore repo." whatever Claude Code's prompt says, and when its tests end green it has recovered 3.5 times as much as when they do not (Qwen4: no difference). vLLM drops the notes it writes before tool calls; giving them back changes nothing measurable. At low it told the user a failing suite had passed, on `tail`'s exit code, in 10 of its 24 sessions on the four issues whose suite outlasts Claude Code's 120 s limit; Sonnet and Qwen4 never did. |
| B | Does it keep polling a background task, the way Qwen4 did ([QwenLM/Qwen4#16](https://github.com/QwenLM/Qwen4/issues/16))? | Yes, the same way: it repeats "I should wait" from its history in 305 of 360 replies and then checks anyway in all 305. The same one-line nudge fixes it (159 of 160). |
| E | What does the number in "Reasoning strength: N." do? | Thinking grows fivefold from 8 to 512 and no further. Above 999 the number is several tokens and stops acting as a value: strength 10,000 thinks less than medium (32). |
| C | Is greedy decoding repeatable, and what breaks it? | One request at a time with the drafter off: token for token, up to 128K. The drafter makes the first request differ from the repeats. Any batch gives five outputs from five copies, within 13 to 20 tokens with NVFP4 weights and 41 to 182 with BF16. `VLLM_BATCH_INVARIANT=1` makes every case repeat, batched or not, and the drafter exactly lossless, at half the throughput. |
| G | Can it count the articles in a 131K-token stack with no titles? | Yes, 10 times of 10 (sampled, at low and xhigh), naming all eight in order. Qwen4 said five or six. |
| F | How far do the 4-bit weights move the next-token distribution, by text and depth? | The top token changes at 13% of Chinese positions, 10% of English and Python, 2% of maths and tool JSON. In English, 4-bit weights lose most of what a long context is worth (0.006 against BF16's 0.072 nats per token at 16K); in Python they do not. An FP8 KV cache adds almost nothing; NVFP4 in every layer takes 32K-token English perplexity from 10.5 to 11.6 (BF16: 9.3). |

## Files

| File | What it does |
|---|---|
| `box/setup.sh`, `box/push.sh` | Build the box from scratch: `push.sh <host>` copies what the box runs to `~/lab` in the layout its scripts expect; `setup.sh` installs `python3.12-dev` and `cuda-compat-13-2`, uv with the Hugging Face CLI and LLMTraceFX, vLLM 0.35.0 and FlashInfer's prebuilt kernels, patches in `box/vllm-pr75696/muse_glimmer.py`, and downloads the three checkpoints at the revisions used here. |
| `box/vllm-pr75696/`, `box/vllm-0.35.0-stock-*.py` | `muse_glimmer.py` from vllm-project/vllm#75696 as served, and the release's own model file and Glimmer reasoning and tool parsers, for diffing. |
| `box/serve.sh` | Starts vLLM on the box: NVFP4 or BF16 weights, KV-cache dtype, DFlash-2 on or off, prefix caching on or off, from environment variables. Needs `muse_glimmer.py` from vllm-project/vllm#75696 and NVIDIA's CUDA 13.2 forward-compatibility library on driver 580. |
| `box/phase2.sh` to `box/phase8.sh` | The server-side runs, each a sequence of server restarts and collectors, in the order they ran. |
| `box/muse_glimmer_notes.py` | vLLM tool-parser plugin that returns Glimmer's commentary notes instead of dropping them (`TOOL_PARSER=muse_glimmer_notes box/serve.sh`). |
| `agentic/` | Experiment A. `effort_proxy.py` maps the model name onto Glimmer's reasoning effort and logs every request; `run_task.sh`, `run_arms.sh` and `run_matrix.sh` run and grade the tasks; `real_lib.sh` and `real-*/` hold each issue's commits and hidden tests; `noop_floor.sh` and `floor_tests.sh` grade the untouched parent commits; `import_all.py` and `proof.py` import every session into agent-strace and read what it proved; `capture_first_request.sh`, `cc_replay.py` and `notools_raw.py` replay Claude Code's first request with parts removed; `thinking_copy.py` measures how much thinking is copied from earlier context; `suite_claims.py` checks what each session said about the test suite against what pytest printed, and `full_suite_floor.sh` runs the whole suite at each parent commit. |
| `analyze_A.py`, `bg_polls.py`, `charts_A.py`, `analyze_notes.py` | Summaries and charts for A; `analyze_notes.py` compares the notes-returned rerun with the stock arm. |
| `results/environment/` | The box: `box.txt` (hardware, driver, CUDA packages), `pip-freeze.txt` and `vllm-install.log` (the venv), the apt and download logs, `models.txt` (the revision and hash of every downloaded file) and `model-config/` (every checkpoint file except the weights and tokenizer). |
| `results/` | Everything the runs wrote. `phase2/` is the box's own output directory (collector JSONL, raw logprobs, the phase logs), `ltfx-box/` the LLMTraceFX packs and runs, `strength/box-logs/` the strength sweep's server-side logs; `agentic/` holds every Glimmer session (transcript, agent-strace trace, diff, grade), `imported/` the same for the Qwen4 and Sonnet sessions from earlier studies, `fullsuite-outputs/` the full-suite output files Claude Code kept, `fullsuite-floor/` and `floor-pytest/` the untouched parent commits; the `*-summary.json` files are what the REPORT quotes. |
| `logs/` | `box-serve/` has every vLLM server log from the box, one per start; the rest are the laptop-side matrix and rerun logs. |
| `polling/` | Experiment B, unchanged from qwen-lab. |
| `strength/` | Experiment E. `run_strength.py` sends problems with exact answers at any strength N; `numbers_summary.py` compares each N with 512 per problem. |
| `determinism/` | Experiments C and G. `determinism.py` repeats one greedy request one at a time and in a batch; `logprob_repeat.py` compares prompt logprobs bit for bit; `count_articles.py` asks for the summary and the article count of a 131K-token stack; `hay.py` builds the Wikipedia stack. |
| `spec/` | Experiments D and H. `accept_by_channel.py` labels each speculative step with the channel it fell in; `copy_check.py` measures how much of each answer is already in the reasoning; `length_check.py` asks for set lengths at each effort. |
| `kld/` | Experiment F. `collect_logprobs.py` records top-20 prompt logprobs on fixed token windows; `compare.py` computes KL divergence and top-token changes against BF16; `texts.py` builds the windows. |
| `charts_*.py`, `house.py`, `styles/theme.json` | Draw `results/charts/`. |

## Run it

Tested on one RTX PRO 6000 Blackwell Workstation (96 GB, driver 580 with `cuda-compat-13-2`) on a CloudRift VM, with vLLM 0.35.0 from PyPI and `vllm/model_executor/models/muse_glimmer.py` replaced by the one in vllm-project/vllm#75696.

```bash
# once, from the laptop: copy the box scripts over and build the box (about 80 GB of downloads)
box/push.sh glimmer && ssh glimmer 'bash ~/lab/box/setup.sh'
ssh -N -L 18001:127.0.0.1:18000 glimmer &           # the tunnel the laptop-side scripts use
# on the box
CKPT=NVFP4 DFLASH=1 PREFIX=1 ~/lab/box/serve.sh      # the as-served configuration, port 18000
# on the laptop, with a tunnel from localhost:18001 to the box's port 18000
uv run -q --with aiohttp python agentic/effort_proxy.py --upstream http://127.0.0.1:18001 --port 4100 --log results/proxy.jsonl &
agentic/run_matrix.sh                                  # experiment A
uv run --with matplotlib --with numpy python charts_D.py --fonts fonts/   # and the other charts_*.py
```

`fonts/` holds [Source Sans 3](https://github.com/adobe-fonts/source-sans); download it, it is not committed. Wikipedia text is fetched at run time and not committed. Every agent transcript, trace and raw logprob file from the study is committed under `results/`, so each number in the REPORT can be recomputed without the GPU.

## Limits

- Small samples: three seeds per issue behind Claude Code, 20 replies per polling point, two samples per problem per strength, three to four per cell in D and H.
- One card, one vLLM build (0.35.0 with one model file from an open PR), one serving recipe. Meta's own 4-bit KV-cache recipe (`nvfp4_swa_fp8`) is not in this build.
- The per-task speed numbers are greedy and one request at a time; throughput under load was measured on one kind of prompt (fresh prose at low effort).
- The exit-code claims depend on the full suite outlasting Claude Code's 120 s Bash limit, which it did on the laptop that ran the agents.
- The polling test is one synthetic conversation from one bug report.
- KLD is over the reference's top 20 tokens plus a tail bucket, on one window per text.

## License

The code in this repository is under the MIT License. Muse Glimmer 1.5's weights are not included; they are on Hugging Face under Apache 2.0. `synthetic.py` is Suaroman's, from [QwenLM/Qwen4#16](https://github.com/QwenLM/Qwen4/issues/16); it is downloaded, not committed.
