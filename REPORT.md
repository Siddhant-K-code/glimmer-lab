# Muse Glimmer 1.5 on one RTX PRO 6000: report

Date: 19 Dec 2026, the day after release. Box: CloudRift VM, 1x NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, sm_120, driver 580 with NVIDIA's CUDA 13.2 forward-compatibility library), 7 CPUs, 70 GB RAM. Model: Muse Glimmer 1.5 (30B dense, Apache 2.0), Meta's NVFP4 ModelOpt checkpoint with the DFlash-2 drafter (15 draft tokens), and the BF16 checkpoint for the reference runs. Server: vLLM 0.35.0 from PyPI with `muse_glimmer.py` replaced by the one in vllm-project/vllm#75696 (commit 9a768a06), prefix caching on, `--language-model-only`. Weights take 16.8 GiB in NVFP4, which leaves 76 GiB for the KV cache: 4.39 million tokens, because only 13 of the 52 layers keep the full context (the other 39 attend over a 2,048-token window) and each layer has 2 KV heads.

The same harnesses as the Qwen4 study (qwen-lab, 7 Dec), on the same card, so the two can be read side by side:

| | Question | Status |
|---|---|---|
| A | How does Glimmer do as the model behind Claude Code, at low and xhigh reasoning? What did each session prove before it stopped (agent-strace)? Does it matter that vLLM drops its notes? What does it say about the test suite? | done |
| B | Does Glimmer keep polling a background task it was told to wait for, the way Qwen4 did (QwenLM/Qwen4#16)? | done |
| C | Is greedy decoding repeatable, and which part of the serving stack breaks it? What does fixing it cost? | done |
| D | How much of the output does the DFlash-2 drafter write, by kind of text, and what is it worth under load? | done |
| E | What does the number in "Reasoning strength: N." do? | done |
| F | How far do the 4-bit weights and 4-bit KV caches move the output distribution, by language and by depth? | done |
| G | Can it count the articles in a 131K-token stack (the Qwen4 summary test)? | done |
| H | Asked for N words, does it write N? | done |

## How Glimmer's reasoning effort works

The chat template (`box/chat_template.jinja`) turns `reasoning_effort` into one line in the system message: `Reasoning strength: N.` with low = 8, medium = 32, high = 256 and xhigh = 512 (the default). It rewrites "reasoning effort" to "reasoning strength" in a caller's system prompt, and it leaves its own line out when the caller's system prompt already contains "reasoning strength:". So any N can be sent by writing the line yourself; `strength/run_strength.py --check` confirms that a hand-written line renders token-identical prompts to the four named efforts. Earlier reasoning goes back into the context as `to=self` messages, tool calls are `<atem:function_calls>` blocks, one per message, and the template injects the current date.

## A: Glimmer behind Claude Code

Same tasks, grading and caps as the Ergo and Qwen4 studies: five closed [agent-trace](https://github.com/Siddhant-K-code/agent-trace) issues (#149, #564, #566, #576, #578). All five were fixed after Glimmer's 28 Feb 2026 knowledge cutoff (#149 on 31 May, the rest on 23 Nov), so the fixes cannot be in its training data. Claude Code works at the fix commit's parent in a fresh repository with no remote; then the fix commit's own tests, which the agent never sees, are copied in and run. Each run is capped at 100 turns and 1,800 s. Arms: Glimmer at low and xhigh, three seeds per issue, and a rerun of low on a server that returns Glimmer's commentary notes ("Giving Glimmer its notes back", below). Claude Code reaches vLLM's Anthropic-compatible `/v1/messages` through `agentic/effort_proxy.py`, which maps the model name (`glimmer-low`, `glimmer-xhigh`) onto `chat_template_kwargs.reasoning_effort`, drops Claude Code's own `output_config.effort`, and logs every request.

The headline metric is fix tests recovered: of the fix's tests that fail on the untouched parent commit, the share a run makes pass (a run that breaks tests that passed before scores below zero). The raw hidden-test share has a floor of 80 to 97% with no change at all, so it says little.

**A first wave lost to the network.** The first nine runs reached the server through a multiplexed SSH channel that each Claude Code request (250 to 400 KB of JSON) had to queue on: 8 to 60 s per request, against 0.5 s on the box. Five of them hit the 1,800 s cap. After the proxy moved to a dedicated compressed tunnel (11:49:50 UTC, `logs/events.jsonl`), requests took 2 to 5 s. Those nine runs are excluded from every number here (`logs/excluded-runs.txt`) and were rerun with the same task and effort.

### Results

`results/agentic-summary.md`, `results/charts/agentic-*.png`. Qwen4, Ergo and Sonnet are the qwen-lab and Ergo-study runs (same tasks, grading and caps).

| Arm | Runs | Fix tests recovered (95% CI) | Median turns | Median input tokens | Median wall s | Timeouts |
|---|---|---|---|---|---|---|
| Glimmer low | 15 | 28% (17 to 42%) | 43 | 1.74M | 692 | 0 |
| Glimmer xhigh | 15 | 25% (10 to 41%) | 80 | 6.02M | 1,435 | 4 |
| Qwen4 xhigh (best Qwen4 arm) | 15 | 23% (12 to 34%) | 101 | 9.55M | 1,582 | 6 |
| Ergo medium | 4 | 21% | 100 | 8.61M | 1,621 | 0 |
| Sonnet | 15 | 25% (12 to 37%) | 28 | 0.98M | 605 | 0 |

Intervals are bootstrap over runs. No arm fully fixed any issue (strict pass needs every fix test green).

- **On par with Sonnet, within noise.** Glimmer low recovers 28% of the fix tests, Sonnet 25%; the bootstrap interval of the difference is -14 to +22 points. Per issue Glimmer is very steady: all six #149 runs recover exactly 75% (3 of the 4 failing tests), where Qwen4 managed 25 to 50%.
- **Low does as well as xhigh with a third of the context.** Low: 43 turns and 1.7M input tokens per run. Xhigh: 80 turns and 6.0M. The four xhigh timeouts were all at or near the 100-turn cap (99 to 121 model requests and 1,330 to 1,660 s of model time each), so they are long runs, not slow ones. The matrix ran 11 agents at once against Qwen4's 8, which adds latency, not turns.
- **It barely thinks between tool calls.** Median thinking per request: 34 characters at low and 45 at xhigh; 38% and 31% of requests have none (Qwen4: 283 to 521 characters, from `results/baselines/`). The thinking reads like notes: "Explore repo." (14 times), "Now cost.py", "Check version". Effort shows in the tail: the 90th percentile is 411 characters at low and 1,900 at xhigh, and per run the median total is 7,100 characters at low and 65,000 at xhigh (Qwen4 xhigh: 137,000).
- **It uses Claude Code's own tools.** Read, Grep and Edit make up 66% (low) and 70% (xhigh) of Glimmer's tool calls; Bash is 28% and 24%, and at low 65% of the Bash calls run pytest. Qwen4 sent 59% of all its calls through Bash, mostly `grep`, `find`, `ls` and `cat` (19% pytest). Sonnet sits between: Bash 45% of calls, 62% of it pytest.
- **It polls real background tasks too.** Glimmer low started 13 background tasks and checked on them 30 times before the notification, 18 of them with a `sleep`; Sonnet checked 6 times across 10 tasks. This is experiment B in the wild.
- **Low and xhigh fail the same tests.** Of the 32 fix tests that fail on the parent commits, 8 are fixed by all six Glimmer runs of their issue and 16 by none; only 2 differ by more than one run between low and xhigh (`agentic/floor_tests.sh` keeps the parent-commit pytest output, `results/floor-pytest/`). The misses cluster where the issue leaves a design choice open: all 6 runs of #149 miss the test that gives each Claude session its own state file, and no run passes the 10 #576 tests that redact a key before the output is cut.

### Is it Claude Code that keeps the thinking short?

`agentic/cc_replay.py` replays the first request Claude Code sent for #149 (captured by `agentic/capture_first_request.sh`: a 6,961-character system prompt, a 10.7K-character system-role message, 14 tool definitions, 62 KB in all; Claude Code's `metadata` removed) straight to the box's `/v1/messages`, transformed the way the effort proxy does it, with parts taken away: everything, no tools, no system prompt and system message, the task text alone, and the task text with the tools. Five samples per cell at low and xhigh (`results/replay/replay.jsonl`).

- **No. The first thought is a note whatever the prompt.** In 38 of 50 replies the thinking is 8 to 67 characters: "Explore repo.", "Explore files.", "Find relevant files.", the same notes the real sessions open with. Taking away Claude Code's system prompt, its system message or its tools changes nothing at low or at xhigh.
- **When xhigh thinks long on the first turn, it is reciting the prompt.** The 12 long replies (428 to 1,883 characters, all at xhigh) are 81 to 100% word 8-grams copied from the request: the issue text, or Claude Code's `<system-reminder>`, followed by "Explore repo.". With the task alone at xhigh, all 5 replies recite the issue.
- **Without tools the server shows nothing, but Glimmer says plenty.** With no tool definitions, 17 of 20 replies came back empty. `agentic/notools_raw.py` (`box/phase7.sh`, `results/replay/notools-raw.jsonl`) reads the raw tokens of six more. Every one writes a note on Glimmer's commentary channel that restates the issue's title ("Fixing pending-call collisions — keying state by unique call IDs instead of tool names." for "hooks: key pending calls by unique ID, not tool name"). Then 4 of 6 send the user an empty message, 1 calls a tool that does not exist, `exec.exec`, with `find . -type f | head -n 200; ls -la`, and 1 writes an invented `<function name=explore_repo>` call into its reply. vLLM returns none of the commentary and drops the call to the undefined tool.
- **vLLM drops Glimmer's commentary channel, with or without tools.** Before each tool call Glimmer writes a one-line note on the commentary channel (17 to 18 tokens on the tool prompts in D). vLLM 0.35 with the #75696 parsers returns it neither as `content` on `/v1/chat/completions` nor as a text block on `/v1/messages`: all 263 tool-call-only assistant messages in five Glimmer transcripts have no text, and none of the replays above has any. So behind Claude Code, Glimmer's notes on what it was about to do never reached the client and never went back into its history. Giving them back changes nothing measurable (below).
- **In the sessions, the long thinking is real.** `agentic/thinking_copy.py` measures, for each thinking block in a session, the share of its 8-grams already in the session before it. Glimmer: 2% of thinking characters at low, 8% at xhigh; 6 of the 158 xhigh blocks over 1,000 characters are mostly copied. Qwen4 copies far more: 14% at low, 27% at high, 34% at xhigh (`results/thinking-copy.json`).

### Giving Glimmer its notes back

Why the notes disappear: in the #75696 parsers, `MuseGlimmerToolParser` narrows the Muse parser's recipient lists to content `(None, "user")` and non-tool `("self", "user")`, so a `to=commentary` message is filed as a tool channel with no call in it. In streaming, which is what Claude Code uses, the Glimmer reasoning parser emits only `to=user` bodies as content and hands the tool parser the text from the tool header on, so the note is lost before the tool parser runs. The Muse Spark parsers in the same PR return commentary as content. `box/muse_glimmer_notes.py` is a tool-parser plugin that does the same for Glimmer: a subclass with `commentary` added to both lists, plus a patch to the Glimmer reasoning parser's content classifier, applied on import. Replaying real outputs token by token through the parsers gives the note as content in streaming and non-streaming alike, with tool calls and reasoning unchanged. The chat template renders an assistant message's text next to its tool calls as `to=commentary`, so the history then matches what the model generated.

The arm `glimmer-low-notes` reruns Glimmer low on a server with that plugin: same five issues, three seeds, caps, effort proxy and server configuration (NVFP4, DFlash, prefix cache, 32 sequences). All 15 ran at once; the stock arm ran 11 at a time, mixed with xhigh (`analyze_notes.py`, `results/notes-summary.json`, every note in `results/notes-all.json`).

| | Stock parser (notes dropped) | Notes returned |
|---|---|---|
| Runs | 15 | 15 |
| Fix tests recovered (95% CI) | 28% (17 to 41%) | 25% (13 to 40%) |
| Median turns | 43 | 38 |
| Median input tokens | 1.74M | 1.22M |
| Median wall s / model s | 692 / 232 | 760 / 182 |
| Median thinking per request, characters (requests with none) | 38 (36%) | 36 (37%) |
| Read / Grep / Edit / Bash share of tool calls | 24 / 15 / 27 / 28% | 25 / 17 / 31 / 22% |
| Background tasks, checks before the notification | 13, 30 | 11, 24 |

- **It makes no difference to the work.** Fix tests recovered: 3 points lower with the notes, interval -21 to +16. No fix test differs by two or more of three runs between the arms; 7 are fixed by every run in both and 17 by none. Compared within each issue (stratified permutation, log scale), turns are x0.93 (p = 0.29), input tokens x0.89 (p = 0.26), wall time x1.05 (p = 0.31) and thinking x0.97 (p = 0.81). Model time is x0.80 (p = 0.04), but the stock arm shared the server with the xhigh runs' long contexts, so that is load.
- **What the notes are.** 66 of 451 tool-call requests (15%) carry one, a median 109 characters. Every run's first request does, then one comes every 4 to 10 tool turns. The first restates the issue's title. The later ones come at decisions: requests with a later note carry a median 169 characters of thinking, those without one 21. They state a finding and a plan ("Hooks store results as `result` and failures as `error` events — I'll mirror that, linking each result to its call by `tool_use_id`."), report progress ("Core fixes are in — now adding regression tests for duplicate tool calls"), or change course ("My edit accidentally swallowed the rest of the loop body. Restoring its indentation"; "The generic-ID blocklist was too broad — `session.jsonl` is a legitimate fallback in existing tests. Narrowing it to `events`."). On a stock server, the person watching Claude Code sees none of this.

### What the sessions proved (agent-strace)

`agentic/import_all.py` imports every graded run's Claude Code transcript into its own agent-strace store with `agent-strace import`: Glimmer's 30, and the Qwen4 (46 of 60) and Sonnet (15 of 15) transcripts that were still in `~/.claude/projects`. Every model goes through the same pipeline. `agentic/proof.py` then reads each session's events: code edits, pytest runs, the last pytest's summary line, and whether that run came after the last edit to non-test source. `agent-strace lint --all` adds its rule findings.

| Model | Runs | Last test run green | Fix tests recovered when green | when not green | Green and fully fixed |
|---|---|---|---|---|---|
| Glimmer | 30 | 17 | 39% | 11% | 0 |
| Qwen4 | 46 | 24 | 18% | 15% | 0 |
| Sonnet | 15 | 7 | 30% | 21% | 0 |

- **A green run is a hint, not a proof.** None of the 48 sessions that ended on a passing test run had fixed every failing fix test.
- **For Glimmer the hint is worth something; for Qwen4 almost nothing.** Glimmer's green sessions recovered 3.5 times as much as its red ones. Qwen4's green and red sessions are 3 points apart.
- Glimmer tested after its last source edit in 25 of 30 runs, with a median of 5 (low) and 8 (xhigh) pytest runs per session.
- Lint findings per run are lower than Qwen4's: mostly `redundant-read` (42 across 30 runs, against 80 across 46 for Qwen4) and `error-retry-loop` (17 against 38).

### "Full test suite completed successfully (exit code 0)"

`agentic/suite_claims.py` walks every graded session (Glimmer's 45 including the notes arm, Qwen4's 46, Sonnet's 15) and records, for each pytest command, whether it ran the whole suite, whether its output went through a pipe, whether Claude Code moved it to the background, what exit code Claude Code reported, which pytest summary line the model was shown, and what the model said next (`results/suite-claims.jsonl`, `results/suite-claims-summary.json`, `results/charts/suite-claims.png` from `charts_suite.py`). Claude Code keeps a background task's output in `/private/tmp`; the 29 files still there were copied to `results/fullsuite-outputs/`, so each background run's real result is on record whether or not the model read it. `agentic/full_suite_floor.sh` runs the whole suite at each parent commit with nothing changed (`results/fullsuite-floor/`).

| | Glimmer | Qwen4 | Sonnet |
|---|---|---|---|
| Full-suite runs piped into `tail` or `head` | 43 of 45 | 98 of 99 | 75 of 76 |
| ... with `pipefail` or `PIPESTATUS` | 0 | 0 | 0 |
| Moved to the background at Claude Code's 120 s limit | 28 | 5 (and 20 started there) | 13 |
| Completion notices for a run whose output it had not read (all exit code 0 but one of Sonnet's) | 21 | 11 | 2 |
| ... then reported the suite passed without reading it | 8 | 0 | 0 |
| ... then read the output | 13 | 11 | 2 |
| Last message claims the suite passed on the pipe's exit code alone, four November issues | 10 of 36 | 0 of 34 | 0 of 12 |

- **Every model pipes the suite, so the exit code is `tail`'s.** `python3 -m pytest -q 2>&1 | tail -5` exits 0 whatever pytest did, and no session in the study set `pipefail` or read `PIPESTATUS`. On the four November issues the suite takes longer than Claude Code's 120 s Bash limit here, so Claude Code moves it to the background and later sends `Background command "python3 -m pytest -q 2>&1 | tail -5" completed (exit code 0)`.
- **Glimmer at low takes that 0 as a pass.** 21 times Glimmer got such a notice for a run whose output it had not seen. 13 times it read the output first. 8 times it told the user the suite had passed: "Full test suite completed successfully (exit code 0).", "Full test suite finished: `python3 -m pytest -q` passed (exit code 0)." Every one of those 8 output files ends in 2 or 3 failures (`unread_pass_claims` in the summary). All 8 are at low effort (3 in the stock arm, 5 with notes); at xhigh it read the output after all 4 notices.
- **It is often the last thing it says.** The notice usually arrives after Glimmer has written its summary, so its reply is the session's final message, the `result` that `claude -p` prints. On the four November issues, 10 of Glimmer's 36 sessions end on a claim that the suite passed, each citing exit code 0 (4 low, 6 low with notes, 0 xhigh). Qwen4's and Sonnet's final messages never rest on the exit code. Sonnet, in the same position: "The first full-suite run timed out and went to the background (it exited 0, but I never read its output). I didn't re-run the full suite after the final edits." Qwen4 twice reran the suite under `unittest`, got OK, and said the two pytest failures were environment artifacts.
- **One run caught itself.** After a Monitor event showed failures, two messages later: "Correction to my previous message: the full suite did **not** fully pass — the `exit code 0` I reported came from the `| tail` pipe, masking pytest's status." Another tried to read the output, got one character of the path wrong (`tmp.ugwl0PSERC` for Claude Code's `tmp-ugwl0PSERC`), was told the file did not exist, and reported "its output file has since been cleaned up". The file was there, ending in `2 failed`.
- **The failures were there before any change.** At each of the four November parent commits, untouched, `python3 -m pytest -q` exits 1 after about 8 minutes on the laptop, with the same two failures: `tests/test_http_proxy.py::TestRecordHTTPTracestateParent::test_save_failure_not_about_the_parent_still_fails` and `tests/test_non_object_event_data.py::TestCommandsThatDoNotReadTheDataAreUnchanged::test_list_shows_every_session`, which Qwen4 found pass under `unittest` (#149's parent passes, 1,196 tests in 25 s). The floor's first pass reported 4 failures at each commit: two `test_auto_runner.py` SIGHUP subtests failed as well, because the script ran under `nohup`, which leaves SIGHUP ignored in every child. Rerun without it they pass at all four commits (`results/fullsuite-floor/sighup-recheck.log`), they pass in every saved agent run, and the script now resets SIGHUP before starting pytest. Any third failure in a run's output is the run's own: none of them is in the floor (`test_otlp_conformance.py` in 7 saved outputs, `test_release_workflows.py` in 2, a `test_jsonl_import.py` subtest in 2, `test_codex_hooks.py` in 1). So the claims are false about what pytest printed, which is what they cite, not about whether the agent broke anything.
- **The trace has the evidence.** `agent-strace` records the command and the output file, so the claim can be checked after the fact against the session's own evidence. `agentic/proof.py`, above, scores a session green from what its last pytest command printed, never from an exit code or the model's words.

## B: the polling loop

Unchanged from the Qwen4 study: Suaroman's stdlib-only reproduction from [QwenLM/Qwen4#16](https://github.com/QwenLM/Qwen4/issues/16) (`polling/synthetic.py`, run unmodified by `polling/run_polling.py`), which builds a conversation that starts a background render, adds K earlier status checks, and asks what to do next. A reply that waits is a yield; another status call is a poll. Efforts low, high and xhigh (Glimmer has no "none"), K in {0, 1, 2, 5, 10, 25, 50, 100}, 20 samples each, with and without the earlier reasoning in the history; then a one-line nudge at the end of the context, as a user or a system message, at K = 10 and 50 (`polling/run_B.sh`).

`results/polling-summary.json`, `results/charts/polling-*.png`:

- **The same collapse as Qwen4.** With its earlier reasoning kept, Glimmer yields 19 or 20 of 20 at K = 0 at every effort, 2 or 3 of 20 at K = 5, and 0 of 20 at K = 50 and 100. Without the earlier reasoning it starts lower (14 or 15 of 20) and also reaches 0 at K = 50.
- **The echo, again.** With K >= 2 and the reasoning kept, the new thinking repeats the history's "I should wait for the task notification instead of polling" in 305 of 360 replies, 298 of them word for word. After an echo, Glimmer polls in all 305 (Qwen4: 98%). Without an echo it yields 60% of the time (Qwen4: 60%).
- **The same nudge fixes it.** At K = 10 and 50, efforts high and xhigh: 7 of 160 replies yield with no nudge, 159 of 160 with the nudge as a user message, and 156 of 160 as a system message (Qwen4: 46 of 240, 238 of 240, 236 of 240).
- 12 of 960 replies were tool calls whose `command` argument was a boolean; the reproduction's classifier raises on them, and they count as not yielding.

Two models from two labs, with different architectures and templates, fail this test the same way and are fixed by the same line. It looks like a property of the conversation pattern rather than of one model.

## E: what the number in "Reasoning strength: N." does

`strength/run_strength.py` sends problems with an exact answer at N in {0, 1, 8, 32, 128, 256, 512, 1024, 4096, 8192, 16384, 32768, 65536, 1000000}, with the model card's sampling (temperature 1.0, top_p 0.95, top_k 64): 15 multiplications of 4 to 8 digits and 10 counting problems (digit sums with a divisibility condition, "do not use code"), 2 samples each; and the 30 AIME 2025 problems at N in {8, 32, 256, 512, 2048, 16384}, 1 sample each. AIME 2025 was published before Glimmer's cutoff, so its accuracy may be memorised; it is here for the length of the thinking.

`results/strength-summary.json`, `results/charts/strength-*.png`. Thinking per reply, relative to the same problem at 512 (median of per-problem ratios):

| N | 0 | 1 | 8 (low) | 32 (medium) | 128 | 256 (high) | 512 (xhigh) | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 | 65536 | 1,000,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Thinking vs 512 | 0.13 | 0.13 | 0.20 | 0.38 | 0.76 | 0.89 | 1.00 | 0.90 | 0.96 | 0.81 | 0.70 | 0.65 | 0.72 | 0.83 | 1.01 |

- **Thinking grows up to 512 and no further.** From 8 to 512 the thinking grows about fivefold. No N above 512 buys more.
- **Above 512 it wobbles.** 16,384 thinks about a third less than 512 on both problem sets (multiplication and counting: median 1,404 tokens against 1,910; AIME: 3,299 against 5,050), and 1,000,000 thinks the same as 512. The number reads like a label the model learned for a handful of values, not a budget.
- **0 does not turn thinking off.** Every one of the 50 replies at N = 0 thinks, at least 65 tokens and a median of 270. The thinking is telegraphic: "Need count manually reasoning? We need compute."
- **The number is read as tokens, not as a value.** Every N up to 999 is one token in Glimmer's tokenizer; every N above is two or more ("102" + "4", "163" + "84", "100" + "000" + "0"). A second probe (`box/phase4.sh`, `strength/numbers_summary.py`, `results/strength-numbers-summary.json`, `results/charts/strength-numbers.png`) sent N in {100, 163, 300, 700, 999, 1000, 1630, 10000, 16300, 100000, 163000, 10000000} on the same 25 problems, 2 samples each. The powers of ten zigzag: 100 gives 0.67 of the thinking at 512, 1,000 gives 1.01, **10,000 gives 0.31** (interval 0.26 to 0.34; 0.28 on multiplication and 0.32 on counting), 100,000 gives 0.75, 1,000,000 gives 1.01 and 10,000,000 gives 0.72. Strength 10,000 thinks less than medium (32, at 0.38). Numbers that share a first token do not behave alike either: 163 gives 0.74, 1,630 0.97, 16,300 0.62, 16,384 0.65 and 163,000 0.88. Accuracy stays at 96 to 100% throughout, since these problems saturate early.
- **Accuracy saturates early.** Multiplication and counting: 82% at N = 0, 94% at 8 (low), 96% at 32, 98 to 100% from 128 up. AIME: 83% at 8, 97% at 32, 97 to 100% above.

## C: greedy determinism

The vLLM recipe for Glimmer says greedy decoding is not supported. This finds which part of the stack makes it unrepeatable. `determinism/determinism.py` sends the same greedy request (temperature 0, 256 output tokens, a question at the end of a Wikipedia stack of 1K to 128K tokens) five times one after another, then five copies at once in one batch, and counts distinct outputs and the output token where they first split. `determinism/logprob_repeat.py` scores the same 2K to 32K tokens three times and compares the prompt logprobs bit for bit. Each configuration is a server restart (`box/phase2.sh`, `phase4.sh`, `phase5.sh`).

`results/phase2/determinism.jsonl`, `results/charts/determinism.png`:

| Configuration | One at a time (1K / 4K / 32K / 128K) | Five in one batch |
|---|---|---|
| NVFP4, DFlash on, prefix cache on (as served) | 2 / 2 / 2 / 1 distinct | 5 / 5 / 5 / 5, split at token 13 to 20 |
| NVFP4, DFlash on, prefix cache off | 1 / 1 / 1 / - | 5 / 5 / 5, split at 13 to 20 |
| NVFP4, DFlash off, prefix cache on | 1 / 1 / 1 / 1 | 5 / 5 / 5 / 5, split at 15 to 20 |
| NVFP4, DFlash off, prefix cache off | 1 / 1 / 1 / 1 | 5 / 5 / 5 / 5, split at 13 to 17 |
| BF16, DFlash off, prefix cache off | 1 / 1 / 1 / - | 2 / 4 / 5, split at 182 / 115 / 41 |
| NVFP4, `VLLM_BATCH_INVARIANT=1`, DFlash off, prefix cache off | 1 / 1 / 1 / - | **1 / 1 / 1** |
| NVFP4, `VLLM_BATCH_INVARIANT=1`, DFlash on, prefix cache on | 1 / 1 / 1 / - | **1 / 1 / 1** |

- **One request at a time, the base model is repeatable.** With DFlash off, five sequential greedy requests agree token for token at every length, with or without the prefix cache, and three scorings of the same 32K tokens give bit-identical logprobs at every position.
- **DFlash and the prefix cache together break it once.** With both on, the first of the five sequential requests differs from the other four, which match each other (pattern 0-1-1-1-1 at 1K, 4K and 32K). The first request is the one that fills the prefix cache. With either one off, all five agree: it takes the drafter on a cache hit to differ from the drafter on a cold prefill.
- **Batching breaks it whatever is switched off.** Five identical requests in one batch give five different outputs in every NVFP4 configuration, splitting within the first 13 to 20 output tokens, inside the private reasoning. With BF16 weights the batch splits much later (token 41 to 182) and at 1K only into 2 groups. Most of the batch sensitivity comes with the 4-bit weight kernels.
- **The server's configuration is part of the answer.** Each configuration repeats itself one request at a time, but not each other: the same greedy request gives a different output with the prefix cache on than with it off (first difference at output token 13 to 20), and with DFlash on than off with the prefix cache on in both (13 to 58).
- **Batch-invariant mode fixes all of it.** `VLLM_BATCH_INVARIANT=1` (which Qwen4's linear-attention layers could not run) gives one output from five, one at a time and in one batch, at 1K, 4K and 32K, with DFlash and the prefix cache off and with both on. And in this mode the two configurations agree with each other token for token over all 256 tokens at every length: DFlash and the prefix cache become exactly lossless. Its output is a different greedy answer from the normal mode's (first difference at token 15, 20 and 35), because it swaps the kernels: `HummingNvFp4LinearKernel` and `CutlassNvFp4LinearKernel` in place of Marlin (attention projections and `lm_head`) and FlashInfer's Cutlass (the MLP). Its cost in throughput is below.
- **What batch invariance costs.** `spec/throughput.py` (`box/phase8.sh`, `results/phase2/throughput.jsonl`) sends 2 requests per slot at 1, 8 and 32 at once, each forced to 512 output tokens of a fresh story at low effort, greedy. Output tokens per second:

  | Configuration | 1 at a time | 8 at once | 32 at once |
  |---|---|---|---|
  | As served (DFlash on, prefix cache on) | 145 | 713 | 967 |
  | Batch-invariant, DFlash on | 70 | 490 | 1,051 |
  | Batch-invariant, DFlash off | 34 | 267 | 1,069 |
  | DFlash off | 81 | 624 | 2,159 |

  Batch invariance halves throughput: 145 to 70 tokens/s alone with DFlash, 81 to 34 without, and 2,159 to 1,069 at 32 at once without DFlash. In batch-invariant mode without DFlash each request decodes at the same 34 tokens/s whatever else is running (15.2 to 15.3 s per request at 1, 8 and 32), which is the point of the mode.
So "temperature 0 is not supported" has three separate causes on this stack: the drafter reading from the prefix cache (the first request against the rest), the server's configuration (each setting has its own answer), and batch composition (any concurrent load), the last much stronger with NVFP4 than with BF16. One environment variable removes all three.

A note on kernels: at startup vLLM warns that this GPU "does not have native support for FP4 computation" and uses Marlin weight-only FP4. That applies to the attention projections and `lm_head` (157 modules), which Meta's scheme keeps at BF16 activations anyway ("NVFP4 on FFN layers only; attention projections and lm_head stay BF16"). The 104 MLP projections run with NVFP4 activations through FlashInfer's Cutlass kernel. The served model is the scheme Meta describes.

## D: DFlash-2, and the answer Glimmer writes twice

The as-served configuration drafts 15 tokens per step with DFlash-2 (a 2.8B, 5-layer drafter). `spec/accept_by_channel.py` sends one request at a time with per-request speculative counters on, aligns each step with the output token ids, and labels each step with the channel it fell in (private reasoning, visible answer, tool call). A step that accepts every draft emits 16 tokens.

`results/phase2/accept.jsonl`, `results/charts/dflash-channels.png`. Tokens per verification step, model-card sampling (temperature 1.0), 3 samples each:

| Prompt | Effort | Private reasoning | Visible answer | All output |
|---|---|---|---|---|
| 250-word English story | low | 3.6 | 14.9 | 4.6 |
| 250-word English story | xhigh | 5.5 | 15.6 | 5.8 |
| 250-character Chinese story | low | 1.7 | 13.3 | 2.7 |
| 250-character Chinese story | xhigh | 4.6 | 15.0 | 4.8 |
| 200-word Hindi story | low | 2.3 | **1.7** | 1.8 |
| 200-word Hindi story | xhigh | 5.2 | 15.3 | 5.6 |
| Python function with tests | low / xhigh | 3.1 / 3.7 | 8.1 / 12.4 | 5.9 / 4.4 |
| Copy a passage | low / xhigh | 10.1 / 6.2 | 14.2 / 14.2 | 12.3 / 7.1 |
| Tool call that writes a file | low / xhigh | 4.3 / 6.1 | 14.8 (tool) | 8.1 / 7.5 |

A sampled story at temperature 1.0 should not be predictable 15 tokens at a time. It is, because the story is already in the context. `spec/copy_check.py` measures the share of the answer's 8-grams that appear verbatim in the private reasoning (`results/phase2/copy.jsonl`, 3 samples per cell):

| Prompt | low | xhigh |
|---|---|---|
| English story | 1.00, 0.89, 0.06 | 1.00, 1.00, 1.00 |
| Chinese story | 0.93, 0.80, 0.95 | 1.00, 1.00, 1.00 |
| Hindi story | 0.59, 0.00, 0.00 | 0.98, 0.95, 0.97 |
| Python with tests | 0.11, 0.00, 0.00 | 0.65, 0.66, 0.92 |
| JSON extraction | 0.00, 0.00, 1.00 | 1.00, 1.00, 1.00 |
| Multiplication | 0.00, 0.13, 0.00 | 0.71, 0.77, 0.67 |

- **At xhigh the answer is a copy of the last private draft.** Every xhigh story's opening line appears 1 to 8 times in its reasoning: drafts, then revisions, then the final text. The drafter predicts the copy at 15 to 15.6 tokens per step, so the visible answer is nearly free; the drafts cost 9 to 16 times as many tokens as the answer (English 13x, Chinese 16x, Hindi 9x).
- **It counts words one at a time.** Asked for a 250-word story at xhigh, the reasoning numbers every word of a draft ("For(1) thirty-one(2) years,(3) Keeper(4) ..."), argues about whether a standalone dash is a word, trims, and recounts: 253 to 733 numbered words per English reply, 199 to 237 per Hindi one. The stories came back at exactly 250 words, three of three; the Hindi ones at 200, 200 and 201. At low: 250, 250 and 275 words in English, 219 to 231 in Hindi. (Experiment H measures this properly.)
- **It also starts by copying the question.** In the strength sweep (E), the first 300 characters of the reasoning contain the prompt's first 50 characters verbatim in 70 to 92% of replies at every N from 32 up, and in 38 to 48% at N = 0, 1 and 8. The same happens on the first turn behind Claude Code (A) and in the article count (G).
- **The slow Hindi answer is a missing draft, not a weak drafter.** At low, Glimmer drafts English and Chinese stories in its reasoning but not Hindi ones: the Hindi low reasoning is 148 characters of plan ("Write in Hindi Devanagari."), so the answer is new text and the drafter manages 1.7 tokens per step. At xhigh the Hindi story is drafted first and the answer goes at 15.3. Glimmer's tokenizer also spends 1.93 tokens on Hindi for every English token of the same text (Chinese 1.00, German 1.40, Japanese 1.30), so fresh Hindi costs about twice the tokens at about a third of the speed.
- **LLMTraceFX A/B, DFlash on against off** (`run-api` on 12 tasks twice per side, `compare-ab`, `results/phase2/ltfx/compare-dflash.json`): total latency with DFlash is 0.22 of the latency without (sign-test interval 0.15 to 0.25, 12 of 12 pairs), time to first answer token 0.25, and pass rate tied at 12 of 12. Its logprob and speculative-acceptance checks came back "unsupported": the runs stream reasoning, and `run-api` does not record token usage for this provider, so the per-request counters above come from `accept_by_channel.py`.
- **Greedy decode speed, DFlash on against off** (`box/phase4.sh`: `accept_by_channel.py --temperature 0`, the same prompts on the as-served server and on a restart without DFlash, one request at a time; `results/phase2/speed.jsonl`, `results/charts/dflash-speedup.png`). Without the drafter every prompt decodes at 75 to 81 tokens/s. With it: 5.1 times as fast overall, from 2.5x (the Chinese story at low) and 2.7x (the Hindi story at low) to 9.3x (repeating a paragraph) and 7.6 to 7.8x (tool calls). The two low-effort stories that are written fresh in the answer are the two slowest cells. vLLM returned no per-step counters at temperature 0, so these are wall-clock rates only; the two servers' greedy outputs split within about 20 tokens (C), so they wrote similar, not identical, text.
- **The word count is what turns the copy on.** The same prompt with and without a length, greedy, one request at a time, with vLLM's speculative counters read around each request (`results/phase2/length-target-dflash.txt`): "Write a long story about a lighthouse keeper ..." runs at 2.2 tokens per step at low and at xhigh (147 and 138 tokens/s; at xhigh 20K characters of reasoning and a 3,007-word story that was not drafted first). "Write a 500-word story ..." at xhigh runs at 7.4 tokens per step and 466 tokens/s, and returns exactly 500 words. So the 5.1x above leans on prompts that make Glimmer draft and copy; on fresh prose the drafter is worth about 1.8x to a single user.
- **Under load the drafter costs throughput.** On fresh prose (the throughput table in C), DFlash is 1.8 times as fast alone (145 against 81 tokens/s), 1.14 times at 8 requests at once (713 against 624), and 0.45 times at 32 (967 against 2,159). The SGLang Ascend port of Glimmer reports the same crossover (sgl-project/sglang#59629: 3.5x at concurrency 1, 0.78x at 32 with a static 16-token block). For a server with many users, turning DFlash off doubles throughput at 32 concurrent requests.
- **Against Meta's figures.** Meta's blog gives decode with DFlash-2 on an RTX 5090 (NVFP4, batch size 1, 128 input tokens) of 258.6 tokens/s, "with acceptance rates averaged from reasoning/agentic benchmark traces"; it does not give the speed without the drafter. Here, on a card with similar memory bandwidth, the drafter-on rate ranges from 201 tokens/s (fresh Chinese) to 749 (a copy). A single speedup figure hides a factor of nearly four between kinds of text, and reasoning traces are where Glimmer copies most.

## G: counting the articles in 131K tokens

`determinism/count_articles.py` gives Glimmer the first 131,072 tokens of the same Wikipedia stack Qwen4 got: seven whole articles (History of the United Kingdom, Roman Empire, Moon, History of India, Chemistry, Byzantine Empire, History of China) and 58% of an eighth (Industrial Revolution), joined by blank lines with no titles. Qwen4's greedy summaries of its cut said five or six articles.

- **Greedy summary (Qwen4's prompt, low, five runs): identical all five times, and it covers all eight topics in order**, down to "the Industrial Revolution's textile, iron, steam and transport innovations".
- **"How many separate articles?": 8 in 10 of 10 replies**, five sampled with the model card's settings (temperature 1) at each of low and xhigh, each naming all eight topics in order. At low this takes one short list of reasoning and 1.3 to 2.8 s with the prompt cached; at xhigh, 16 to 34 s, with the reasoning quoting the first sentence of each article as it goes.
- The first request took 22.8 s for 131K tokens of prefill (about 5,700 tokens/s), later ones 5.6 s with the prefix cached.

## H: asked for N words, does it write N?

D found xhigh numbering the words of its drafts. `spec/length_check.py` asks for stories of 100, 250 and 500 words in English and 200 in Hindi, one sentence of exactly 17 words, and a list of exactly 37 animals, at low, medium, high and xhigh, 4 samples each with model-card sampling, a different topic per sample (`results/phase2/length.jsonl`, `results/length-summary.json`, `results/charts/length-hit.png`). Length is the whitespace word count (`wc -w`), leaving out a title line; that is how Glimmer counts in its reasoning, where it debates whether a standalone dash is a word.

| Task | low | medium | high | xhigh |
|---|---|---|---|---|
| Story, 100 words | 4/4 exact | 4/4 | 4/4 | 4/4 |
| Story, 250 words | 1/4 (246 to 318) | 3/4 (238) | 4/4 | 4/4 |
| Story, 500 words | 0/4 (492 to 831) | 1/4 (500 to 640) | 4/4 | 4/4 |
| Story, 200 words, Hindi | 0/4 (180 to 216) | 1/4 (199 to 201) | 4/4 | 2/4 (199, 201) |
| One sentence of exactly 17 words | 4/4 | 4/4 | 4/4 | 4/4 |
| Exactly 37 animals, one per line | 4/4 | 4/4 | 4/4 | 4/4 |
| Median output tokens (reasoning and story), 500-word story | 1,531 | 2,853 | 5,872 | 7,634 |

- **At high and xhigh, every English story was exactly the length asked for: 24 of 24.** Hindi: 4 of 4 at high, and at xhigh 2 of 4 exact and the other two off by one.
- **It counts the way a person would, on paper.** The reasoning writes the draft out with every word numbered, in one of three forms: "For(1) thirty-one(2) years,(3)", "He1 rose2 at3 dawn,4" with a running total per paragraph ("Cumulative: 256+54=310"), or one word per line ("1 बुधिया / 2 नाम / 3 का"). Then it trims or pads and counts again. At least half of the target was numbered this way in 47 of 48 story replies at medium and above, and in 10 of 16 at low.
- **Low counts but does not always fix.** At low, the 250-word stories were counted in all four replies and still came back at 246, 247, 250 and 318. The 831-word "500-word story" never counted: its reasoning planned "about 25 lines each 20 words = 500" and decided "approximate acceptable".
- **Short targets are exact at every effort** (32 of 32), at a median of 200 to 1,050 output tokens.
- **The price of exactness:** a 500-word story (about 600 tokens) at xhigh costs a median 7,634 output tokens, about 12 times the story, and takes 35 s; at low 1,531 tokens and 13 s, at the cost of landing anywhere from 492 to 831 words.

## F: 4-bit weights and the 4-bit KV cache, by language and depth

`kld/collect_logprobs.py` scores the same fixed token windows under each configuration with `prompt_logprobs=20`, DFlash and prefix caching off, one request at a time: 2,048 tokens each of English (Wikipedia), Python, LaTeX maths, tool-call JSON, Chinese and Hindi, and 32,768 tokens of English and Python. The reference is BF16 weights with a BF16 KV cache. KLD is over the reference's top 20 tokens plus a tail bucket (`kld/compare.py`), so it is a close estimate, not the full-vocabulary value. Meta's own 4-bit KV recipe (NVFP4 for the 13 global layers, BF16 for the 39 sliding-window layers, `nvfp4_swa_fp8` in their guide) is not in vLLM 0.35's `kv_cache_dtype` list, so the two whole-cache options it does have stand in: `fp8` and `nvfp4`, both stricter than the recipe because they also quantise the sliding-window layers. `results/kld-summary.json`, `results/charts/kld-*.png`.

| Configuration | Top token changes: English / Python / maths / tool JSON / Chinese / Hindi (2K) | English 32K: perplexity (BF16: 9.35), top token changes |
|---|---|---|
| NVFP4 weights, BF16 KV cache (as served) | 9.7% / 10.4% / 2.2% / 1.3% / 12.8% / 8.6% | 10.47, 11.9% |
| NVFP4 weights, FP8 KV cache | 9.3% / 10.9% / 2.4% / 1.4% / 12.1% / 8.4% | 10.67, 12.4% |
| NVFP4 weights, NVFP4 KV cache in every layer | 10.6% / 11.4% / 3.7% / 1.2% / 13.3% / 10.0% | 11.60, 15.9% |

- **The weights do most of the moving, and Chinese moves most.** At 2K, NVFP4 weights change the top token at 12.8% of Chinese positions, 9.7% of English, 8.6% of Hindi, and 1.3 to 2.2% of tool-call JSON and maths (Qwen4 with FP8 weights: Chinese 11 to 13%, English 5.5 to 7.5%). Perplexity rises 1 to 9% at 2K, most for Python (+9%), whose mean KLD (0.150) is the highest because a few positions move a lot (median 0.008).
- **An FP8 cache adds almost nothing; a 4-bit cache in every layer adds a lot at length.** On 32K of English, perplexity goes from 10.47 (BF16 cache) to 10.67 (FP8) and 11.60 (NVFP4 everywhere), against 9.35 for BF16, and mean KLD from 0.079 to 0.092 and 0.141. Tool-call JSON does not move under either cache.
- **In English, 4-bit loses what the long context is worth.** On 32K of English the NVFP4 perplexity gap grows with position: about 0.02 to 0.03 nats per token over the first 1,500 tokens, 0.09 to 0.14 from 2,500 on. To separate depth from content, `box/phase5.sh` scored the tokens at 16K and 30K again on their own (`results/phase2/windows-offset.json`). BF16 predicts those tokens better with the earlier context than without it, by 0.072 nats per token at 16K and 0.106 at 30K. NVFP4 gains 0.006 and 0.042. The difference (0.066 and 0.064 nats per token) has a block-bootstrap interval of 0.033 to 0.103 and 0.022 to 0.104. In Python the two gain the same (BF16 0.071 and 0.040, NVFP4 0.086 and 0.054), so the Python curve is content, not depth. One window per language.
- **All of it is repeatable.** Three scorings of the same 2K, 4K and 32K windows are bit-identical under every cache type (`results/phase2/logprob_repeat.jsonl`).
