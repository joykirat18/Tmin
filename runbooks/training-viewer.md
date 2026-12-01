# Terminal training viewer

Open an experiment code directory, a workspace experiment directory, or a run:

```bash
uv run scripts/view-training.py experiments/tmin_4b
```

The script declares its own Textual and pyzstd dependencies. uv uses an isolated
script environment; it does not sync or modify the training environment. No
GPUs, broker connection, prime-rl imports, or artifact writes are required.

Select a run with arrows and Enter. Tabs expose Groups, Trajectories,
Transcript, Configuration, Health, and Logs. Selecting a group filters the
trajectory table; editing the filter clears that group restriction. Select an
episode to open its recorded messages, including reasoning fields, tool calls,
and results. Tab moves focus; arrow/page keys scroll. Use F1 for runs, F2 for groups, F3 for trajectories, F4 for health, and F5
for logs. These shortcuts work inside text panes too. Ctrl+P pauses/resumes
refresh; Q quits from tables and read-only panes; Ctrl+Q also quits, including from
the search field. Enter opens the selected group or episode and transfers
keyboard focus to the new pane. Transcripts remain on the selected
episode while other tables refresh. The transcript renders task/system text,
recorded reasoning, agent responses, decoded commands, environment output,
errors, and outcomes as spatially separate color-coded panels. Reasoning panels
appear only when the artifact contains a reasoning field. It is not a
reconstructed token-level replay and does not invent or infer missing reasoning.

The live summary parses batch progress and buffered counts from orchestrator
logs. Health shows a mean-reward history table by recorded training step plus a table of
reward, loss, gradient norm, throughput, batch wait, and inference pressure.
Each value keeps its own step and freshness timestamp. All-returned reward is
separate from filtered training-cohort reward; neither is held-out evaluation.
The history table shows one row per recorded step, omits missing steps, and
does not smooth its values.
Missing metrics say "Not recorded" rather than zero. Logs retains the last 200 lines per component and attempt.
Configuration shows the latest resolved orchestrator configuration. Group
counts describe received episodes, not a live roster. Batch membership is
shown only when explicit annotations exist. Missing membership does not imply
rejection. Log age is not a process-liveness check.

This version discovers prime-rl file-monitor runs only; Harbor evaluation
runs without that layout are not listed. It reads plain and seekable-zstd
trajectory chunks by index offset. Partial JSONL lines wait for completion.
There is no live unfinished transcript or current-command view because existing
artifacts do not expose those facts. No prime-rl code changes are required.

Verification: reader specifications cover partial writes, truncation, discovery,
batch annotations, and recorded reasoning. The optional Textual headless test
also opens a transcript and refreshes its table. Run it in an isolated environment:

```bash
PYTHONPATH=src uv run --no-project --with 'textual>=1,<9' --with pyzstd \
  --with pytest --with pytest-describe --with pytest-spec \
  python -m pytest tests/test_viewer.py
```

Select a reward-history row (click or Enter) to open episodes whose recorded
arrival step matches that row. This is an arrival-window view, not a claim that
every listed episode contributed to the reward aggregate or optimizer batch.
Episodes without arrival metadata cannot be assigned to that window. The Batch
step column independently shows explicit shipping annotations. Edit the search
filter to return to all episodes. Select any episode to open its transcript.
Reward cells use red for zero, green for one, yellow for partial rewards, and
muted “Unknown” for missing rewards; the numeric value remains visible.
