# Task 30 — Tool-Use Nodes

**Status:** ⬜ pending
**Wave:** F
**Prerequisites:** Task 25.

## Goal

Add real, non-stub tool-use nodes. Each adapter exposes an
environment-like interface (observation, action, reward, done) wrapped
to the curriculum `Sample` contract so the existing engine can drive
training. Tool-use nodes are categorised as **motor / action**.

Nodes:

1. `tooluse.calculator.v1` — synthetic calculator environment. The
   agent observes a prompt like `"23 + 17 = ?"` and must emit token
   sequences ending in the correct answer. Reward = correctness.
   No external deps.
2. `tooluse.shell.v1` — sandboxed shell environment. The agent
   receives a directory listing as observation and must emit a shell
   command; the env runs it inside a temp dir with no network and a
   resource cap, returning the new state. Reward shaping is goal-based
   (e.g. "create a file called X.txt"). Uses `subprocess` with strict
   sandboxing (no PATH inheritance, allowlisted binaries:
   `ls, cat, mkdir, touch, echo, rm, mv`).
3. `tooluse.http.v1` — HTTP API tool node. A local fixture server
   (built on `http.server`) provides three endpoints; the agent must
   call the right one with the right parameters. Reward = endpoint
   match × parameter match. Runs entirely on `127.0.0.1`.

## Required Changes

### 1. Adapters

`adapters/tooluse_adapter.py` containing:

- `CalculatorToolAdapter`
- `ShellSandboxToolAdapter`
- `HttpApiToolAdapter`

Each implements `BaseAdapter`. Observations are tokenized text
tensors (use a tiny built-in BPE-style vocab in the adapter — no model
download). `target` for classification framing is the correct token at
the action step; for sequence-recall framing it's the next-token
prediction over the response. Pick whichever cleanly fits the default
trainer; document the choice in `docs/concepts/nodes.md`.

The shell adapter must:

- Use `tempfile.TemporaryDirectory` as the per-episode cwd.
- Pass `env={"PATH": ""}` and resolve allowlisted binaries via
  `shutil.which(...)` once at import.
- Set `subprocess.run(..., timeout=2, check=False)`.
- Refuse commands not in the allowlist; emit a penalty reward.

The HTTP adapter must:

- Boot the fixture server in a background thread bound to `127.0.0.1`
  with a chosen ephemeral port.
- Tear down cleanly on `cleanup()`.

### 2. Adapter registry

Register `tool.calculator`, `tool.shell`, `tool.http` in
`adapters/registry.py`.

### 3. New nodes

- `nodes/tooluse/calculator.v1.json` — modality `tooluse`, category
  `motor`, phase 3, task `tool_use`, no external dependency.
- `nodes/tooluse/shell.v1.json` — modality `tooluse`, category
  `motor`, phase 3, task `tool_use`, optional dependency: none beyond
  Python stdlib.
- `nodes/tooluse/http.v1.json` — modality `tooluse`, category
  `motor`, phase 3, task `tool_use`, no external dependency.

Each lists its allowlisted operations in
`generator.allowed_operations` so the schema documents the contract.

### 4. Metric

Add a registry entry `tool_use_reward` to `core/evaluation.py` — it
just averages the per-sample reward. Real implementation with tests.

### 5. Examples

`examples/tooluse_calculator.py` — short worked example with a tiny
GRU-based agent.

### 6. Tests

`tests/test_tooluse_adapter.py`:

- Calculator: sample shape, correctness oracle returns 1.0 on a hand-
  written correct policy.
- Shell: forbidden command → penalty; allowlisted command → success;
  timeout respected (mock with a fast `sleep` substitute).
- HTTP: fixture server boots, an oracle policy that calls the right
  endpoint gets full reward; teardown removes the server thread.

All tests CPU-only, no network beyond loopback.

### 7. Docs

- `docs/concepts/nodes.md` "Tool-use" subsection covering observation
  format, action format, reward shape.
- Update `docs/contributing/dataset-runbook.md` with any heavier
  tool-use commands (none required for these three; document for
  completeness).

## Acceptance

```bash
.venv/bin/python -m pytest -q tests/test_tooluse_adapter.py
.venv/bin/python -m pytest -q tests/
.venv/bin/python -m ruff check adapters core curriculumkit sdk tests scripts
.venv/bin/mkdocs build --strict -f docs/mkdocs.yml
```

## Out of Scope

- Browser control — needs a browser harness; defer.
- Filesystem manipulation beyond the allowlist — covered by shell node
  in a constrained form; broader fs node deferred.
