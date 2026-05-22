# Trace Logging

Every run writes a JSONL trace by default:

```text
~/.curriculum/checkpoints/runs/<run_id>/trace.jsonl
```

Each line is one JSON object with `event` and `timestamp_iso`. Event types are:

- `run_start`
- `run_resumed`
- `stage_start`
- `epoch`
- `stage_end`
- `run_end`

Disable tracing with `trace_dir=False`, or write traces elsewhere with
`trace_dir="/path/to/traces"`.

## Resume

Use `resume_from=` to continue an interrupted run:

```python
curriculum.run(
    ["vision.handwriting.mnist", "vision.handwriting.fashion"],
    model=model,
    resume_from="<run_id>",
)
```

The engine reads the existing trace, checks that the requested stage list
matches the recorded run, loads the latest completed checkpoint when available,
and appends new events to the same trace.

`curriculum.list_runs(checkpoint_dir=None)` returns summaries discovered from
trace files, including `run_id`, `started_at`, stages, and success status.
