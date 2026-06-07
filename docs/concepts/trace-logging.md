# Trace Logging

Every run writes a JSONL trace by default:

```text
~/.curriculum/checkpoints/runs/<run_id>/trace.jsonl
```

Each line is one JSON object. Legacy run-control rows use `event` and
`timestamp_iso`. Event types are:

- `run_start`
- `run_resumed`
- `stage_start`
- `epoch`
- `stage_end`
- `run_end`

Developmental rows use `type`, `ts`, and `run_id`, plus type-specific fields:

| Type | Fields |
|------|--------|
| `checkpoint_metric` | `stage`, `step`, `metric`, `value` |
| `surprise` | `stage`, `step`, `sample_id`, `surprise_value` |
| `memory_write` | `stage`, `step`, `provenance`, `content_hash` |
| `memory_read` | `stage`, `step`, `query_hash`, `k`, `hit_count` |
| `routing_summary` | `stage`, `step`, `experts_active`, `weights`, `entropy` |
| `expert_event` | `stage`, `step`, `kind`, `expert_ids`; `kind` is `spawn`, `prune`, `merge`, or `freeze` |
| `capability_check` | `stage`, `required`, `present`, `missing` |
| `self_correction` | `stage`, `step`, `sample_id`, `from_prediction`, `to_prediction`, `reason` |
| `developmental_curve_point` | `stage`, `checkpoint`, `metric`, `value`, `expected_shape` |

Use `core.trace_events` helpers to write developmental rows. Use
`core.trace_analysis.developmental_curve(trace_path, stage, metric)` to read
sorted `(checkpoint, value)` pairs from `developmental_curve_point` rows.

During evaluation the engine attaches `_curriculum_trace_writer`,
`_curriculum_trace_stage`, and `_curriculum_trace_step` to the model when
tracing is enabled. Models that implement correction-marker behaviour can use
those attributes with `core.trace_events.emit_self_correction()`.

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
