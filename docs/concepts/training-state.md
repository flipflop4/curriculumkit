# Training State

`TrainingState` is the versioned object the engine carries across stages and
can persist across runs. It is the substrate for later developmental memory,
cohort, and consolidation work.

The engine creates one automatically when `state=` is not supplied:

```python
import curriculumkit as curriculum

results = curriculum.run(
    ["vision.handwriting.mnist"],
    model=model,
)
```

After the run, state is written to:

```text
<checkpoint_root>/<run_id>/state/state.json
```

`checkpoint_root` is `~/.curriculum/checkpoints` unless `checkpoint_dir=` is
provided.

## Contents

The JSON state stores metadata inline:

- `run_id`
- `schema_version`
- optional sidecar paths such as `model_path`, `optimizer_path`,
  `replay_buffer_path`, and `memory_store_path`
- `completed_stages`
- `stage_metrics`
- `capabilities_at_last_stage`
- `custom`

Sidecar paths are relative to the state directory. The state object does not
write model weights or optimizer state itself; those remain sidecar files owned
by the engine or by user code.

## Passing State

You can pass an existing state object when starting a run:

```python
from curriculumkit import TrainingState

state = TrainingState(run_id="experiment-001", custom={"replay_count": 0})

curriculum.run(
    ["vision.handwriting.mnist"],
    model=model,
    state=state,
)
```

Callbacks can return an updated state alongside the model:

```python
from curriculumkit import TrainingState

state = TrainingState(run_id="experiment-001", custom={"replay_count": 0})


def on_stage_complete(model, stage, metrics):
    state.custom["replay_count"] += 1
    state.custom["last_stage"] = stage
    return {"model": model, "state": state}


curriculum.run(
    ["vision.handwriting.mnist"],
    model=model,
    state=state,
    on_stage_complete=on_stage_complete,
)
```

`custom` is opaque user-managed JSON. curriculumkit does not validate it. If
you put a tensor, file handle, or other non-JSON object in `custom`, state save
will fail rather than silently discard it.

## Resume

`resume_from=<run_id>` loads `<checkpoint_root>/<run_id>/state/state.json` when
available. The engine uses `completed_stages` from the loaded state to skip
already-finished stages. Older trace-based resume still works when no state
file exists.

State schema versions are strict. If a saved state has an unsupported
`schema_version`, loading raises `StateVersionError`; curriculumkit does not
silently migrate state.
