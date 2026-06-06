# Memory and Cleanup

Curriculum runs can control checkpoint and dataset disk use directly from
`curriculum.run()`.

```python
curriculum.run(
    ["vision.handwriting.mnist", "vision.handwriting.fashion"],
    model=model,
    save_checkpoints="last",
    cleanup_datasets="after_run",
    cache_data_root="/mnt/datasets/curriculumkit",
)
```

## Checkpoints

`save_checkpoints=True` keeps the default behaviour: one checkpoint per completed
stage under `~/.curriculum/checkpoints/<run_id>/`.

`save_checkpoints=False` skips checkpoint writes and leaves
`StageResult.checkpoint_path` as `None`.

`save_checkpoints="last"` keeps only the most recent stage checkpoint for the
run.

Use `checkpoint_dir=` to place checkpoints somewhere other than
`~/.curriculum/checkpoints`.

## Dataset Cleanup

`cleanup_datasets="never"` keeps downloaded data in place.

`cleanup_datasets="after_stage"` calls each adapter's cleanup hook after that
stage exits, including failure paths.

`cleanup_datasets="after_run"` cleans every adapter touched by the run when the
run exits.

Cleanup failures are warnings, not fatal run errors.

## Persistent Cache

Set the default dataset directory once with:

```bash
curriculumkit-sdk config set data_root /mnt/e/datasets
```

Then ordinary runs use that location unless you override it in code.

`cache_data_root=` points adapters at a persistent dataset cache. When set,
adapters read and download through the cache, and cleanup never deletes that
cache. This is useful when `data_root` is scratch space but large datasets should
survive across experiments.
