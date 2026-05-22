# SDK CLI

The `curriculumkit-sdk` command provides node authoring, validation, inspection,
and local smoke-run helpers.

## new-node

```bash
curriculumkit-sdk new-node --modality vision --id vision.example.node --out nodes/vision/example.node.json
```

Options:

- `--task`: defaults to `classification`.
- `--difficulty`: float from `0` to `1`, defaults to `0.5`.
- `--param-transforms`: writes object-form transform entries.
- `--force`: overwrite an existing output file.
- `--category`: optional taxonomy category. One of `perceptual`, `motor`,
  `cognitive`, `structural`, `social`, `self_modification`.
- `--phase`: optional integer in `[1, 6]` placing the node in a developmental
  phase. See [Capability nodes](../concepts/nodes.md#taxonomy).
- `--pressure`: optional free-form pressure label such as `interference` or
  `compression`. Repeat the flag to add multiple labels.

## validate

```bash
curriculumkit-sdk validate nodes/vision/handwriting.mnist.json
```

Validates a node JSON file against `nodes/schema.json` and checks whether the
adapter is registered.

## check-adapter

```bash
curriculumkit-sdk check-adapter nodes/vision/handwriting.mnist.json --samples 5
```

Loads samples through the registered adapter and verifies the declared input
shape.

## list-nodes

```bash
curriculumkit-sdk list-nodes --modality vision --task classification
curriculumkit-sdk list-nodes --format json
```

Lists schema-valid nodes from the local registry. Table output includes ID,
version, modality, task, and difficulty.

## doctor

```bash
curriculumkit-sdk doctor
```

Checks Python, torch, torchvision, jsonschema, writable curriculum data and
checkpoint directories, disk space, registered nodes, and registered adapters.

## config

```bash
curriculumkit-sdk config show
curriculumkit-sdk config set data_root /mnt/e/datasets
curriculumkit-sdk config set checkpoint_dir /mnt/e/curriculum-checkpoints
```

The config file lives at `~/.curriculum/config.json`. Environment variables
such as `CURRICULUMKIT_DATA_ROOT` override the file.

## run

```bash
curriculumkit-sdk run vision.handwriting.mnist --epochs 1 --batch-size 32 --device cpu
curriculumkit-sdk run vision.handwriting.mnist --data-root /mnt/e/datasets
```

Builds a tiny flatten-MLP model from the first node's input schema and runs the
engine. This command can download datasets and train, so use the local runbook
for manual dataset-backed checks rather than running it in lightweight CI.
Text, audio, and agent starter nodes require their optional extras before they
can run: `.[text]`, `.[audio]`, or `.[agent]`.

## list-runs

```bash
curriculumkit-sdk list-runs
curriculumkit-sdk list-runs --checkpoint-dir /path/to/checkpoints
```

Lists run summaries discovered from trace files.
