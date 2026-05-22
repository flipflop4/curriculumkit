# Task 29 — Multimodal Perception Nodes

**Status:** ⬜ pending
**Wave:** E
**Prerequisites:** Task 25.

## Goal

Add real multimodal perception adapters and nodes for image–caption
alignment and audio–video synchronization. Implementations must be
real (no stubs); downloads happen via the documented runbook commands,
not by the agent. Tests use small mocked or fake-tensor fixtures that
do not touch the network.

## Required Changes

### 1. New adapters

#### `adapters/multimodal_caption_adapter.py`

`MultimodalCaptionAdapter` — wraps a HuggingFace caption dataset
(default `nlphuji/flickr30k`) via the `datasets` package (already an
optional extra in `[text]`; reuse it under a new `[multimodal]`
extra). Emits:

```python
Sample(observation=image_tensor,
       target=caption_token_ids,   # tokenised via a configurable tokenizer
       metadata={"raw_caption": str, "image_id": int})
```

`get_sample` must accept a `tokenizer` instance through `node_spec`
config and tokenise the caption inline.

#### `adapters/av_sync_adapter.py`

`AudioVideoSyncAdapter` — wraps `torchvision.datasets.UCF101` and emits
paired clips: positive examples are aligned, negative examples have
shifted audio. Output schema:

```python
Sample(observation={"video": Tensor, "audio": Tensor},
       target=int(aligned),
       metadata={"clip_id": ...})
```

The default `_DefaultTrainer` expects a single-tensor observation; this
adapter is intended to be used with a user-supplied `trainer=`. Document
this clearly. Provide a worked example in `examples/`.

### 2. New nodes

- `nodes/multimodal/caption.flickr30k.v1.json` — modality
  `multimodal`, category `perceptual`, phase 2, task `alignment`.
  `dataset_adapter: "hf.flickr30k"`. Threshold: a BLEU stand-in
  metric — register a simple greedy-overlap metric in
  `core/evaluation.py` named `caption_token_overlap`.
- `nodes/multimodal/av_sync.ucf101.v1.json` — modality `multimodal`,
  category `perceptual`, phase 2, task `alignment`.
  `dataset_adapter: "torchvision.ucf101"`. Threshold: 0.7 accuracy.

### 3. Adapter registry

Register `hf.flickr30k` and `torchvision.ucf101` in
`adapters/registry.py`.

### 4. Optional dependency extra

Update `pyproject.toml`:

```toml
[project.optional-dependencies]
multimodal = [
    "datasets>=2.0",
    "transformers>=4.40",
    "pillow>=10.0",
    "av>=12.0",            # PyAV for UCF101 video decoding
]
```

### 5. Metrics

`core/evaluation.py` — register `caption_token_overlap`: greedy unigram
overlap between predicted and target token id sequences, length-
normalised. Real implementation, with tests.

### 6. Examples

`examples/multimodal_caption.py` and `examples/av_sync.py` — runnable
worked examples that show the user-supplied `trainer=` pattern for the
two-stream observation. Don't run them in CI.

### 7. Tests

`tests/test_multimodal_adapter.py`:

- Use small in-memory PIL images and a mock tokenizer to assert sample
  shape and metadata structure. Do not invoke the `datasets` library at
  test time — `monkeypatch` it.
- Same approach for the AV sync adapter: monkeypatch the dataset class
  to return synthetic tensors.

`tests/test_metrics_registry.py` — add tests for
`caption_token_overlap` against fixed sequences.

### 8. Docs

- Update `docs/contributing/dataset-runbook.md` with the user-side
  commands:

  ```bash
  pip install -e ".[multimodal]"
  curriculumkit-sdk run multimodal.caption.flickr30k --device cpu --batch-size 4 --epochs 1
  ```

  Include estimated download sizes (Flickr30k ~4GB, UCF101 ~7GB) and
  reuse the cache_data_root convention.
- Add `docs/concepts/nodes.md` "Multimodal" subsection.
- Regenerate node docs.

## Acceptance

```bash
.venv/bin/python -m pytest -q tests/test_multimodal_adapter.py
.venv/bin/python -m pytest -q tests/
.venv/bin/python -m ruff check adapters core curriculumkit sdk tests scripts
.venv/bin/mkdocs build --strict -f docs/mkdocs.yml
```

No download must occur during CI. Heavy-compute commands are added to
`RUNBOOK.local.md` for the user to run.

## Out of Scope

- Lip reading (LRW/LRS) — listed in the planning doc but the datasets
  require academic license sign-off. Add to runbook as a future
  request, not implemented here.
