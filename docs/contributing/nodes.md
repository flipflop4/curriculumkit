# Publishing a Node

Create a node spec:

```bash
curriculumkit-sdk new-node --modality vision --id vision.your.node --out nodes/vision/your.node.json
```

Edit the generated JSON, then validate it:

```bash
curriculumkit-sdk validate nodes/vision/your.node.json
```

If the node uses a new data source, add an adapter in `adapters/` and check it:

```bash
curriculumkit-sdk check-adapter nodes/vision/your.node.json
```

Run the tests before opening a pull request:

```bash
python -m pytest tests/
```
