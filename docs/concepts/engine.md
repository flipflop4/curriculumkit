# Curriculum Engine

The engine runs a sequence of stages. For each stage it loads the node spec, builds dataloaders through the adapter registry, trains the supplied PyTorch model, evaluates it, saves a checkpoint, and advances to the next stage.

The default trainer uses `CrossEntropyLoss` and Adam. Pass `trainer=` to control the training step while keeping curriculum orchestration.
