# agent.gym.cartpole.v1

**Version:** 1.0.0
**Modality:** agent
**Task:** rl
**Difficulty:** 0.3 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `gym.cartpole_v1` |
| License | MIT |
| Source | [gymnasium.farama.org/environments/classic_control/cart_pole](https://gymnasium.farama.org/environments/classic_control/cart_pole/) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[4]` |
| Dtype | `float32` |
| Range | `[-5, 5]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.5 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** agent.control.cartpole

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["agent.gym.cartpole.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
