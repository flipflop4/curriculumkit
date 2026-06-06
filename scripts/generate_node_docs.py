from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NODES_DIR = ROOT / "nodes"
DOCS_NODES_DIR = ROOT / "docs" / "nodes"


def main() -> int:
    node_paths = sorted(NODES_DIR.glob("**/*.json"))
    nodes = []
    for path in node_paths:
        if path.name == "schema.json":
            continue
        with path.open("r", encoding="utf-8") as handle:
            node = json.load(handle)
        nodes.append(node)
        out_path = DOCS_NODES_DIR / path.relative_to(NODES_DIR).with_suffix(".md")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_node_page(node), encoding="utf-8")

    DOCS_NODES_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_NODES_DIR / "index.md").write_text(render_index(nodes), encoding="utf-8")
    return 0


def render_index(nodes: list[dict]) -> str:
    lines = [
        "# Node Registry",
        "",
        "| ID | Version | Modality | Task | Difficulty |",
        "|----|---------|----------|------|------------|",
    ]
    for node in sorted(nodes, key=lambda item: item["id"]):
        path = _node_doc_path(node)
        link = f"[{node['id']}]({path})"
        lines.append(
            f"| {link} | {node['version']} | {node['modality']} | "
            f"{node['task']} | {node['difficulty']} |"
        )
    lines.extend(
        [
            "",
            "## See also",
            "",
            "- [Capability nodes](../concepts/nodes.md)",
            "- [Getting started](../getting-started.md)",
            "- [Publishing a node](../contributing/nodes.md)",
            "",
        ]
    )
    return "\n".join(lines)


def render_node_page(node: dict) -> str:
    source = _format_source(node["dataset_source"])
    prereqs = ", ".join(node["prerequisites"]) if node["prerequisites"] else "None"
    requires = ", ".join(node.get("requires_competencies", [])) or "(none)"
    grants = ", ".join(node.get("grants_competencies", [])) or "(none)"
    return f"""# {node['id']}

**Version:** {node['version']}
**Modality:** {node['modality']}
**Task:** {node['task']}
**Difficulty:** {node['difficulty']} / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `{node['dataset_adapter']}` |
| License | {node['dataset_license']} |
| Source | {source} |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `{node['input_schema']['shape']}` |
| Dtype | `{node['input_schema']['dtype']}` |
| Range | `{node['input_schema']['range']}` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| {node['evaluation']['metric']} | {node['evaluation']['threshold']} |

## Prerequisites

{prereqs}

## Competencies

**Requires:** {requires}
**Grants:** {grants}

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["{node['id']}"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
"""


def _node_doc_path(node: dict) -> str:
    namespace, remainder = node["id"].split(".", 1)
    return f"{namespace}/{remainder}.md"


def _format_source(source: str) -> str:
    if source.startswith(("http://", "https://")):
        source_label = source.replace("https://", "").replace("http://", "").rstrip("/")
        return f"[{source_label}]({source})"
    return f"`{source}`"


if __name__ == "__main__":
    raise SystemExit(main())
