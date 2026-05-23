from __future__ import annotations

import argparse
import sys

from sdk.check_adapter import check_adapter
from sdk.config import config_report, set_config_value
from sdk.doctor import doctor_report
from sdk.list_nodes import list_nodes_report
from sdk.new_node import create_node
from sdk.run_node import run_node
from sdk.validate_node import validate_node_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="curriculumkit-sdk")
    subparsers = parser.add_subparsers(dest="command", required=True)

    new_node = subparsers.add_parser("new-node")
    new_node.add_argument("--modality", required=True)
    new_node.add_argument("--id", required=True)
    new_node.add_argument("--out", required=True)
    new_node.add_argument("--task", default="classification")
    new_node.add_argument("--difficulty", type=float, default=0.5)
    new_node.add_argument("--param-transforms", action="store_true")
    new_node.add_argument("--force", action="store_true")
    new_node.add_argument(
        "--category",
        choices=[
            "perceptual",
            "motor",
            "cognitive",
            "structural",
            "social",
            "self_modification",
            "developmental",
        ],
        default=None,
    )
    new_node.add_argument("--developmental", action="store_true")
    new_node.add_argument("--loop", default=None)
    new_node.add_argument("--knowledge-domain", default=None)
    new_node.add_argument("--phase", type=int, default=None)
    new_node.add_argument(
        "--pressure",
        action="append",
        default=None,
        help="Optional structural pressure label; repeat to add multiple.",
    )

    validate = subparsers.add_parser("validate")
    validate.add_argument("path")

    check = subparsers.add_parser("check-adapter")
    check.add_argument("path")
    check.add_argument("--samples", type=int, default=10)

    list_nodes = subparsers.add_parser("list-nodes")
    list_nodes.add_argument("--modality")
    list_nodes.add_argument("--task")
    list_nodes.add_argument("--format", choices=["table", "json"], default="table")

    subparsers.add_parser("doctor")

    run = subparsers.add_parser("run")
    run.add_argument("stages", nargs="+")
    run.add_argument("--epochs", type=int, default=1)
    run.add_argument("--batch-size", type=int, default=32)
    run.add_argument("--no-checkpoints", action="store_true")
    run.add_argument("--device", choices=["cpu", "cuda"])
    run.add_argument("--data-root")
    run.add_argument("--cache-data-root")

    list_runs = subparsers.add_parser("list-runs")
    list_runs.add_argument("--checkpoint-dir")

    config = subparsers.add_parser("config")
    config_subparsers = config.add_subparsers(dest="config_command", required=True)
    config_subparsers.add_parser("show")
    config_set = config_subparsers.add_parser("set")
    config_set.add_argument("key", choices=["data_root", "cache_data_root", "checkpoint_dir"])
    config_set.add_argument("value")

    args = parser.parse_args(argv)
    if args.command == "new-node":
        try:
            path = create_node(
                args.modality,
                args.id,
                args.out,
                task=args.task,
                difficulty=args.difficulty,
                param_transforms=args.param_transforms,
                force=args.force,
                category=args.category,
                phase=args.phase,
                pressures=args.pressure,
                developmental=args.developmental,
                loop=args.loop,
                knowledge_domain=args.knowledge_domain,
            )
        except (FileExistsError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(f"Created {path}")
        return 0
    if args.command == "validate":
        code, lines = validate_node_report(args.path)
    elif args.command == "check-adapter":
        code, lines = check_adapter(args.path, samples=args.samples)
    elif args.command == "list-nodes":
        code, lines = list_nodes_report(args.modality, args.task, args.format)
    elif args.command == "doctor":
        code, lines = doctor_report()
    elif args.command == "run":
        code, lines = run_node(
            args.stages,
            epochs=args.epochs,
            batch_size=args.batch_size,
            save_checkpoints=not args.no_checkpoints,
            device=args.device,
            data_root=args.data_root,
            cache_data_root=args.cache_data_root,
        )
    elif args.command == "list-runs":
        import curriculumkit as curriculum

        rows = curriculum.list_runs(args.checkpoint_dir)
        lines = ["run_id | started_at | stages | success"]
        lines.extend(
            f"{row['run_id']} | {row['started_at']} | {len(row['stages'])} | {row['success']}"
            for row in rows
        )
        code = 0
    else:
        if args.config_command == "show":
            code, lines = config_report()
        else:
            try:
                path = set_config_value(args.key, args.value)
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                return 1
            code, lines = 0, [f"Updated {path}", f"{args.key}: {args.value}"]

    stream = sys.stderr if code else sys.stdout
    print("\n".join(lines), file=stream)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
