from __future__ import annotations

import argparse
import sys

from sdk.check_adapter import check_adapter
from sdk.new_node import create_node
from sdk.validate_node import validate_node_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="curriculumkit-sdk")
    subparsers = parser.add_subparsers(dest="command", required=True)

    new_node = subparsers.add_parser("new-node")
    new_node.add_argument("--modality", required=True)
    new_node.add_argument("--id", required=True)
    new_node.add_argument("--out", required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("path")

    check = subparsers.add_parser("check-adapter")
    check.add_argument("path")
    check.add_argument("--samples", type=int, default=10)

    args = parser.parse_args(argv)
    if args.command == "new-node":
        path = create_node(args.modality, args.id, args.out)
        print(f"Created {path}")
        return 0
    if args.command == "validate":
        code, lines = validate_node_report(args.path)
    else:
        code, lines = check_adapter(args.path, samples=args.samples)

    stream = sys.stderr if code else sys.stdout
    print("\n".join(lines), file=stream)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
