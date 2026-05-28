"""Validate Wave A Phase 2 data directory before a training run.

Checks:
  - Each expected domain directory exists and is non-empty.
  - Total bytes per domain are within 20% of target.
  - Each shard file is readable as raw bytes (no truncation artifacts).
  - lang/ and code/ shard spot-checks decode as valid UTF-8.
  - Prints a summary table.

Exits 0 on success, 1 on any failure.

Usage:
    python scripts/validate_data.py --data-dir data/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Target bytes per domain (from Task 47 spec)
_DOMAIN_TARGETS: dict[str, int] = {
    "lang": 3_000_000_000,
    "vision": 500_000_000,
    "math": 500_000_000,
    "code": 1_000_000_000,
}
_UTF8_DOMAINS = {"lang", "code"}
_SPOT_CHECK_BYTES = 65_536  # first 64 KB of each shard


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate Wave A Phase 2 data directory")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.20,
        help="Allowed fractional deviation from target bytes (default: 0.20 = ±20%%)",
    )
    for domain, target in _DOMAIN_TARGETS.items():
        p.add_argument(
            f"--{domain}-target",
            type=int,
            default=target,
            help=f"Target bytes for {domain}/ (default: {target:,})",
        )
    return p.parse_args()


def _col(text: str, width: int) -> str:
    return text[:width].ljust(width)


def main() -> None:
    args = _parse_args()
    failures: list[str] = []
    rows: list[tuple[str, int, int, float, str]] = []  # domain, shards, bytes, pct, status

    domain_targets = {d: getattr(args, f"{d}_target") for d in _DOMAIN_TARGETS}

    for domain, target in domain_targets.items():
        domain_dir = args.data_dir / domain
        status = "OK"
        shard_count = 0
        total_bytes = 0

        if not domain_dir.exists():
            failures.append(f"{domain}/: directory not found")
            rows.append((domain, 0, 0, 0.0, "MISSING"))
            continue

        shards = sorted(domain_dir.glob("*.bin"))
        if not shards:
            failures.append(f"{domain}/: no .bin shard files found")
            rows.append((domain, 0, 0, 0.0, "EMPTY"))
            continue

        for shard in shards:
            shard_count += 1
            try:
                data = shard.read_bytes()
            except OSError as exc:
                failures.append(f"{domain}/{shard.name}: read error: {exc}")
                status = "READ_ERR"
                continue

            if len(data) == 0:
                failures.append(f"{domain}/{shard.name}: zero-length shard")
                status = "ZERO"

            total_bytes += len(data)

            if domain in _UTF8_DOMAINS:
                sample = data[:_SPOT_CHECK_BYTES]
                try:
                    sample.decode("utf-8")
                except UnicodeDecodeError as exc:
                    failures.append(f"{domain}/{shard.name}: UTF-8 decode error at byte {exc.start}: {exc.reason}")
                    status = "UTF8_ERR"

        pct = total_bytes / target if target else 0.0
        lo, hi = 1.0 - args.tolerance, 1.0 + args.tolerance
        if not (lo <= pct <= hi):
            failures.append(
                f"{domain}/: {total_bytes:,} bytes is {pct:.1%} of target {target:,} "
                f"(allowed range: {lo:.0%}–{hi:.0%})"
            )
            if status == "OK":
                status = "RANGE_ERR"

        rows.append((domain, shard_count, total_bytes, pct, status))

    # Print summary table
    print(f"\n{'Domain':<10}  {'Shards':>6}  {'Bytes':>15}  {'% Target':>9}  Status")
    print("-" * 55)
    for domain, shards, total, pct, status in rows:
        print(f"{domain:<10}  {shards:>6}  {total:>15,}  {pct:>8.1%}  {status}")
    print()

    if failures:
        print("FAILURES:")
        for msg in failures:
            print(f"  ✗ {msg}")
        print(f"\nvalidation FAILED ({len(failures)} issue(s))")
        sys.exit(1)

    print("All checks passed.")
    sys.exit(0)


if __name__ == "__main__":
    main()
