"""Prepare math/ domain: synthetic arithmetic and algebra problems as raw UTF-8 bytes.

Mix: 50% arithmetic (random integers), 50% algebra (sympy linear/quadratic).
Written in 100 MB shards until --target-bytes is reached.

Usage:
    python scripts/prepare_math.py --out data/math --target-bytes 500_000_000

Requires: pip install curriculumkit[train]  (adds sympy>=1.12)
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

SHARD_BYTES = 100_000_000  # 100 MB per shard


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare synthetic math/ domain shards")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target-bytes", type=int, default=500_000_000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _arithmetic_problem(rng: random.Random) -> str:
    a = rng.randint(-10_000, 10_000)
    b = rng.randint(-10_000, 10_000)
    op = rng.choice(["+", "-", "*"])
    if op == "+":
        result = a + b
        return f"{a} + {b} = {result}\n"
    if op == "-":
        result = a - b
        return f"{a} - {b} = {result}\n"
    # multiply — keep small to avoid huge numbers
    a_small = rng.randint(-100, 100)
    b_small = rng.randint(-100, 100)
    return f"{a_small} * {b_small} = {a_small * b_small}\n"


def _algebra_problems(n: int, rng: random.Random) -> list[str]:
    problems = []
    for _ in range(n):
        kind = rng.randint(0, 1)
        if kind == 0:
            # Linear: a*x + b = c  →  x = (c - b) / a
            a = rng.randint(1, 20)
            b = rng.randint(-50, 50)
            c = rng.randint(-50, 50)
            # Compute exact rational solution without sympy
            num = c - b
            if num % a == 0:
                sol_str = f"x = {num // a}"
            else:
                from math import gcd
                g = gcd(abs(num), a)
                sol_str = f"x = {num // g}/{a // g}"
            problems.append(f"Solve {a}*x + {b} = {c}: {sol_str}\n")
        else:
            # Quadratic: x^2 + bx + c = 0  →  discriminant approach
            b_val = rng.randint(-10, 10)
            c_val = rng.randint(-20, 20)
            disc = b_val * b_val - 4 * c_val
            if disc < 0:
                problems.append(f"Solve x^2 + {b_val}*x + {c_val} = 0: no real solution\n")
            elif disc == 0:
                # x = -b/2; keep integer if possible
                num = -b_val
                if num % 2 == 0:
                    problems.append(f"Solve x^2 + {b_val}*x + {c_val} = 0: x = {num // 2}\n")
                else:
                    problems.append(f"Solve x^2 + {b_val}*x + {c_val} = 0: x = {num}/2\n")
            else:
                import math
                sqrt_disc = math.isqrt(disc)
                if sqrt_disc * sqrt_disc == disc:
                    x1 = (-b_val + sqrt_disc)
                    x2 = (-b_val - sqrt_disc)
                    def _fmt(n: int) -> str:
                        return str(n // 2) if n % 2 == 0 else f"{n}/2"
                    problems.append(
                        f"Solve x^2 + {b_val}*x + {c_val} = 0: x = {_fmt(x1)}, x = {_fmt(x2)}\n"
                    )
                else:
                    problems.append(
                        f"Solve x^2 + {b_val}*x + {c_val} = 0: x = (-{b_val} ± sqrt({disc})) / 2\n"
                    )
    return problems


def _problem_stream(rng: random.Random):
    """Yield encoded problem strings, alternating arithmetic and algebra."""
    algebra_buf: list[str] = []
    algebra_idx = 0
    toggle = 0
    while True:
        toggle = (toggle + 1) % 2
        if toggle == 0:
            yield _arithmetic_problem(rng).encode("utf-8")
        else:
            if algebra_idx >= len(algebra_buf):
                algebra_buf = _algebra_problems(64, rng)
                algebra_idx = 0
            if algebra_buf:
                yield algebra_buf[algebra_idx].encode("utf-8")
                algebra_idx += 1
            else:
                yield _arithmetic_problem(rng).encode("utf-8")


def main() -> None:
    args = _parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    shard_idx = 0
    bytes_written = 0
    buf = bytearray()

    def _flush(shard: int, data: bytes) -> None:
        path = args.out / f"math_{shard:04d}.bin"
        path.write_bytes(data)
        print(f"  wrote {path.name}  ({len(data):,} bytes)", flush=True)

    for chunk in _problem_stream(rng):
        buf.extend(chunk)
        bytes_written += len(chunk)

        if len(buf) >= SHARD_BYTES:
            _flush(shard_idx, bytes(buf[:SHARD_BYTES]))
            buf = buf[SHARD_BYTES:]
            shard_idx += 1
            print(f"progress: {bytes_written:,} / {args.target_bytes:,} bytes", flush=True)

        if bytes_written >= args.target_bytes:
            break

    if buf:
        _flush(shard_idx, bytes(buf))

    print(f"\nDone. {shard_idx + (1 if buf else 0)} shards, {bytes_written:,} bytes total.")


if __name__ == "__main__":
    main()
