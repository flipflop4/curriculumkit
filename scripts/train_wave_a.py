"""Wave A Phase 2 training script.

Trains the WaveAModel on mixed-domain byte data with gradient checkpointing,
INT8 Adam (bitsandbytes), and optional probe execution at each checkpoint.

Usage:
    python scripts/train_wave_a.py \\
      --scale micro \\
      --data-dir /path/to/data \\
      --out-dir /path/to/checkpoints \\
      --total-bytes 5_000_000_000 \\
      --checkpoint-every-bytes 500_000_000 \\
      --effective-batch-bytes 262_144 \\
      --micro-batch 1

Smoke-test (10 steps, CPU or local GPU):
    python scripts/train_wave_a.py \\
      --scale micro \\
      --data-dir tests/fixtures/data \\
      --out-dir /tmp/wave_a_smoke \\
      --steps 10 \\
      --micro-batch 1 \\
      --effective-batch-bytes 16384
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Generator

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as grad_ckpt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import bitsandbytes as bnb  # type: ignore[import-not-found]
    _HAS_BNB = True
except (ImportError, RuntimeError):
    _HAS_BNB = False

from core.trace import TraceWriter
from core.trace_summary import render_summary
from models.config import WaveAConfig
from models.wave_a_model import WaveAModel
from probes.calibration import run_calibration_probe
from probes.source_monitoring import run_source_monitoring_probe
from probes.voe import run_voe_probe

DOMAIN_WEIGHTS: dict[str, float] = {"lang": 0.60, "vision": 0.10, "math": 0.10, "code": 0.20}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave A Phase 2 training script")
    p.add_argument("--scale", default="micro", choices=["tiny", "micro", "wave_a"])
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--total-bytes", type=int, default=5_000_000_000)
    p.add_argument("--checkpoint-every-bytes", type=int, default=500_000_000)
    p.add_argument("--effective-batch-bytes", type=int, default=262_144)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=3e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--lewm-checkpoint", type=Path, default=None)
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--probe-after-checkpoint", action="store_true")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data stream
# ---------------------------------------------------------------------------


def _collect_domain_files(data_dir: Path) -> dict[str, list[Path]]:
    result: dict[str, list[Path]] = {}
    for domain in ("lang", "vision", "math", "code"):
        d = data_dir / domain
        if d.is_dir():
            files = sorted(d.glob("*.bin"))
            if files:
                result[domain] = files
    return result


def _byte_stream(files: list[Path], seq_len: int) -> Generator[bytes, None, None]:
    """Yield fixed-length byte sequences from files, cycling indefinitely."""
    all_data = bytearray()
    for f in files:
        all_data.extend(f.read_bytes())
    if not all_data:
        return

    if len(all_data) < seq_len:
        # File pool smaller than one sequence: replicate until large enough.
        while len(all_data) < seq_len:
            all_data.extend(all_data)

    pos = 0
    while True:
        end = pos + seq_len
        if end <= len(all_data):
            yield bytes(all_data[pos:end])
            pos = end
        else:
            tail = bytes(all_data[pos:])
            head = bytes(all_data[: seq_len - len(tail)])
            yield tail + head
            pos = seq_len - len(tail)

        if pos >= len(all_data):
            pos = 0


def _mixed_stream(
    domain_files: dict[str, list[Path]],
    seq_len: int,
    rng: torch.Generator,
) -> Generator[tuple[bytes, str], None, None]:
    """Yield (bytes, domain) tuples mixed by DOMAIN_WEIGHTS proportion."""
    domains = list(domain_files.keys())
    raw_weights = [DOMAIN_WEIGHTS.get(d, 1.0 / len(domains)) for d in domains]
    total = sum(raw_weights)
    weights = torch.tensor([w / total for w in raw_weights])
    streams = {d: _byte_stream(domain_files[d], seq_len) for d in domains}

    while True:
        idx = int(torch.multinomial(weights, num_samples=1, generator=rng).item())
        domain = domains[idx]
        try:
            data = next(streams[domain])
        except StopIteration:
            streams[domain] = _byte_stream(domain_files[domain], seq_len)
            try:
                data = next(streams[domain])
            except StopIteration:
                break
        yield data, domain


# ---------------------------------------------------------------------------
# Gradient checkpointing
# ---------------------------------------------------------------------------


def _enable_gradient_checkpointing(model: WaveAModel) -> None:
    """Wrap each LoopBlock.forward with torch.utils.checkpoint.

    The MoE balance_bias buffer is snapshotted before each forward call and
    restored before gradient-checkpointing's recomputation pass so that expert
    routing is identical on recompute (otherwise tensor shapes mismatch).
    """
    for block in model.loop.blocks:
        orig = block.forward
        moe = block.moe

        def _make(fwd, m):
            def _ckpt(x: torch.Tensor) -> torch.Tensor:
                bias_snap = m.balance_bias.clone()
                util_snap = m.utilization.clone()

                def _deterministic(inp: torch.Tensor) -> torch.Tensor:
                    m.balance_bias.data.copy_(bias_snap)
                    m.utilization.data.copy_(util_snap)
                    return fwd(inp)

                return grad_ckpt.checkpoint(_deterministic, x, use_reentrant=False)

            return _ckpt

        block.forward = _make(orig, moe)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

_KEEP_LAST = 5
_KEEP_EVERY = 5


def _save_checkpoint(
    model: WaveAModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    bytes_seen: int,
    step: int,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"ckpt_{bytes_seen:013d}.pt"
    torch.save(
        {
            "bytes_seen": bytes_seen,
            "step": step,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "config": dataclasses.asdict(model.cfg),
        },
        path,
    )

    # Prune: keep last KEEP_LAST; also keep every KEEP_EVERY-th by ordinal.
    all_ckpts = sorted(out_dir.glob("ckpt_*.pt"))
    to_keep = set(all_ckpts[-_KEEP_LAST:])
    for ordinal, p in enumerate(all_ckpts, start=1):
        if ordinal % _KEEP_EVERY == 0:
            to_keep.add(p)
    for p in all_ckpts:
        if p not in to_keep and p != path:
            p.unlink(missing_ok=True)

    return path


# ---------------------------------------------------------------------------
# Probe runner
# ---------------------------------------------------------------------------


def _probe_samples(
    model: WaveAModel,
    device: torch.device,
    n: int = 8,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    seq_len = model.cfg.patch_size * min(model.cfg.max_patches, 32)
    samples = []
    for _ in range(n):
        byte_ids = torch.randint(0, model.cfg.vocab_size, (1, seq_len), dtype=torch.long, device=device)
        correctness = torch.tensor([float(torch.rand(1).item() > 0.5)])
        samples.append((byte_ids, correctness))
    return samples


def run_probes(
    model: WaveAModel,
    lewm,
    out_dir: Path,
    step: int,
    trace: TraceWriter,
) -> None:
    probe_dir = out_dir / "probes" / f"step_{step:07d}"
    probe_dir.mkdir(parents=True, exist_ok=True)
    stage = "wave_a_phase2"
    device = next(model.parameters()).device

    try:
        samples = _probe_samples(model, device)
        run_calibration_probe(model, samples, trace=trace, stage=stage, checkpoint=step)
    except Exception as exc:
        print(f"  [probe] calibration failed: {exc}", flush=True)

    if lewm is not None:
        try:
            from probes.synthetic_physics import make_dataset
            possible, impossible = make_dataset(n_possible=4, n_impossible=4, frame_size=16, timesteps=4)
            run_voe_probe(model, lewm, possible, impossible, trace=trace, stage=stage, checkpoint=step)
        except Exception as exc:
            print(f"  [probe] voe failed: {exc}", flush=True)

    try:
        injected = [
            "The capital of France is Paris.",
            "Water boils at 100 degrees Celsius.",
            "E equals mc squared.",
        ]
        novel = [
            "The moon is made of green cheese.",
            "2 plus 2 equals 5.",
            "Dragons breathe ice.",
        ]
        run_source_monitoring_probe(
            model, injected, novel, trace=trace, stage=stage, checkpoint=step
        )
    except Exception as exc:
        print(f"  [probe] source_monitoring failed: {exc}", flush=True)

    try:
        render_summary(trace.path, probe_dir)
    except Exception as exc:
        print(f"  [probe] render_summary failed: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Device and dtype
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_type = device.type
    torch_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    use_amp = device_type == "cuda"
    # GradScaler only for fp16; bf16 has sufficient dynamic range without it.
    if use_amp and args.dtype == "fp16":
        scaler = torch.amp.GradScaler("cuda")
    else:
        scaler = torch.amp.GradScaler("cuda", enabled=False)

    # Model
    cfg = WaveAConfig.from_scale(args.scale)
    model = WaveAModel(cfg).to(device)
    if not args.no_gradient_checkpointing:
        _enable_gradient_checkpointing(model)

    seq_len = cfg.patch_size * cfg.max_patches

    # Optimizer — INT8 Adam only on CUDA. bitsandbytes can import on CPU-only
    # runs, but its 8-bit optimizer state must live on GPU tensors.
    use_bnb = _HAS_BNB and device_type == "cuda"
    if use_bnb:
        optimizer: torch.optim.Optimizer = bnb.optim.AdamW8bit(
            model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95)
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95)
        )

    # Total gradient steps for scheduler
    if args.steps is not None:
        total_steps = args.steps
    else:
        total_steps = max(1, args.total_bytes // args.effective_batch_bytes)

    scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=args.lr_min
    )

    # LeWM (optional)
    lewm = None
    if args.lewm_checkpoint is not None:
        from models.lewm import LeWM
        lewm = LeWM()
        lewm.load_state_dict(torch.load(args.lewm_checkpoint, map_location=device))
        lewm.freeze()
        lewm.to(device)

    # Data
    domain_files = _collect_domain_files(args.data_dir)
    if not domain_files:
        print(f"ERROR: no domain subdirectories with .bin files found in {args.data_dir}", file=sys.stderr)
        sys.exit(1)

    rng = torch.Generator()
    rng.manual_seed(42)
    data_stream = _mixed_stream(domain_files, seq_len, rng)

    # Trace
    trace_path = args.out_dir / "trace.jsonl"
    trace = TraceWriter(trace_path, run_id="wave_a_phase2")
    trace.start_run("wave_a_phase2", dataclasses.asdict(cfg))

    # Gradient accumulation setup
    accum_steps = max(1, args.effective_batch_bytes // (seq_len * args.micro_batch))

    model.train()
    bytes_seen = 0
    grad_step = 0
    accumulated = 0
    next_ckpt_bytes = args.checkpoint_every_bytes
    optimizer.zero_grad()

    print(
        f"scale={args.scale}  device={device}  dtype={args.dtype}  "
        f"optimizer={'AdamW8bit' if use_bnb else 'AdamW'}  "
        f"grad_ckpt={not args.no_gradient_checkpointing}",
        flush=True,
    )
    print(
        f"seq_len={seq_len}  accum_steps={accum_steps}  "
        f"total_steps={total_steps}  domains={list(domain_files.keys())}",
        flush=True,
    )

    for raw_bytes, _domain in data_stream:
        byte_ids = torch.tensor(list(raw_bytes), dtype=torch.long, device=device).unsqueeze(0)
        if byte_ids.shape[1] < 2:
            continue

        with torch.autocast(device_type=device_type, dtype=torch_dtype, enabled=use_amp):
            logits = model(byte_ids)  # (1, S, vocab_size)
            targets = byte_ids[:, 1:]
            loss = (
                F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), targets.reshape(-1))
                / accum_steps
            )

        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()

        bytes_seen += len(raw_bytes)
        accumulated += 1

        if accumulated >= accum_steps:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad()
            accumulated = 0
            grad_step += 1

            if grad_step <= 3 or grad_step % max(1, total_steps // 20) == 0:
                print(
                    f"step={grad_step:>6}  bytes={bytes_seen:>14,}  "
                    f"loss={loss.item() * accum_steps:.4f}  lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )

            if bytes_seen >= next_ckpt_bytes:
                ckpt_path = _save_checkpoint(model, optimizer, scheduler, bytes_seen, grad_step, args.out_dir)
                print(f"[ckpt] {ckpt_path.name}", flush=True)
                if args.probe_after_checkpoint:
                    run_probes(model, lewm, args.out_dir, grad_step, trace)
                next_ckpt_bytes += args.checkpoint_every_bytes

            # Stop conditions
            if args.steps is not None and grad_step >= args.steps:
                break
            if args.steps is None and bytes_seen >= args.total_bytes:
                break

    # Final checkpoint
    final_path = _save_checkpoint(model, optimizer, scheduler, bytes_seen, grad_step, args.out_dir)
    print(f"[ckpt] final: {final_path.name}", flush=True)

    trace.end_run(success=True)
    trace.close()
    print(f"Done.  steps={grad_step}  bytes_seen={bytes_seen:,}", flush=True)


if __name__ == "__main__":
    main()
