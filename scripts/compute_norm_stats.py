#!/usr/bin/env python3
"""Compute MEAN_STD state/action normalisation stats from stores (numpy only)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboeval_sol.data.normalize import compute_norm_stats  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stores", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=200_000)
    p.add_argument("--max-action-chunks", type=int, default=20_000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    stats = compute_norm_stats(a.stores, max_frames=a.max_frames, max_action_chunks=a.max_action_chunks, seed=a.seed)
    stats.save(a.out)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
