#!/usr/bin/env python3
"""Compute GAE advantages for rollout stores (numpy only).

    python scripts/compute_advantages.py --stores runs/<run>/rollouts/round_0001 [...]

Writes arrays/advantage.npy into every rollout store (scripted stores are skipped).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboeval_sol.data.advantages import compute_advantages  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stores", nargs="+", type=Path, required=True)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--pos-threshold", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=2.0)
    p.add_argument("--use-pred-value", action="store_true",
                   help="use recorded pred_success/pred_stage heads as GAE baseline "
                        "(default: zero baseline)")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    result = compute_advantages(a.stores, lam=a.lam, pos_threshold=a.pos_threshold, clip=a.clip,
                                use_pred_value=a.use_pred_value)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
