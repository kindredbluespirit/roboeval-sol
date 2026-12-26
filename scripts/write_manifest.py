#!/usr/bin/env python3
"""Write <run>/manifest.json (git state, packages, env) for provenance.

    PYTHONPATH=src python scripts/write_manifest.py --run runs/my_run [--force]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboeval_sol.ops.provenance import write_manifest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--task", default=None)
    a = p.parse_args()
    extra = {"task": a.task} if a.task else None
    path = write_manifest(ROOT, a.run, extra=extra, force=a.force)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
