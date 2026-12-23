"""CPU tests for scripted-generation seed filtering and train scripted-source refresh helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load(name: str, rel: str):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(name, root / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


gen = _load("generate_scripted_data_mod", "scripts/generate_scripted_data.py")
train = _load("train_mod", "scripts/train.py")


def test_seed_iter_skips_official_eval_seeds():
    it = gen._seed_iter(995, True)
    seeds = [next(it) for _ in range(60)]
    assert 1000 not in seeds and 1049 not in seeds
    assert seeds[:5] == [995, 996, 997, 998, 999]
    assert seeds[5] == 1050
    it2 = gen._seed_iter(995, False)
    seeds2 = [next(it2) for _ in range(60)]
    assert 1000 in seeds2 and 1049 in seeds2


def test_accepted_requires_full_reward_clean_metrics():
    good = {"tp": 1.0, "scc": 0.0, "sc": 0.0}
    assert gen._accepted(True, good, True)
    assert not gen._accepted(False, good, True)
    assert not gen._accepted(True, {**good, "tp": 0.5}, True)
    assert not gen._accepted(True, {**good, "scc": 1.0}, True)
    assert not gen._accepted(True, {**good, "sc": 1.0}, True)
    assert gen._accepted(True, {**good, "tp": 0.5}, False)


def test_scripted_roots_decay_and_new_store_detection(tmp_path):
    stores = tmp_path / "stores"
    for name in ("liftpot", "liftpot_g0001_plain"):
        d = stores / name
        d.mkdir(parents=True)
        (d / "meta.json").write_text("{}")
    roots, decays = train._scripted_roots_and_decays(
        tmp_path / "run", [stores], 100, decay=0.5, decay_steps=100)
    assert [r.name for r in roots] == ["liftpot", "liftpot_g0001_plain"]
    assert all(v == 1.0 for v in decays.values())
    # add a new generation at step 200: old roots decay, new one starts at 1.0
    d = stores / "liftpot_g0002_inject"
    d.mkdir()
    (d / "meta.json").write_text("{}")
    roots, decays = train._scripted_roots_and_decays(
        tmp_path / "run", [stores], 200, decay=0.5, decay_steps=100)
    assert decays["liftpot"] == 0.5
    assert decays["liftpot_g0001_plain"] == 0.5
    assert decays["liftpot_g0002_inject"] == 1.0
