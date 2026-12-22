"""Declarative run configuration, defaults, env overrides, and provenance helpers.

Resolution order (later wins):

1. built-in defaults (match the historical ``scripts/run.sh`` defaults)
2. ``configs/runs/<run>.toml`` (or an explicit ``--config`` path)
3. environment variables (``RUN``, ``STORES``, ``TRAIN_STEPS``, ...)
4. CLI overrides (``--run``, ``--task``, ...)

The resolved configuration is written to ``<run-dir>/config.resolved.toml`` and
included in ``<run-dir>/manifest.json``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

try:  # Python >= 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

TASK_POLICY = {
    "LiftPot": "liftpot",
    "LiftTray": "lifttray",
    "StackTwoBlocks": "stack",
    "StackSingleBookShelf": "shelfbook",
    "CubeHandover": "cubehandover",
    "PackBox": "packbox",
    "PickSingleBookFromTable": "pickbook",
    "RotateValve": "rotatevalve",
}
ALL_FAMILIES = tuple(TASK_POLICY)
ALL_POLICIES = tuple(TASK_POLICY.values())
RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class ConfigError(ValueError):
    """Raised for invalid configuration values or unknown keys."""


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RunSection:
    name: str = "run1"
    task: str = ""
    stores: str = "data/stores/scripted"
    families: tuple[str, ...] = ALL_FAMILIES
    policies: tuple[str, ...] = ALL_POLICIES
    cameras: tuple[str, ...] = ("head", "front", "external", "left_wrist", "right_wrist")
    resolution: int = 256


@dataclass(frozen=True)
class GenerateSection:
    episodes: int = 200
    seed0: int = 0


@dataclass(frozen=True)
class TrainSection:
    steps: int = 30000
    bc_steps: int = -1  # -1 means "follow steps"
    bc_only: bool = False
    resume_from: str = ""
    batch_size: int = 4
    lr: float = 5e-5
    weight_decay: float = 1e-10
    max_grad_norm: float = 10.0
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    warmup_steps: int = 1000
    decay_steps: int = -1  # -1 means "follow steps"; 0 disables cosine decay
    bc_decay_steps: int = -1  # -1 means "follow bc_steps"; 0 disables cosine decay
    min_lr: float = 2.5e-6
    awr_weighting: bool = False
    beta: float = 1.0
    max_weight: float = 20.0
    scripted_weight: float = 1.0
    rollout_weight: float = 1.0
    rollout_window: int = 6
    rollout_decay: float = 0.8
    rollout_decay_steps: int = 1000
    load_vlm_weights: bool = True
    log_every: int = 10
    save_every: int = 1000
    refresh_every: int = 20
    num_workers: int = 0
    seed: int = 0

    @property
    def resolved_bc_steps(self) -> int:
        return self.steps if self.bc_steps < 0 else self.bc_steps

    @property
    def resolved_decay_steps(self) -> int:
        return self.steps if self.decay_steps < 0 else self.decay_steps

    @property
    def resolved_bc_decay_steps(self) -> int:
        return self.resolved_bc_steps if self.bc_decay_steps < 0 else self.bc_decay_steps


@dataclass(frozen=True)
class ServeSection:
    host: str = "127.0.0.1"
    port: int = 8765
    device: str = "cuda:0"


@dataclass(frozen=True)
class CollectSection:
    episodes_per_family: int = 4
    rollouts_per_seed: int = 2
    noise: float = 0.01
    chunk_exec: int = 5
    workers: int = 1
    loop_rounds: int = 100
    loop_sleep: float = 30.0
    seed_base0: int = 6000
    seed_stride: int = 1000
    variation: str = "PositionAndOrientation"
    jpeg_quality: int = 95
    timeout: float = 300.0
    max_steps: int = 0
    egl_device: str = ""


@dataclass(frozen=True)
class EvalSection:
    episodes: int = 10
    seed_base: int = 2000000


@dataclass(frozen=True)
class GateSection:
    success: float = 0.70
    tp: float = 0.90
    require: bool = True


@dataclass(frozen=True)
class GpusSection:
    train: str = "0"
    serve: str = "1"
    collect: str = "1"


@dataclass(frozen=True)
class TrackingSection:
    enabled: bool = True
    backend_uri: str = ""
    artifact_root: str = ""
    experiment: str = "roboeval"


@dataclass(frozen=True)
class PathsSection:
    train_py: str = ""
    sim_py: str = ""
    ops_py: str = ""
    runs_dir: str = ""


@dataclass(frozen=True)
class HfSection:
    bucket: str = "kindredbluespirit/roboeval-sol-run"
    model_repo: str = "kindredbluespirit/roboeval-sol-smolvla"
    dataset_repo: str = "kindredbluespirit/roboeval-sol-data"


@dataclass(frozen=True)
class Config:
    root: Path
    run: RunSection = field(default_factory=RunSection)
    generate: GenerateSection = field(default_factory=GenerateSection)
    train: TrainSection = field(default_factory=TrainSection)
    serve: ServeSection = field(default_factory=ServeSection)
    collect: CollectSection = field(default_factory=CollectSection)
    eval: EvalSection = field(default_factory=EvalSection)
    gate: GateSection = field(default_factory=GateSection)
    gpus: GpusSection = field(default_factory=GpusSection)
    tracking: TrackingSection = field(default_factory=TrackingSection)
    paths: PathsSection = field(default_factory=PathsSection)
    hf: HfSection = field(default_factory=HfSection)

    # -- convenience properties ------------------------------------------- #
    @property
    def name(self) -> str:
        return self.run.name

    @property
    def run_dir(self) -> Path:
        return self.runs_dir / self.name

    @property
    def runs_dir(self) -> Path:
        return Path(self.paths.runs_dir)

    @property
    def stores(self) -> Path:
        p = Path(self.run.stores)
        return p if p.is_absolute() else self.root / p

    @property
    def train_py(self) -> Path:
        return Path(self.paths.train_py)

    @property
    def sim_py(self) -> Path:
        return Path(self.paths.sim_py)

    @property
    def ops_py(self) -> Path:
        return Path(self.paths.ops_py)

    @property
    def logs_dir(self) -> Path:
        return self.run_dir / "logs"

    @property
    def rollouts_dir(self) -> Path:
        return self.run_dir / "rollouts"

    @property
    def policies_dir(self) -> Path:
        return self.run_dir / "policies"


def default_config(root: str | Path, environ: Mapping[str, str] | None = None) -> Config:
    root = Path(root).resolve()
    env = os.environ if environ is None else environ
    return Config(
        root=root,
        run=RunSection(),
        generate=GenerateSection(),
        train=TrainSection(),
        serve=ServeSection(),
        collect=CollectSection(),
        eval=EvalSection(),
        gate=GateSection(),
        gpus=GpusSection(),
        tracking=TrackingSection(
            enabled=True,
            backend_uri=f"sqlite:///{root / 'var' / 'mlflow' / 'mlflow.db'}",
            artifact_root=str(root / "var" / "mlflow" / "artifacts"),
            experiment="roboeval",
        ),
        paths=PathsSection(
            train_py=_default_train_py(root),
            sim_py=_default_sim_py(root),
            ops_py=_default_ops_py(root),
            runs_dir=str(root / "runs"),
        ),
        hf=HfSection(
            bucket=_default_bucket(env),
            model_repo=env.get("RBE_MODEL_REPO", "kindredbluespirit/roboeval-sol-smolvla"),
            dataset_repo=env.get("RBE_DATASET_REPO", "kindredbluespirit/roboeval-sol-data"),
        ),
    )


def _default_train_py(root: Path) -> str:
    for cand in (root / ".venv" / "bin" / "python", root.parent / "lam" / ".venv" / "bin" / "python"):
        if cand.exists():
            return str(cand)
    return str(root / ".venv" / "bin" / "python")


def _default_ops_py(root: Path) -> str:
    for cand in (
        root / ".venv-ops" / "bin" / "python",
        root / ".venv" / "bin" / "python",
    ):
        if cand.exists():
            return str(cand)
    return _default_train_py(root)


def _default_sim_py(root: Path) -> str:
    for cand in (
        root / ".venv-sim" / "bin" / "python",
        Path("/home/user/unshared/robotics_root/RoboEval/.venv/bin/python"),
    ):
        if cand.exists():
            return str(cand)
    return str(root / ".venv-sim" / "bin" / "python")


def _default_bucket(env: Mapping[str, str]) -> str:
    if env.get("RBE_BUCKET"):
        return env["RBE_BUCKET"]
    if env.get("BUCKET"):
        return env["BUCKET"]
    return "kindredbluespirit/roboeval-sol-run"


# --------------------------------------------------------------------------- #
# Dict <-> dataclass helpers
# --------------------------------------------------------------------------- #

SECTIONS = {
    "run": RunSection,
    "generate": GenerateSection,
    "train": TrainSection,
    "serve": ServeSection,
    "collect": CollectSection,
    "eval": EvalSection,
    "gate": GateSection,
    "gpus": GpusSection,
    "tracking": TrackingSection,
    "paths": PathsSection,
    "hf": HfSection,
}


def config_to_dict(cfg: Config) -> dict[str, Any]:
    """Nested plain-Python dict (absolute paths as strings), suitable for JSON/TOML."""
    out: dict[str, Any] = {}
    for name, cls in SECTIONS.items():
        sec = getattr(cfg, name)
        d = {}
        for f in dataclasses.fields(cls):
            v = getattr(sec, f.name)
            if isinstance(v, tuple):
                v = list(v)
            d[f.name] = v
        out[name] = d
    return out


def flat_params(data: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten nested config dict into ``section.key = str(value)`` params."""
    out: dict[str, str] = {}
    for k, v in data.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, Mapping):
            out.update(flat_params(v, key))
        elif isinstance(v, (list, tuple)):
            out[key] = ",".join(str(x) for x in v)
        else:
            out[key] = str(v)
    return out


def _coerce(old: Any, new: Any) -> Any:
    if isinstance(old, bool):
        if isinstance(new, bool):
            return new
        if isinstance(new, str):
            low = new.strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
            raise ConfigError(f"invalid boolean {new!r}")
        raise ConfigError(f"expected boolean, got {new!r}")
    if isinstance(old, int):
        if isinstance(new, bool):
            raise ConfigError(f"expected int, got bool {new!r}")
        return int(new)
    if isinstance(old, float):
        return float(new)
    if isinstance(old, tuple):
        if isinstance(new, str):
            return tuple(x for x in new.replace(",", " ").split() if x)
        if isinstance(new, (list, tuple)):
            return tuple(str(x) for x in new)
        raise ConfigError(f"expected list/string for list field, got {new!r}")
    if isinstance(old, str):
        return str(new)
    return new


def apply_overrides(cfg: Config, overrides: Mapping[str, Mapping[str, Any]]) -> Config:
    """Return a new Config with dotted-section overrides applied and validated."""
    sections: dict[str, dict[str, Any]] = {}
    for name, cls in SECTIONS.items():
        sec = getattr(cfg, name)
        sections[name] = {f.name: getattr(sec, f.name) for f in dataclasses.fields(cls)}
        unknown = set(overrides.get(name, {})) - set(sections[name])
        if unknown:
            raise ConfigError(f"unknown config keys in [{name}]: {sorted(unknown)}")
        for k, v in overrides.get(name, {}).items():
            sections[name][k] = _coerce(sections[name][k], v)
        extra = set(overrides) - set(SECTIONS)
        if extra:
            raise ConfigError(f"unknown config sections: {sorted(extra)}")
    kwargs: dict[str, Any] = {"root": cfg.root}
    for name, cls in SECTIONS.items():
        kwargs[name] = cls(**sections[name])
    new = Config(**kwargs)
    validate_config(new)
    return new


# --------------------------------------------------------------------------- #
# Env overrides
# --------------------------------------------------------------------------- #

ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "STORES": ("run", "stores"),
    "FAMILIES": ("run", "families"),
    "POLICIES": ("run", "policies"),
    "CAMERAS": ("run", "cameras"),
    "RESOLUTION": ("run", "resolution"),
    "EPISODES": ("generate", "episodes"),
    "GENERATE_SEED0": ("generate", "seed0"),
    "TRAIN_STEPS": ("train", "steps"),
    "BC_STEPS": ("train", "bc_steps"),
    "BC_ONLY": ("train", "bc_only"),
    "RESUME_FROM": ("train", "resume_from"),
    "BATCH_SIZE": ("train", "batch_size"),
    "LR": ("train", "lr"),
    "WEIGHT_DECAY": ("train", "weight_decay"),
    "MAX_GRAD_NORM": ("train", "max_grad_norm"),
    "BETA1": ("train", "beta1"),
    "BETA2": ("train", "beta2"),
    "EPS": ("train", "eps"),
    "WARMUP_STEPS": ("train", "warmup_steps"),
    "DECAY_STEPS": ("train", "decay_steps"),
    "BC_DECAY_STEPS": ("train", "bc_decay_steps"),
    "MIN_LR": ("train", "min_lr"),
    "AWR_WEIGHTING": ("train", "awr_weighting"),
    "BETA": ("train", "beta"),
    "MAX_WEIGHT": ("train", "max_weight"),
    "SCRIPTED_WEIGHT": ("train", "scripted_weight"),
    "ROLLOUT_WEIGHT": ("train", "rollout_weight"),
    "ROLLOUT_WINDOW": ("train", "rollout_window"),
    "ROLLOUT_DECAY": ("train", "rollout_decay"),
    "ROLLOUT_DECAY_STEPS": ("train", "rollout_decay_steps"),
    "LOAD_VLM_WEIGHTS": ("train", "load_vlm_weights"),
    "LOG_EVERY": ("train", "log_every"),
    "SAVE_EVERY": ("train", "save_every"),
    "REFRESH_EVERY": ("train", "refresh_every"),
    "NUM_WORKERS": ("train", "num_workers"),
    "TRAIN_SEED": ("train", "seed"),
    "SERVE_HOST": ("serve", "host"),
    "PORT": ("serve", "port"),
    "SERVE_DEVICE": ("serve", "device"),
    "COLLECT_EPISODES": ("collect", "episodes_per_family"),
    "ROLLOUTS_PER_SEED": ("collect", "rollouts_per_seed"),
    "NOISE": ("collect", "noise"),
    "CHUNK_EXEC": ("collect", "chunk_exec"),
    "COLLECT_WORKERS": ("collect", "workers"),
    "LOOP_ROUNDS": ("collect", "loop_rounds"),
    "LOOP_SLEEP": ("collect", "loop_sleep"),
    "COLLECT_SEED_BASE0": ("collect", "seed_base0"),
    "COLLECT_SEED_STRIDE": ("collect", "seed_stride"),
    "MAX_STEPS": ("collect", "max_steps"),
    "EGL_DEVICE": ("collect", "egl_device"),
    "EVAL_EPISODES": ("eval", "episodes"),
    "EVAL_SEED_BASE": ("eval", "seed_base"),
    "BC_GATE_SUCCESS": ("gate", "success"),
    "BC_GATE_TP": ("gate", "tp"),
    "REQUIRE_BC_GATE": ("gate", "require"),
    "TRAIN_GPU": ("gpus", "train"),
    "SERVE_GPU": ("gpus", "serve"),
    "COLLECT_GPU": ("gpus", "collect"),
    "RBE_TRACKING": ("tracking", "enabled"),
    "MLFLOW_URI": ("tracking", "backend_uri"),
    "MLFLOW_ARTIFACT_ROOT": ("tracking", "artifact_root"),
    "MLFLOW_EXPERIMENT": ("tracking", "experiment"),
    "TRAIN_PY": ("paths", "train_py"),
    "SIM_PY": ("paths", "sim_py"),
    "OPS_PY": ("paths", "ops_py"),
    "RBE_RUNS_DIR": ("paths", "runs_dir"),
    "RBE_BUCKET": ("hf", "bucket"),
    "BUCKET": ("hf", "bucket"),
    "RBE_MODEL_REPO": ("hf", "model_repo"),
    "RBE_DATASET_REPO": ("hf", "dataset_repo"),
}


def env_overrides(environ: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for env_key, (section, key) in ENV_OVERRIDES.items():
        val = environ.get(env_key)
        if val is None or val == "":
            continue
        out.setdefault(section, {})[key] = val
    return out


# --------------------------------------------------------------------------- #
# File loading
# --------------------------------------------------------------------------- #


def load_config_file(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open("rb") as f:
        data = tomllib.load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a table")
    out: dict[str, dict[str, Any]] = {}
    for section, values in data.items():
        if section not in SECTIONS:
            raise ConfigError(f"{path}: unknown section [{section}]")
        if not isinstance(values, dict):
            raise ConfigError(f"{path}: [{section}] must be a table")
        out[section] = dict(values)
    return out


def _with_defaults_unchecked(cfg: Config, overrides: Mapping[str, Mapping[str, Any]]) -> Config:
    """Apply overrides without full validation (used to discover run name/task)."""
    sections: dict[str, dict[str, Any]] = {}
    for name, cls in SECTIONS.items():
        sec = getattr(cfg, name)
        values = {f.name: getattr(sec, f.name) for f in dataclasses.fields(cls)}
        for k, v in overrides.get(name, {}).items():
            if k in values:
                values[k] = _coerce(values[k], v)
        sections[name] = values
    kwargs: dict[str, Any] = {"root": cfg.root}
    for name, cls in SECTIONS.items():
        kwargs[name] = cls(**sections[name])
    return Config(**kwargs)


def _normalize_run_path(root: Path, run_dir: str) -> Path:
    p = Path(run_dir)
    return p if p.is_absolute() else (root / p)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def validate_config(cfg: Config) -> None:
    if not RUN_NAME_RE.match(cfg.run.name):
        raise ConfigError(
            f"invalid run name {cfg.run.name!r}; use letters/digits/._- (no spaces or slashes)"
        )
    unknown = [f for f in cfg.run.families if f not in TASK_POLICY]
    if unknown:
        raise ConfigError(f"unknown families: {unknown}; expected {list(TASK_POLICY)}")
    if cfg.run.resolution <= 0:
        raise ConfigError("resolution must be positive")
    if cfg.train.steps < 0 or cfg.train.bc_steps < -1 or cfg.train.batch_size <= 0:
        raise ConfigError(
            "train steps must be >= 0, bc_steps >= -1 (-1 follows steps), batch_size > 0"
        )
    if cfg.train.decay_steps < -1 or cfg.train.bc_decay_steps < -1:
        raise ConfigError("decay_steps/bc_decay_steps must be >= -1 (-1 follows steps)")
    if cfg.train.batch_size < 1 or cfg.train.num_workers < 0:
        raise ConfigError("batch_size must be > 0 and num_workers >= 0")
    if cfg.train.rollout_window < 0 or cfg.train.rollout_decay_steps < 0:
        raise ConfigError("rollout_window and rollout_decay_steps must be >= 0")
    if cfg.serve.port <= 0 or cfg.serve.port > 65535:
        raise ConfigError(f"invalid port {cfg.serve.port}")
    for thr in (cfg.gate.success, cfg.gate.tp):
        if not 0.0 <= thr <= 1.0:
            raise ConfigError("gate thresholds must be in [0, 1]")
    if cfg.collect.workers < 1:
        raise ConfigError("collect.workers must be >= 1")
    if cfg.collect.episodes_per_family < 1 or cfg.collect.rollouts_per_seed < 1:
        raise ConfigError("collect episodes/rollouts must be >= 1")
    if cfg.eval.episodes < 1:
        raise ConfigError("eval.episodes must be >= 1")
    if cfg.run.task and cfg.run.task not in TASK_POLICY:
        raise ConfigError(
            f"unknown task {cfg.run.task!r}; expected one of: {', '.join(TASK_POLICY)}"
        )
    for role in ("train", "serve", "collect"):
        if not str(getattr(cfg.gpus, role)).strip():
            raise ConfigError(f"gpus.{role} must be set")


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #


def resolve_config(
    *,
    root: str | Path | None = None,
    run: str | None = None,
    task: str | None = None,
    config_path: str | Path | None = None,
    cli_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Config:
    """Resolve the effective config for a run, merging defaults/config/env/CLI."""
    env = os.environ if environ is None else environ
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[3]

    # 1. determine run name (CLI > env RUN > config file/default)
    raw_run = run if run is not None else env.get("RUN")
    run_name_explicit = bool(raw_run)
    if raw_run:
        # accept "myrun", "runs/myrun", "/abs/path/runs/myrun" -> run name is basename
        raw_path = Path(raw_run)
        if raw_path.name in ("", ".", ".."):
            raise ConfigError(f"invalid run {raw_run!r}")
        name = raw_path.name
        run_dir_hint = raw_path if len(raw_path.parts) > 1 else None
    else:
        name = "run1"
        run_dir_hint = None

    cfg = default_config(root, env)

    # 2. load config file (explicit --config, otherwise configs/runs/<name>.toml if present)
    file_path: Path | None
    if config_path is not None:
        file_path = Path(config_path)
        if not file_path.is_absolute():
            file_path = root / file_path
    else:
        cand = root / "configs" / "runs" / f"{name}.toml"
        file_path = cand if cand.exists() else None
    file_overrides: dict[str, dict[str, Any]] = {}
    if file_path is not None:
        file_overrides = load_config_file(file_path)
    if not run_name_explicit and "run" in file_overrides and file_overrides["run"].get("name"):
        name = str(file_overrides["run"]["name"])

    # 3. build merge layers: file, env, CLI (task applies after loading)
    layers: list[dict[str, dict[str, Any]]] = []
    if file_overrides:
        layers.append(file_overrides)
    env_ov = env_overrides(env)
    if env_ov:
        layers.append(env_ov)
    ov_file = env.get("RBE_OVERRIDES_FILE")
    if ov_file:
        p = Path(ov_file)
        if p.exists():
            try:
                data = json.loads(p.read_text())
            except Exception as e:  # noqa: BLE001
                raise ConfigError(f"invalid overrides file {p}: {e}") from e
            if isinstance(data, dict) and data:
                layers.append({k: dict(v) for k, v in data.items()})
    if cli_overrides:
        layers.append({k: dict(v) for k, v in cli_overrides.items() if v})

    # fields where an empty string means "auto-detect / built-in default"
    auto_empty = {
        ("paths", "train_py"),
        ("paths", "sim_py"),
        ("paths", "ops_py"),
        ("paths", "runs_dir"),
        ("tracking", "backend_uri"),
        ("tracking", "artifact_root"),
        ("train", "resume_from"),
    }

    # apply run name from layer precedence
    explicit_sections: set[str] = set()
    merged: dict[str, dict[str, Any]] = {}
    for layer in layers:
        for section, values in layer.items():
            if section not in SECTIONS:
                raise ConfigError(f"unknown config section: {section}")
            unknown = set(values) - set(SECTIONS[section].__dataclass_fields__)
            if unknown:
                raise ConfigError(f"unknown config keys in [{section}]: {sorted(unknown)}")
            for key, val in values.items():
                if (section, key) in auto_empty and val == "":
                    continue
                explicit_sections.add(f"{section}.{key}")
                merged.setdefault(section, {})[key] = val
    # force resolved run name
    merged.setdefault("run", {})["name"] = name
    if cli_overrides and "run" in cli_overrides and "name" in cli_overrides["run"]:
        merged["run"]["name"] = str(cli_overrides["run"]["name"])

    effective_task = task if task is not None else env.get("TASK", "")
    if not effective_task:
        effective_task = str(merged.get("run", {}).get("task", ""))
    if effective_task:
        if effective_task not in TASK_POLICY:
            raise ConfigError(
                f"unknown task {effective_task!r}; expected one of: {', '.join(TASK_POLICY)}"
            )
        policy = TASK_POLICY[effective_task]
        merged.setdefault("run", {})["task"] = effective_task
        if "run.families" not in explicit_sections:
            merged["run"]["families"] = [effective_task]
        if "run.policies" not in explicit_sections:
            merged["run"]["policies"] = [policy]
        if "run.stores" not in explicit_sections:
            merged["run"]["stores"] = f"data/stores/tasks/{policy}"
        # single-task convenience: default run name to the scripted policy
        if not run_name_explicit and "run.name" not in explicit_sections:
            merged["run"]["name"] = policy
            name = policy
        elif not run_name_explicit and run_dir_hint is None and name == "run1" and file_path is None:
            merged["run"]["name"] = policy
            name = policy

    # run directory: explicit path arg wins, otherwise runs_dir/name
    if run_dir_hint is not None:
        rd = _normalize_run_path(root, str(run_dir_hint))
        merged.setdefault("paths", {})["runs_dir"] = str(rd.parent)

    cfg = _with_defaults_unchecked(cfg, merged)
    # if runs_dir came from env/cli relative path, normalize relative to root
    runs_dir = Path(cfg.paths.runs_dir)
    if not runs_dir.is_absolute():
        cfg = apply_overrides(cfg, {"paths": {"runs_dir": str((root / runs_dir).resolve())}})
    validate_config(cfg)
    return cfg


def resolve_config_file(
    *,
    root: str | Path | None = None,
    run: str | None = None,
    task: str | None = None,
    config_path: str | Path | None = None,
) -> tuple[Config, Path | None]:
    """Like resolve_config but also returns the config file path used (if any)."""
    env = os.environ
    root_p = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[3]
    cfg = resolve_config(root=root_p, run=run, task=task, config_path=config_path, environ=env)
    if config_path is not None:
        p = Path(config_path)
        return cfg, (p if p.is_absolute() else root_p / p)
    cand = root_p / "configs" / "runs" / f"{cfg.name}.toml"
    return cfg, (cand if cand.exists() else None)


# --------------------------------------------------------------------------- #
# Serialization
# --------------------------------------------------------------------------- #


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"unsupported TOML value: {type(v)}")


def dump_toml(data: Mapping[str, Any]) -> str:
    lines: list[str] = []
    for section, values in data.items():
        if not isinstance(values, Mapping):
            lines.append(f"{section} = {_toml_value(values)}")
            continue
        lines.append(f"[{section}]")
        for k, v in values.items():
            lines.append(f"{k} = {_toml_value(v)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_resolved_config(cfg: Config) -> Path:
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.run_dir / "config.resolved.toml"
    tmp = path.with_suffix(".toml.tmp")
    tmp.write_text(dump_toml(config_to_dict(cfg)))
    os.replace(tmp, path)
    return path
