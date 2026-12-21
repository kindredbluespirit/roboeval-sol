"""CPU tests for RoboEval-specific RL algorithms, losses and the smolvla_roboeval integration."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from lerobot.rl.algorithms.configs import RLAlgorithmConfig

from roboeval_sol.rl import (
    AWRAlgorithm,
    AWRConfig,
    GRPOAlgorithm,
    GRPOConfig,
    OnPolicyTrainer,
    PPOAlgorithm,
    PPOConfig,
    RECAPAlgorithm,
    RECAPConfig,
    RoboEvalAlgorithmConfig,
    awr_weights,
    compute_gae,
    get_algorithm_class,
    make_algorithm,
    make_algorithm_config,
    masked_mean,
    require_advantage,
)
from roboeval_sol.rl.losses import group_normalize


class _RecordingPolicy(nn.Module):
    """Minimal policy recording the batch it sees and returning a constant per-sample loss."""

    def __init__(self, constant: float = 1.0) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(float(constant)))
        self.batches: list[dict[str, object]] = []

    def forward(self, batch: dict[str, torch.Tensor], reduction: str = "mean"):
        self.batches.append(dict(batch))
        advantage = torch.as_tensor(batch.get("advantage", torch.zeros(1)))
        per_sample = self.bias + torch.zeros(advantage.shape[0], dtype=torch.float32)
        if reduction == "none":
            return per_sample, {"loss": float(per_sample.detach().mean())}
        return per_sample.mean(), {"loss": float(per_sample.detach().mean())}


class _ConstantCritic(nn.Module):
    def __init__(self, value: float = 0.0) -> None:
        super().__init__()
        self.value_param = nn.Parameter(torch.tensor(float(value)))

    def value(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.value_param.expand(batch["advantage"].shape[0])


class _LogProbPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(()))
        self.batches: list[dict[str, object]] = []

    def action_log_prob(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        self.batches.append(dict(batch))
        return torch.zeros(batch["advantage"].shape[0], dtype=torch.float32) + 0.0 * self.w


def test_algorithm_registration_factory_and_config():
    for name, config_cls, algo_cls in (
        ("awr", AWRConfig, AWRAlgorithm),
        ("recap", RECAPConfig, RECAPAlgorithm),
        ("ppo", PPOConfig, PPOAlgorithm),
        ("grpo", GRPOConfig, GRPOAlgorithm),
    ):
        assert RLAlgorithmConfig.get_choice_class(name) is config_cls
        assert get_algorithm_class(name) is algo_cls
        assert issubclass(config_cls, RoboEvalAlgorithmConfig)
    cfg = make_algorithm_config("recap", beta=2.0)
    assert isinstance(cfg, RECAPConfig)
    assert cfg.type == "recap"
    assert cfg.beta == 2.0
    assert not cfg.use_awr_weighting
    algo = make_algorithm(cfg, _RecordingPolicy())
    assert isinstance(algo, RECAPAlgorithm)


def test_require_advantage_requires_continuous_singular_key():
    adv = torch.tensor([1.5, -0.5])
    assert torch.equal(require_advantage({"advantage": adv}, algorithm="RECAP"), adv)
    assert torch.equal(
        require_advantage({"advantage": adv[:, None]}, algorithm="RECAP"), adv
    )
    with pytest.raises(KeyError, match="continuous normalised 'advantage'"):
        require_advantage({"advantages": adv}, algorithm="RECAP")
    with pytest.raises(KeyError, match="continuous normalised 'advantage'"):
        require_advantage({}, algorithm="AWR")
    with pytest.raises(ValueError, match="shape \\[B\\]"):
        require_advantage({"advantage": adv[:, None, None]}, algorithm="RECAP")


def test_awr_uses_continuous_advantage_and_does_not_inject_binary_key():
    policy = _RecordingPolicy(constant=1.0)
    algo = AWRAlgorithm(policy, AWRConfig(beta=1.0, max_weight=20.0))
    advantage = torch.tensor([2.0, 0.0])
    loss, metrics = algo.compute_loss({"advantage": advantage})
    expected = (math.exp(2.0) + 1.0) / 2.0
    assert loss.item() == pytest.approx(expected, rel=1e-5)
    assert metrics["awr_weight_mean"] == pytest.approx(expected, rel=1e-5)
    assert metrics["policy_loss"] == pytest.approx(1.0)
    seen = policy.batches[-1]
    assert torch.equal(seen["advantage"], advantage)
    assert "advantage_conditioned" not in seen


def test_recap_conditions_without_binary_key_and_awr_weighting_is_opt_in():
    advantage = torch.tensor([2.0, -1.0])
    policy = _RecordingPolicy(constant=1.0)
    algo = RECAPAlgorithm(policy, RECAPConfig())
    loss, metrics = algo.compute_loss({"advantage": advantage})
    assert loss.item() == pytest.approx(1.0)
    assert metrics["recap_weight_mean"] == pytest.approx(1.0)
    assert metrics["recap_advantage_mean"] == pytest.approx(0.5)
    seen = policy.batches[-1]
    assert torch.equal(seen["advantage"], advantage)
    assert "advantage_conditioned" not in seen

    weighted_policy = _RecordingPolicy(constant=1.0)
    weighted = RECAPAlgorithm(
        weighted_policy, RECAPConfig(use_awr_weighting=True, beta=1.0, max_weight=20.0)
    )
    loss, metrics = weighted.compute_loss({"advantage": advantage})
    expected = (math.exp(2.0) + math.exp(-1.0)) / 2.0
    assert loss.item() == pytest.approx(expected, rel=1e-5)
    assert metrics["recap_weight_mean"] == pytest.approx(expected, rel=1e-5)


def test_optimizer_stage_lr_schedule_and_betas():
    algo = RECAPAlgorithm(
        _RecordingPolicy(),
        RECAPConfig(
            learning_rate=1e-3,
            warmup_steps=10,
            decay_steps=20,
            min_lr=1e-4,
            betas=(0.9, 0.95),
        ),
    )
    assert algo._lr_for_step(0) == pytest.approx(1e-4)
    assert algo._lr_for_step(9) == pytest.approx(1e-3)
    assert algo._lr_for_step(10) == pytest.approx(1e-3)
    assert 1e-4 < algo._lr_for_step(15) < 1e-3
    assert algo._lr_for_step(20) == pytest.approx(1e-4)
    opt = algo._optimizer()
    assert opt.param_groups[0]["betas"] == (0.9, 0.95)
    constant = RECAPAlgorithm(_RecordingPolicy(), RECAPConfig(learning_rate=2e-5, decay_steps=0))
    assert constant._lr_for_step(123) == pytest.approx(2e-5)


def test_recap_metrics_include_source_action_loss():
    from test_smolvla_roboeval import _batch, _tiny_policy

    policy = _tiny_policy(train_expert_only=False)
    batch = _batch(with_targets=True)
    batch["is_scripted"] = torch.tensor([1.0, 0.0])
    loss, metrics = policy(batch, reduction="none")
    assert "action_loss_scripted" in metrics
    assert "action_loss_rollout" in metrics


def test_recap_critic_loss_and_missing_critic_error():
    advantage = torch.tensor([1.0, 0.0])
    batch = {"advantage": advantage, "returns": torch.tensor([1.0, 1.0])}
    policy = _RecordingPolicy(constant=1.0)
    critic = _ConstantCritic(value=0.0)
    algo = RECAPAlgorithm(policy, RECAPConfig(critic_loss_coef=0.5), critic=critic)
    loss, metrics = algo.compute_loss(batch)
    assert metrics["recap_critic_loss"] == pytest.approx(1.0)
    assert loss.item() == pytest.approx(1.5)

    no_critic = RECAPAlgorithm(_RecordingPolicy(), RECAPConfig(critic_loss_coef=0.5))
    with pytest.raises(ValueError, match="neither a critic nor a policy"):
        no_critic.compute_loss(batch)


def test_ppo_and_grpo_use_singular_advantage_key():
    policy = _LogProbPolicy()
    batch = {
        "advantage": torch.tensor([1.0, -1.0]),
        "old_log_probs": torch.zeros(2),
        "action": torch.zeros(2, 1),
    }
    ppo_loss, _ = PPOAlgorithm(policy, PPOConfig()).compute_loss(batch)
    assert torch.isfinite(ppo_loss)
    assert "advantages" not in policy.batches[-1]
    grpo_loss, _ = GRPOAlgorithm(policy, GRPOConfig()).compute_loss(batch)
    assert torch.isfinite(grpo_loss)
    assert "advantages" not in policy.batches[-1]


def test_loss_helpers():
    weights = awr_weights(torch.tensor([0.0, 1.0]), beta=1.0, max_weight=None)
    assert torch.allclose(weights, torch.tensor([1.0, math.e]))
    assert masked_mean(torch.tensor([1.0, 3.0]), torch.tensor([1.0, 0.0])).item() == 1.0

    rewards = torch.tensor([[1.0], [2.0]])
    values = torch.zeros(2, 1)
    dones = torch.zeros(2, 1)
    advantages, returns = compute_gae(rewards, values, dones, gamma=1.0, gae_lambda=1.0)
    assert torch.allclose(advantages, torch.tensor([[3.0], [2.0]]))
    assert torch.allclose(returns, advantages)

    norm = group_normalize(torch.tensor([[1.0, 3.0]]))
    assert norm.shape == (1, 2)
    assert torch.allclose(norm.mean(), torch.tensor(0.0), atol=1e-5)


def test_recap_update_and_trainer_with_recording_policy():
    policy = _RecordingPolicy(constant=1.0)
    algo = RECAPAlgorithm(policy, RECAPConfig(learning_rate=1e-2))
    batch = {"advantage": torch.tensor([2.0, -1.0]), "action": torch.zeros(2, 1)}
    stats = algo.update(iter([batch]))
    assert stats.extra["num_samples"] == 2.0
    assert stats.extra["optimization_step"] == 1.0
    assert stats.losses["recap_loss"] == pytest.approx(1.0)
    assert algo.optimization_step == 1

    calls = {"n": 0}

    def rollout_fn(pol):
        calls["n"] += 1
        return batch

    trainer = OnPolicyTrainer(
        algo,
        rollout_fn,
        epochs=2,
        minibatch_size=1,
        shuffle=False,
    )
    trainer_stats = trainer.train_step()
    assert calls["n"] == 1
    assert trainer_stats.extra["num_samples"] == 2.0
    assert "recap_loss" in trainer_stats.losses


@pytest.mark.parametrize("algorithm_cls,config_cls,metric", [
    (AWRAlgorithm, AWRConfig, "awr_loss"),
    (RECAPAlgorithm, RECAPConfig, "recap_loss"),
])
def test_smolvla_roboeval_policy_accepts_continuous_advantage(algorithm_cls, config_cls, metric):
    from test_smolvla_roboeval import _batch, _tiny_policy

    policy = _tiny_policy(train_expert_only=False)
    batch = _batch(with_targets=True)
    algo = algorithm_cls(policy, config_cls())
    loss, metrics = algo.compute_loss(batch)
    assert torch.isfinite(loss)
    assert metric in metrics
    assert "policy_action_loss" in metrics
    assert "advantage_conditioned" not in batch
