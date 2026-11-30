"""RISE-DMD reward-field training and student projection."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Optional

import torch

from rise_dmd.rewards.rewards import multi_score, get_scorer_models
from rise_dmd.models.ema import EMAModuleWrapper
from rise_dmd.checkpoint import load_adapters, load_selected_training_state
from rise_dmd.backbone import SD35TrainingState
from rise_dmd.losses import (
    cosine_decay,
    dmd_loss,
    fake_score_loss,
)
from rise_dmd.utils.common import create_autocast_context, return_decay
from rise_dmd.utils.benchmark import BenchmarkPhases


@dataclass(frozen=True)
class DiffusionNFTLossConfig:
    beta: float = 1.0
    advantage_clip_max: float = 5.0
    # c=5 used to multiply the policy term; after removing that arbitrary
    # scale, 2e-5 preserves the historical reference-to-policy ratio.
    reference_weight: float = 2e-5
    normalization_floor: float = 1e-5


@dataclass
class RewardBufferEntry:
    x0: torch.Tensor
    trajectory_states: torch.Tensor
    trajectory_timesteps: torch.Tensor
    model_kwargs: dict[str, torch.Tensor]
    global_rewards: Optional[torch.Tensor] = None
    global_reward_components: dict[str, torch.Tensor] = field(
        default_factory=dict
    )
    advantages: Optional[torch.Tensor] = None
    prompts: Optional[list] = None
    metadata: Optional[list] = None
    group_index: int = -1



_FIELD_RNG_STAGE_IDS = {
    "fake_fit": 1,
    "reward_fit": 2,
    "reward_direction": 3,
    "student_reward": 4,
    "prompt_diagnostic": 5,
    "student_trajectory": 6,
}
_TORCH_SEED_MASK = (1 << 63) - 1


def direction_diagnostic_due(
    global_step: int, every: int, repeats: int
) -> bool:
    """Return whether the legacy diagnostic interval is due.

    The training path no longer calls this helper; it remains only so old
    analysis code can fail or inspect its schedule without changing training.
    """
    if int(every) < 0 or int(repeats) < 0:
        raise ValueError("diagnostic interval and repeats must be non-negative")
    return (
        int(every) > 0
        and int(repeats) > 0
        and int(global_step) % int(every) == 0
    )

SUPPORTED_TRAINING_REWARDS = frozenset(
    {"geneval", "ocr", "pickscore", "clipscore", "hpsv2"}
)


def resolve_reward_weights(reward_name, reward_weights=None):
    """Resolve legacy single rewards and the explicit multi-reward mixture."""
    weights = {
        str(name): float(weight)
        for name, weight in (reward_weights or {}).items()
    }
    if reward_name == "multi":
        if not weights:
            raise ValueError("multi-reward training requires reward weights")
    elif weights:
        raise ValueError("reward weights require reward_name='multi'")
    else:
        weights = {str(reward_name): 1.0}
    unknown = set(weights).difference(SUPPORTED_TRAINING_REWARDS)
    if unknown:
        raise ValueError(f"unsupported training rewards: {sorted(unknown)}")
    if any(
        not math.isfinite(weight) or weight <= 0.0
        for weight in weights.values()
    ):
        raise ValueError("reward weights must be finite and positive")
    return weights


def diffusion_nft_ema_decay_type(
    prompt_type: str, configured_type: str = "auto"
) -> int:
    """Resolve the dataset default or an explicit decay-type ablation."""
    configured_type = str(configured_type)
    if configured_type == "auto":
        return 2 if str(prompt_type) == "general_ocr" else 1
    explicit_types = {"type1": 1, "type2": 2}
    try:
        return explicit_types[configured_type]
    except KeyError as error:
        raise ValueError(
            "reward_fake EMA decay type must be auto, type1, or type2"
        ) from error


def diffusion_nft_old_policy_decay(
    optimization_step: int, decay_type: int = 1
) -> float:
    """Official DiffusionNFT rollout old-policy decay schedules.

    The detached old field is softly updated after every reward-field optimizer
    Type 1 uses ``min(0.001*i, 0.5)``. Type 2, used for OCR, stays at zero
    through step 75 and then uses ``min(0.0075*(i-75), 0.999)``. ``i`` is the
    one-based completed reward optimizer update.
    """
    step = int(optimization_step)
    if step < 0:
        raise ValueError("optimization_step must be non-negative")
    if int(decay_type) not in {1, 2}:
        raise ValueError("DiffusionNFT EMA decay type must be 1 or 2")
    return float(return_decay(step, int(decay_type)))


def resolve_reward_fake_ema_decay(
    optimization_step: int,
    schedule: str,
    fixed_decay: float,
    decay_type: int = 1,
) -> float:
    """Resolve the reward-field old-policy EMA coefficient.

    ``dynamic`` is DiffusionNFT's paper schedule.  ``fixed`` is an explicit
    ablation and is intentionally separate from the EMA wrapper's constructor
    default so a per-step override cannot silently change the experiment.
    """
    if schedule == "dynamic":
        return diffusion_nft_old_policy_decay(optimization_step, decay_type)
    if schedule == "fixed":
        decay = float(fixed_decay)
        if not 0.0 <= decay < 1.0:
            raise ValueError("fixed reward EMA decay must be in [0, 1)")
        return decay
    raise ValueError(f"unknown reward EMA schedule: {schedule!r}")


def field_rng_seed(
    *,
    seed: int,
    global_step: int,
    process_index: int,
    stage: str,
    inner_step: int = 0,
    microbatch_index: int = 0,
    time_index: int = 0,
) -> int:
    """Derive a stable phase-local seed without relying on Python hashing."""
    if stage not in _FIELD_RNG_STAGE_IDS:
        raise ValueError(f"unknown field RNG stage: {stage}")
    components = (
        seed,
        global_step,
        process_index,
        _FIELD_RNG_STAGE_IDS[stage],
        inner_step,
        microbatch_index,
        time_index,
    )
    if any(int(value) < 0 for value in components):
        raise ValueError("field RNG seed components must be non-negative")
    mixed = 0x1E35A7BD4C2F8091 & _TORCH_SEED_MASK
    for component in components:
        mixed ^= (
            int(component)
            + 0x9E3779B97F4A7C15
            + ((mixed << 6) & _TORCH_SEED_MASK)
            + (mixed >> 2)
        ) & _TORCH_SEED_MASK
        mixed &= _TORCH_SEED_MASK
    return mixed


def sample_field_sigmas(
    batch_size: int,
    *,
    method: str,
    shift: float,
    device: torch.device,
    sigma_min: float,
    sigma_max: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample continuous flow times, optionally using the SD3 shift transform."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if method not in {"uniform", "shifted_uniform"}:
        raise ValueError("field time sampling must be uniform or shifted_uniform")
    if shift <= 0:
        raise ValueError("field time shift must be positive")
    sigma = torch.rand(
        batch_size,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    if method == "shifted_uniform":
        sigma = float(shift) * sigma / (1.0 + (float(shift) - 1.0) * sigma)
    return sigma.clamp(float(sigma_min), float(sigma_max))


def advantages_to_probability(
    advantages: torch.Tensor, advantage_clip_max: float
) -> torch.Tensor:
    if advantage_clip_max <= 0:
        raise ValueError("advantage_clip_max must be positive")
    clipped = advantages.clamp(-advantage_clip_max, advantage_clip_max)
    return ((clipped / advantage_clip_max) / 2.0 + 0.5).clamp(0.0, 1.0)


def validate_full_reward_group(
    rewards: torch.Tensor,
    expected_group_size: int,
) -> torch.Tensor:
    """Validate and return a complete gathered raw-reward group.

    DiffusionNFT centers each prompt group but uses one global standard
    deviation for the complete raw-reward buffer. Per-group z-scoring is
    intentionally not performed here.
    """
    expected_group_size = int(expected_group_size)
    if expected_group_size < 2:
        raise ValueError("reward groups must contain at least two samples")
    values = rewards.detach().float().flatten()
    if values.numel() != expected_group_size:
        raise ValueError(
            "reward normalization requires the complete gathered group: "
            f"{values.numel()} != {expected_group_size}"
        )
    return values


def diffusion_nft_direction_metrics(
    *,
    advantages: torch.Tensor,
    positive_loss: torch.Tensor,
    negative_loss: torch.Tensor,
    advantage_clip_max: float,
):
    """Measure whether the learned field agrees with reward ordering."""
    if advantage_clip_max <= 0:
        raise ValueError("advantage_clip_max must be positive")
    advantages = advantages.detach().float().flatten()
    positive_loss = positive_loss.detach().float().flatten()
    negative_loss = negative_loss.detach().float().flatten()
    if not (advantages.shape == positive_loss.shape == negative_loss.shape):
        raise ValueError("advantages and NFT per-sample losses must have equal shape")

    clipped = advantages.clamp(-advantage_clip_max, advantage_clip_max)
    loss_gap = negative_loss - positive_loss
    signed_margin = clipped * loss_gap
    active = clipped.abs() > 1e-8
    positive = clipped > 1e-8
    negative = clipped < -1e-8

    def masked_mean(values, mask):
        if not bool(mask.any()):
            return values.new_zeros(())
        return values[mask].mean()

    centered_advantage = clipped - clipped.mean()
    centered_gap = loss_gap - loss_gap.mean()
    correlation_denominator = (
        centered_advantage.square().mean().sqrt()
        * centered_gap.square().mean().sqrt()
    ).clamp(min=1e-12)
    alignment_scale = (clipped.abs() * loss_gap.abs()).mean().clamp(min=1e-12)
    return {
        "nft_direction_alignment": signed_margin.mean(),
        "nft_direction_alignment_efficiency": signed_margin.mean() / alignment_scale,
        "nft_direction_accuracy": masked_mean((signed_margin > 0).float(), active),
        "nft_direction_correlation": (
            centered_advantage * centered_gap
        ).mean() / correlation_denominator,
        "nft_positive_advantage_margin": masked_mean(loss_gap, positive),
        "nft_negative_advantage_margin": masked_mean(-loss_gap, negative),
        "nft_loss_gap_abs_mean": loss_gap.abs().mean(),
        "nft_active_advantage_fraction": active.float().mean(),
        "nft_advantage_abs_mean": clipped.abs().mean(),
        "nft_advantage_clip_fraction": (
            advantages.abs() >= float(advantage_clip_max)
        ).float().mean(),
        "nft_preference_strength": (
            clipped.abs() / float(advantage_clip_max)
        ).mean(),
    }


def diffusion_nft_loss(
    *,
    forward_prediction: torch.Tensor,
    old_prediction: torch.Tensor,
    xt: torch.Tensor,
    x0: torch.Tensor,
    sigma_expanded: torch.Tensor,
    advantages: torch.Tensor,
    config: DiffusionNFTLossConfig = DiffusionNFTLossConfig(),
    reference_prediction: Optional[torch.Tensor] = None,
):
    """DiffusionNFT positive/implicit-negative forward-process objective."""
    if config.beta <= 0:
        raise ValueError("beta must be positive")
    if config.reference_weight and reference_prediction is None:
        raise ValueError("reference_prediction is required when reference_weight is non-zero")

    old_prediction = old_prediction.detach()
    probability = advantages_to_probability(
        advantages, config.advantage_clip_max
    ).to(device=forward_prediction.device, dtype=torch.float32)
    probability = probability.reshape(
        probability.shape[0], *([1] * (forward_prediction.ndim - 1))
    )

    forward_prediction_float = forward_prediction.float()
    old_prediction_float = old_prediction.float()
    positive_prediction = (
        config.beta * forward_prediction_float
        + (1.0 - config.beta) * old_prediction_float
    )
    implicit_negative_prediction = (
        (1.0 + config.beta) * old_prediction_float
        - config.beta * forward_prediction_float
    )

    sigma = sigma_expanded.float()
    xt_float = xt.float()
    x0_float = x0.float()
    positive_x0 = xt_float - sigma * positive_prediction
    negative_x0 = xt_float - sigma * implicit_negative_prediction
    spatial_dims = tuple(range(1, x0.ndim))

    with torch.no_grad():
        positive_weight = (positive_x0 - x0_float).abs().mean(
            dim=spatial_dims, keepdim=True
        ).clamp(min=config.normalization_floor)
        negative_weight = (negative_x0 - x0_float).abs().mean(
            dim=spatial_dims, keepdim=True
        ).clamp(min=config.normalization_floor)

    positive_loss = ((positive_x0 - x0_float).square() / positive_weight).mean(
        dim=spatial_dims
    )
    negative_loss = ((negative_x0 - x0_float).square() / negative_weight).mean(
        dim=spatial_dims
    )
    probability_per_sample = probability.flatten(1)[:, 0]
    unweighted_policy_loss = (
        probability_per_sample * positive_loss / config.beta
        + (1.0 - probability_per_sample) * negative_loss / config.beta
    )
    # ``advantage_clip_max`` defines only the official probability mapping
    # above.  It is not an additional multiplier on the NFT objective.
    policy_loss = unweighted_policy_loss.mean()
    direction_info = diffusion_nft_direction_metrics(
        advantages=advantages,
        positive_loss=positive_loss,
        negative_loss=negative_loss,
        advantage_clip_max=config.advantage_clip_max,
    )

    reference_loss = forward_prediction.new_zeros((), dtype=torch.float32)
    if config.reference_weight:
        reference_loss = torch.nn.functional.mse_loss(
            forward_prediction.float(), reference_prediction.detach().float()
        )
    total_loss = policy_loss + config.reference_weight * reference_loss
    info = {
        "policy_loss": policy_loss.detach(),
        "reference_loss": reference_loss.detach(),
        "positive_loss": positive_loss.detach().mean(),
        "negative_loss": negative_loss.detach().mean(),
        "probability": probability_per_sample.detach().mean(),
        "advantage": advantages.detach().float().mean(),
        **direction_info,
        "online_old_mse": torch.nn.functional.mse_loss(
            forward_prediction.detach().float(), old_prediction.float()
        ),
        "online_reference_mse": (
            torch.nn.functional.mse_loss(
                forward_prediction.detach().float(),
                reference_prediction.detach().float(),
            )
            if reference_prediction is not None
            else forward_prediction.new_zeros((), dtype=torch.float32)
        ),
    }
    return total_loss, info


def reward_weighted_fm_raw_weights(
    advantages: torch.Tensor,
    *,
    weight_mode: str = "exp",
    temperature: float = 1.0,
    log_weight_clip: float = 4.0,
    advantage_clip_max: float = 1.0,
) -> torch.Tensor:
    """Construct detached positive weights for the weighted-FM ablation."""
    values = advantages.detach().float().flatten()
    weight_mode = str(weight_mode)
    if weight_mode == "exp":
        temperature = float(temperature)
        log_weight_clip = float(log_weight_clip)
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise ValueError("weighted FM temperature must be finite and positive")
        if log_weight_clip <= 0.0 or not math.isfinite(log_weight_clip):
            raise ValueError("weighted FM log clip must be finite and positive")
        return (temperature * values).clamp(
            -log_weight_clip, log_weight_clip
        ).exp()
    if weight_mode == "r":
        return advantages_to_probability(values, float(advantage_clip_max))
    raise ValueError("weighted FM weight_mode must be exp or r")


def reward_weighted_fm_loss(
    *,
    forward_prediction: torch.Tensor,
    x0: torch.Tensor,
    noise: torch.Tensor,
    advantages: torch.Tensor,
    weight_mode: str = "exp",
    temperature: float = 1.0,
    log_weight_clip: float = 4.0,
    advantage_clip_max: float = 1.0,
    reference_prediction: Optional[torch.Tensor] = None,
    reference_weight: float = 0.0,
    weight_mean: Optional[torch.Tensor] = None,
):
    """Fit a reward-tilted flow field with positive weighted FM regression.

    This uses the same flow target as ``fake_score_loss`` and changes only the
    sample measure. The ``r`` mode reuses DiffusionNFT's clipped probability
    mapping. ``weight_mean`` may be supplied by the distributed caller so
    normalization is performed over the complete microbatch across ranks
    rather than independently on each rank.
    """
    reference_weight = float(reference_weight)
    if reference_weight < 0.0 or not math.isfinite(reference_weight):
        raise ValueError("weighted FM reference weight must be finite and non-negative")
    if forward_prediction.shape != x0.shape or x0.shape != noise.shape:
        raise ValueError("weighted FM tensors must have equal shapes")
    advantages = advantages.detach().float().flatten()
    if advantages.shape[0] != x0.shape[0]:
        raise ValueError("weighted FM advantages must match batch size")
    if reference_weight and reference_prediction is None:
        raise ValueError(
            "reference_prediction is required when reference_weight is non-zero"
        )
    if reference_prediction is not None and reference_prediction.shape != forward_prediction.shape:
        raise ValueError("reference_prediction must match forward_prediction shape")

    target = (noise - x0).detach().float()
    prediction = forward_prediction.float()
    weights = reward_weighted_fm_raw_weights(
        advantages,
        weight_mode=weight_mode,
        temperature=temperature,
        log_weight_clip=log_weight_clip,
        advantage_clip_max=advantage_clip_max,
    )
    raw_weight_mean = weights.detach().float().mean()
    if weight_mean is None:
        resolved_weight_mean = weights.mean()
    else:
        resolved_weight_mean = weight_mean.detach().float()
        if resolved_weight_mean.numel() != 1:
            raise ValueError("weight_mean must be a scalar")
    resolved_weight_mean = resolved_weight_mean.reshape(()).clamp(min=1e-6)
    weights = weights / resolved_weight_mean
    spatial_dims = tuple(range(1, prediction.ndim))
    per_sample_loss = (prediction - target).square().mean(dim=spatial_dims)
    policy_loss = (weights * per_sample_loss).mean()

    reference_loss = prediction.new_zeros((), dtype=torch.float32)
    if reference_weight:
        reference_loss = torch.nn.functional.mse_loss(
            prediction, reference_prediction.detach().float()
        )
    total_loss = policy_loss + reference_weight * reference_loss
    normalized_weights = weights.detach().float()
    effective_sample_fraction = normalized_weights.sum().square() / (
        normalized_weights.square().sum() * normalized_weights.numel()
    ).clamp(min=1e-6)
    return total_loss, {
        "policy_loss": policy_loss.detach(),
        "reference_loss": reference_loss.detach(),
        "reward_weighted_fm_loss": policy_loss.detach(),
        "reward_weight_mean": normalized_weights.mean(),
        "reward_weight_raw_mean": raw_weight_mean,
        "reward_weight_min": normalized_weights.min(),
        "reward_weight_max": normalized_weights.max(),
        "reward_weight_effective_sample_fraction": effective_sample_fraction,
        "reward_weighted_prediction_error": (
            prediction - target
        ).abs().mean().detach(),
        "online_reference_mse": (
            torch.nn.functional.mse_loss(
                prediction.detach(), reference_prediction.detach().float()
            )
            if reference_prediction is not None
            else prediction.new_zeros((), dtype=torch.float32)
        ),
    }


def snapshot_parameters(parameters):
    """Clone parameters only for explicitly enabled optimizer diagnostics."""
    return [parameter.detach().float().clone() for parameter in parameters]


@torch.no_grad()
def copy_adapter_parameters(target_parameters, source_parameters):
    """Copy one LoRA adapter into another with strict topology checks."""
    target_parameters = list(target_parameters)
    source_parameters = list(source_parameters)
    if len(target_parameters) != len(source_parameters):
        raise ValueError("adapter parameter counts must match")
    for index, (target, source) in enumerate(
        zip(target_parameters, source_parameters, strict=True)
    ):
        if target.shape != source.shape:
            raise ValueError(f"adapter parameter {index} shapes must match")
        target.copy_(source.to(device=target.device, dtype=target.dtype))


def clear_optimizer_moments(optimizer):
    """Drop parameter-local optimizer state without changing param groups."""
    underlying = getattr(optimizer, "optimizer", optimizer)
    underlying.state.clear()


def parameter_update_metrics(before, parameters):
    if len(before) != len(parameters):
        raise ValueError("parameter snapshot does not match current parameters")
    if not before:
        raise ValueError("parameter snapshot must not be empty")
    device = before[0].device
    update_norm_sq = torch.zeros((), device=device, dtype=torch.float32)
    parameter_norm_sq = torch.zeros((), device=device, dtype=torch.float32)
    for previous, parameter in zip(before, parameters, strict=True):
        current = parameter.detach().float()
        if previous.shape != current.shape:
            raise ValueError("parameter shape changed after optimizer step")
        update_norm_sq += (current - previous).square().sum()
        parameter_norm_sq += current.square().sum()
    update_norm = update_norm_sq.sqrt()
    parameter_norm = parameter_norm_sq.sqrt()
    return {
        "update_norm": update_norm.detach(),
        "parameter_norm": parameter_norm.detach(),
        "relative_update_norm": (
            update_norm / parameter_norm.clamp(min=1e-12)
        ).detach(),
    }


class GradientCoherenceAccumulator:
    """Online prompt-gradient statistics using two gradient-sized buffers."""

    def __init__(
        self, parameters, epsilon: float = 1e-12, *, track_pairwise: bool = True
    ):
        parameters = list(parameters)
        if not parameters:
            raise ValueError("gradient coherence requires parameters")
        self.epsilon = float(epsilon)
        self.track_pairwise = bool(track_pairwise)
        self.count = 0
        self.active_count = 0
        self.sum_grad = [
            torch.zeros_like(parameter, dtype=torch.float32)
            for parameter in parameters
        ]
        self.sum_normalized_grad = (
            [torch.zeros_like(value) for value in self.sum_grad]
            if self.track_pairwise
            else []
        )
        device = self.sum_grad[0].device
        self.sum_norm = torch.zeros((), device=device, dtype=torch.float32)
        self.sum_squared_norm = torch.zeros((), device=device, dtype=torch.float32)

    @torch.no_grad()
    def add(self, parameters):
        parameters = list(parameters)
        if len(parameters) != len(self.sum_grad):
            raise ValueError("gradient parameter count changed")
        norm_squared = self.sum_norm.new_zeros(())
        gradients = []
        for parameter, total in zip(parameters, self.sum_grad, strict=True):
            gradient = parameter.grad
            if gradient is None:
                gradient = torch.zeros_like(total)
            else:
                gradient = gradient.detach().float()
            if gradient.shape != total.shape:
                raise ValueError("gradient parameter shape changed")
            gradients.append(gradient)
            total.add_(gradient)
            norm_squared.add_(gradient.square().sum())

        norm = norm_squared.sqrt()
        self.count += 1
        self.sum_norm.add_(norm)
        self.sum_squared_norm.add_(norm_squared)
        if float(norm) > self.epsilon:
            self.active_count += 1
            if self.track_pairwise:
                inverse_norm = norm.reciprocal()
                for gradient, total in zip(
                    gradients, self.sum_normalized_grad, strict=True
                ):
                    total.add_(gradient * inverse_norm)

    @torch.no_grad()
    def metrics(self):
        if self.count <= 0:
            raise ValueError("gradient coherence has no prompt gradients")
        count = float(self.count)
        mean_vector_norm_squared = self.sum_norm.new_zeros(())
        for total in self.sum_grad:
            mean_vector_norm_squared.add_((total / count).square().sum())
        mean_vector_norm = mean_vector_norm_squared.sqrt()
        mean_norm = self.sum_norm / count
        coherence = mean_vector_norm / mean_norm.clamp(min=self.epsilon)

        pairwise_cosine = self.sum_norm.new_zeros(())
        if self.track_pairwise and self.active_count > 1:
            normalized_sum_norm_squared = self.sum_norm.new_zeros(())
            for total in self.sum_normalized_grad:
                normalized_sum_norm_squared.add_(total.square().sum())
            active = float(self.active_count)
            pairwise_cosine = (
                normalized_sum_norm_squared - active
            ) / (active * (active - 1.0))

        mean_squared_norm = self.sum_squared_norm / count
        noise_norm = (
            mean_squared_norm - mean_vector_norm_squared
        ).clamp(min=0.0).sqrt()
        snr = mean_vector_norm / noise_norm.clamp(min=self.epsilon)
        return {
            "prompt_grad_count": float(self.count),
            "prompt_grad_active_count": float(self.active_count),
            "prompt_grad_mean_norm": mean_norm,
            "prompt_grad_mean_vector_norm": mean_vector_norm,
            "prompt_grad_coherence": coherence,
            "prompt_grad_pairwise_cosine": pairwise_cosine,
            "prompt_grad_snr": snr,
        }


@torch.no_grad()
def gradient_component_metrics(clean, reward, epsilon: float = 1e-12):
    """Compare actual accumulated clean and reward student gradients."""
    if clean.count <= 0 or reward.count <= 0 or clean.count != reward.count:
        raise ValueError("clean and reward accumulators must have equal records")
    if len(clean.sum_grad) != len(reward.sum_grad):
        raise ValueError("clean and reward gradient parameter counts differ")
    clean_norm_squared = clean.sum_norm.new_zeros(())
    reward_norm_squared = clean.sum_norm.new_zeros(())
    joint_norm_squared = clean.sum_norm.new_zeros(())
    dot = clean.sum_norm.new_zeros(())
    count = float(clean.count)
    for clean_sum, reward_sum in zip(
        clean.sum_grad, reward.sum_grad, strict=True
    ):
        clean_mean = clean_sum / count
        reward_mean = reward_sum / count
        clean_norm_squared.add_(clean_mean.square().sum())
        reward_norm_squared.add_(reward_mean.square().sum())
        joint_norm_squared.add_((clean_mean + reward_mean).square().sum())
        dot.add_((clean_mean * reward_mean).sum())
    clean_norm = clean_norm_squared.sqrt()
    reward_norm = reward_norm_squared.sqrt()
    return {
        "diagnostic_clean_grad_norm": clean_norm,
        "diagnostic_reward_grad_norm": reward_norm,
        "diagnostic_clean_reward_cosine": dot
        / (clean_norm * reward_norm).clamp(min=float(epsilon)),
        "diagnostic_joint_grad_norm": joint_norm_squared.sqrt(),
        "diagnostic_reward_to_clean_grad_ratio": reward_norm
        / clean_norm.clamp(min=float(epsilon)),
    }


def reward_score_fields(
    *,
    fake_prediction: torch.Tensor,
    reward_prediction: torch.Tensor,
    beta: float,
):
    """Construct symmetric fields from the complete reward score ``v_theta``."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    fake = fake_prediction.detach().float()
    reward = reward_prediction.float()
    delta_v = reward - fake
    positive_prediction = fake + float(beta) * delta_v
    negative_prediction = fake - float(beta) * delta_v
    return reward, positive_prediction, negative_prediction, delta_v


def centered_reward_x0_interventions(
    *,
    center_x0: torch.Tensor,
    sigma: torch.Tensor,
    delta_v: torch.Tensor,
    beta: float,
    center_name: str,
):
    """Construct symmetric reward-direction probes around an explicit x0 center."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    if center_name not in {"fake", "student"}:
        raise ValueError("intervention center must be fake or student")
    center = center_x0.detach().float()
    displacement = sigma.detach().float() * float(beta) * delta_v.detach().float()
    return {
        center_name: center,
        "positive": center - displacement,
        "negative": center + displacement,
    }


def buffered_prompt_advantages(
    rewards: torch.Tensor,
    epsilon: float = 1e-4,
    normalization: str = "global_std",
):
    """Prompt-centered advantages with an explicit std ablation.

    ``global_std`` is the official behavior: center each prompt independently,
    then divide by the std of all raw rewards. ``group_std`` is an explicit
    ablation that divides each prompt row by its own raw std.
    """
    if rewards.ndim != 2 or rewards.shape[0] < 1 or rewards.shape[1] < 2:
        raise ValueError("rewards must have shape [prompt_groups, group_size>=2]")
    if normalization not in {"global_std", "group_std"}:
        raise ValueError(
            "normalization must be global_std or group_std"
        )
    rewards = rewards.float()
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    global_std = rewards.std(unbiased=False).clamp(min=0.0) + float(epsilon)
    if normalization == "global_std":
        normalizer = global_std
    else:
        normalizer = (
            rewards.std(dim=1, unbiased=False, keepdim=True).clamp(min=0.0)
            + float(epsilon)
        )
    advantages = centered / normalizer
    return advantages, {
        "reward_mean": rewards.mean().detach(),
        "reward_global_std": global_std.detach(),
        "reward_group_std_mean": rewards.std(dim=1, unbiased=False).mean().detach(),
        "reward_advantage_normalizer_mean": normalizer.mean().detach(),
        "reward_advantage_normalization_group": float(normalization == "group_std"),
        "reward_global_group_size": float(rewards.shape[1]),
        "reward_prompt_group_count": float(rewards.shape[0]),
        "advantage_mean": advantages.mean().detach(),
        "advantage_std": advantages.std(unbiased=False).detach(),
    }


def outer_step_counts(*, buffer_groups: int, local_group_size: int, train_batch_size: int):
    """Return local samples, microbatches, and updates/model for one outer step."""
    if buffer_groups <= 0 or local_group_size <= 0 or train_batch_size <= 0:
        raise ValueError("outer-step counts must be positive")
    local_samples = buffer_groups * local_group_size
    if local_samples % train_batch_size:
        raise ValueError("local buffer must divide evenly by train batch size")
    return local_samples, local_samples // train_batch_size, 1


def resolve_field_inner_steps(nft_inner_steps: int, reward_inner_steps: int):
    """Resolve a reward-only override while preserving historical K behavior."""
    fake_steps = int(nft_inner_steps)
    reward_override = int(reward_inner_steps)
    if fake_steps <= 0 or reward_override < 0:
        raise ValueError("field inner-step counts are invalid")
    return fake_steps, reward_override or fake_steps


def resolve_field_time_counts(joint_train_timesteps: int, reward_train_timesteps: int):
    """Resolve a reward-only time multiplicity override."""
    shared_times = int(joint_train_timesteps)
    reward_override = int(reward_train_timesteps)
    if shared_times <= 0 or reward_override < 0:
        raise ValueError("field time counts are invalid")
    return shared_times, reward_override or shared_times


def diagnostic_sigma_ranges(sigma_min: float, sigma_max: float):
    """Return equal-width low/mid/high sigma intervals for diagnostics."""
    lower = float(sigma_min)
    upper = float(sigma_max)
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError("diagnostic sigma bounds must satisfy 0 <= min < max <= 1")
    width = (upper - lower) / 3.0
    return {
        "low_sigma": (lower, lower + width),
        "mid_sigma": (lower + width, lower + 2.0 * width),
        "high_sigma": (lower + 2.0 * width, upper),
    }


def override_optimizer_learning_rate(optimizer, scheduler, learning_rate: float):
    """Override a resumed optimizer and constant scheduler learning rate."""
    learning_rate = float(learning_rate)
    if learning_rate < 0.0:
        raise ValueError("learning rate override must be non-negative")
    raw_optimizer = getattr(optimizer, "optimizer", optimizer)
    for group in raw_optimizer.param_groups:
        group["lr"] = learning_rate
        group["initial_lr"] = learning_rate
    scheduler.base_lrs = [learning_rate] * len(scheduler.base_lrs)
    scheduler._last_lr = [learning_rate] * len(scheduler.base_lrs)


def resolve_reward_target(reward_name, reward_target):
    targets = {
        "shaped": ("avg", True),
        "accuracy": ("accuracy", False),
        "strict_accuracy": ("strict_accuracy", True),
    }
    if reward_target not in targets:
        raise ValueError("rise.reward_target must be shaped, accuracy, or strict_accuracy")
    if reward_target != "shaped" and reward_name != "geneval":
        raise ValueError("accuracy reward targets are only available for the GenEval scorer")
    return targets[reward_target]


def _to_uint8(images):
    return (images.detach().float().clamp(0, 1) * 255).round().to(torch.uint8)


def trajectory_fixed_probability(policy: str, global_step: int, anneal_steps: int) -> float:
    """Probability of forcing the first two trajectory states this step."""
    if policy == "fixed_first_two":
        return 1.0
    if policy == "first_two_to_uniform":
        return cosine_decay(int(global_step), int(anneal_steps))
    return 0.0


class RISEDMDTrainer(SD35TrainingState):
    checkpoint_adapters = ("default", "fake_score", "reward_fake")
    required_state_keys = ("reward_optimizer_step",)

    def setup(self):
        rise = self.config.rise
        for field in (
            "mode", "reward", "reward_weights", "reward_target", "reward_fake_lr",
            "reward_fake_rank", "reward_fake_alpha", "beta",
            "reward_fake_ema_schedule", "reward_fake_ema_decay_type",
            "reward_fake_ema_fixed_decay", "reward_score_loss",
            "reward_score_weight_mode",
            "reward_score_weight_temperature", "reward_score_weight_log_clip",
            "nft_old_source",
            "reward_field_resume_state",
            "advantage_clip_max", "reference_weight", "reference",
            "reward_field_strength", "buffer_groups", "train_batch_size_per_device",
            "joint_train_timesteps", "nft_inner_steps",
            "field_time_sampling", "field_time_shift",
            "trajectory_state_sampling", "trajectory_state_anneal_steps",
        ):
            if field not in rise:
                raise ValueError(f"rise_dmd setup is missing config.rise.{field}")
        if rise.mode != "joint_buffer_nft_dmd":
            raise ValueError("unsupported RISE mode")
        if rise.reference != "frozen_base":
            raise ValueError("RISE-DMD requires rise.reference=frozen_base")

        self.reward_weights = resolve_reward_weights(
            rise.reward, rise.reward_weights
        )
        self.reward_component_names = tuple(self.reward_weights)
        self.reward_detail_key, self.reward_only_strict = resolve_reward_target(
            rise.reward, rise.reward_target
        )
        self.reward_fake_ema_decay_type = diffusion_nft_ema_decay_type(
            self.config.data.prompt_type, rise.reward_fake_ema_decay_type
        )
        if (
            str(self.config.data.prompt_type) == "general_ocr"
            and "ocr" not in self.reward_weights
        ):
            raise ValueError(
                "general_ocr prompt data requires an OCR reward component"
            )
        self.reward_fn = multi_score(
            self.accelerator.device,
            self.reward_weights,
        )
        self.accelerator.wait_for_everyone()
        self._setup_shared()
        self.reward_params = self.add_lora_adapter(
            "reward_fake",
            rise.reward_fake_rank,
            rise.reward_fake_alpha,
            init_from="fake_score",
            trainable=True,
        )
        self.optimizers["reward_fake"] = self._make_optimizer(
            self.reward_params, rise.reward_fake_lr
        )
        self.schedulers["reward_fake"] = self._make_scheduler(
            self.optimizers["reward_fake"]
        )
        self._finish_setup()
        # DiffusionNFT's detached old policy is always the reward-field EMA.
        # Its rollout schedule is applied explicitly after every reward update.
        self.reward_fake_ema = EMAModuleWrapper(
            self.reward_params,
            decay=float(rise.reward_fake_ema_fixed_decay),
            update_step_interval=1,
            device=self.device,
            warmup=False,
        )
        self.nft_config = DiffusionNFTLossConfig(
            beta=float(rise.beta),
            advantage_clip_max=float(rise.advantage_clip_max),
            reference_weight=float(rise.reference_weight),
        )
        self.reward_buffer: list[RewardBufferEntry] = []
        self.algorithm_state["reward_optimizer_step"] = 0
        if rise.mode == "joint_buffer_sparse_reward":
            self.required_state_keys = (*self.required_state_keys, "initialization_global_step",
                "rise_mode", "sparse_completed_globals", "sparse_completed_rollouts",
                "sparse_cycle_complete", "sparse_subround", "rollouts_per_reward_update")
            self.algorithm_state.update(rise_mode=rise.mode, initialization_global_step=0,
                sparse_completed_globals=0, sparse_completed_rollouts=0,
                sparse_cycle_complete=True, sparse_subround=0,
                rollouts_per_reward_update=int(rise.rollouts_per_reward_update))
        if rise.mode == "alternating_reward_dmd":
            self.required_state_keys = (*self.required_state_keys, "initialization_global_step",
                "alternating_completed_globals", "alternating_completed_dmd_rounds",
                "alternating_cycle_complete", "alternating_dmd_subround", "rise_mode")
            self.algorithm_state["rise_mode"] = rise.mode
            self.algorithm_state["alternating_dmd_rounds_per_global"] = int(rise.alternating_dmd_rounds)
            self.algorithm_state["alternating_student_update_ratio"] = int(self.config.train.student_update_ratio)

    def initialize_from_checkpoint(self, path):
        """Warm-start student/fake-score state from clean DMD."""
        state = load_adapters(
            path,
            self._unwrapped(),
            adapters=("default", "fake_score"),
            expected_method="dmd",
            expected_base_model=self.config.base_model,
        )
        load_selected_training_state(
            path,
            optimizer_names=("student", "fake_score"),
            optimizers=self.optimizers,
            schedulers=self.schedulers,
            ema=self.ema,
            fake_score_ema=getattr(self, "fake_score_ema", None),
            reward_fake_ema=getattr(self, "reward_fake_ema", None),
        )
        if getattr(self, "fake_score_ema", None) is not None:
            # DMD checkpoints predate fake-score EMA; initialize the target
            # copy from the loaded online field exactly once.
            self.fake_score_ema.sync_with_model(self.fake_params)
        copy_adapter_parameters(self.reward_params, self.fake_params)
        if getattr(self, "reward_fake_ema", None) is not None:
            self.reward_fake_ema.sync_with_model(self.reward_params)
        self.reward_buffer.clear()
        self.algorithm_state["reward_optimizer_step"] = 0
        if getattr(getattr(self.config, "rise", None), "mode", "joint_buffer_nft_dmd") == "alternating_reward_dmd":
            self.algorithm_state.update(
                initialization_global_step=int(state["global_step"]),
                alternating_completed_globals=0,
                alternating_completed_dmd_rounds=0,
                alternating_cycle_complete=True,
                alternating_dmd_subround=0,
            )
            return 0
        if getattr(getattr(self.config, "rise", None), "mode", "joint_buffer_nft_dmd") == "joint_buffer_sparse_reward":
            self.algorithm_state.update(initialization_global_step=int(state["global_step"]),
                sparse_completed_globals=0, sparse_completed_rollouts=0,
                sparse_cycle_complete=True, sparse_subround=0)
            return 0
        return int(state["global_step"])

    def load_checkpoint(self, path):
        # Historical joint checkpoints omit rise_mode. Check before any weights
        # or optimizer state are loaded, in both directions.
        import json
        from pathlib import Path
        checkpoint_state = json.loads((Path(path) / "state.json").read_text())
        mode = getattr(self.config.rise, "mode", "joint_buffer_nft_dmd")
        saved_mode = checkpoint_state.get("rise_mode", "joint_buffer_nft_dmd")
        per_image = getattr(self.config.rise, "trajectory_state_sampling", "uniform") == "uniform_per_image"
        if bool(checkpoint_state.get("trajectory_indices_per_image", False)) != per_image:
            raise RuntimeError("checkpoint trajectory sampling granularity mismatch")
        if mode == "joint_buffer_nft_dmd" and saved_mode != mode:
            raise RuntimeError("checkpoint RISE mode does not match joint mode")
        if getattr(getattr(self.config, "rise", None), "mode", "joint_buffer_nft_dmd") == "joint_buffer_sparse_reward":
            import json
            from pathlib import Path
            state = json.loads((Path(path) / "state.json").read_text())
            step = state.get("global_step", -1)
            rounds = int(self.config.rise.rollouts_per_reward_update)
            if (state.get("rise_mode") != "joint_buffer_sparse_reward"
                    or state.get("sparse_cycle_complete") is not True
                    or state.get("sparse_subround") != 0
                    or state.get("sparse_completed_globals") != step
                    or state.get("sparse_completed_rollouts") != rounds * step
                    or state.get("rollouts_per_reward_update") != rounds
                    or state.get("reward_optimizer_step") != step):
                raise RuntimeError("checkpoint is not a complete matching sparse-reward cycle")
        if getattr(getattr(self.config, "rise", None), "mode", "joint_buffer_nft_dmd") == "alternating_reward_dmd":
            import json
            from pathlib import Path
            state = json.loads((Path(path) / "state.json").read_text())
            if (state.get("rise_mode") != "alternating_reward_dmd"
                    or not state.get("alternating_cycle_complete")
                    or state.get("alternating_dmd_subround", 0) != 0
                    or state.get("alternating_completed_globals") != state.get("global_step")
                    or state.get("alternating_completed_dmd_rounds") != int(self.config.rise.alternating_dmd_rounds) * state.get("global_step", -1)
                    or state.get("alternating_dmd_rounds_per_global", 4) != int(self.config.rise.alternating_dmd_rounds)
                    or state.get("alternating_student_update_ratio", 1) != int(self.config.train.student_update_ratio)
                    or state.get("reward_optimizer_step") != state.get("global_step")):
                raise RuntimeError("checkpoint is not a complete matching alternating cycle")
        global_step = super().load_checkpoint(path)
        if "trajectory_indices_per_image" in checkpoint_state or per_image:
            self.algorithm_state["trajectory_indices_per_image"] = per_image
        resume_state = str(self.config.rise.reward_field_resume_state)
        if resume_state == "reset_from_fake_score":
            copy_adapter_parameters(self.reward_params, self.fake_params)
            self.reward_fake_ema.sync_with_model(self.reward_params)
            clear_optimizer_moments(self.optimizers["reward_fake"])
        elif resume_state == "reset_from_reward_fake_ema":
            payload = torch.load(
                f"{path}/training.pt",
                map_location="cpu",
                weights_only=False,
            )
            if payload.get("reward_fake_ema") is None:
                raise RuntimeError("checkpoint has no reward_fake_ema state")
            if self.reward_fake_ema is None:
                raise RuntimeError("reward_fake_ema is not initialized")
            self.reward_fake_ema.copy_ema_to(
                self.reward_params, store_temp=False
            )
            clear_optimizer_moments(self.optimizers["reward_fake"])
        elif resume_state != "restore":
            raise ValueError(
                f"unsupported reward-field resume state: {resume_state}"
            )
        self.reward_stage_reset_applied = resume_state in {
            "reset_from_fake_score",
            "reset_from_reward_fake_ema",
        }
        resume_lr = float(
            getattr(self.config.rise, "reward_fake_resume_lr", 0.0)
        )
        if resume_lr > 0.0:
            override_optimizer_learning_rate(
                self.optimizers["reward_fake"],
                self.schedulers["reward_fake"],
                resume_lr,
            )
        self.reward_buffer.clear()
        return global_step

    def move_reward_scorers(self, device):
        """Move frozen image scorers only; never move either trainable field."""
        scorers = get_scorer_models(self.reward_fn)
        if {name for name, _ in scorers} != {"pickscore", "clipscore", "hpsv2"}:
            raise RuntimeError("reward scorer placement requires all three local scorer models")
        if any(p.requires_grad for _, module in scorers for p in module.parameters()):
            raise RuntimeError("reward scorer placement requires frozen parameters")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
        before = torch.cuda.memory_allocated(self.device) if cuda else 0
        started = time.perf_counter()
        for _, scorer in scorers:
            scorer.to(device=device)
        target = torch.device(device)
        if any(t.device.type != target.type or
               (target.index is not None and t.device.index != target.index)
               for _, scorer in scorers for t in (*scorer.parameters(), *scorer.buffers())):
            raise RuntimeError("reward scorer placement did not reach its target device")
        if cuda:
            torch.cuda.synchronize(self.device)
        return {"seconds": time.perf_counter() - started,
                "allocated_before": before,
                "allocated_after": torch.cuda.memory_allocated(self.device) if cuda else 0}

    def _rollout_phase(self, name):
        self.runtime_phase = name
        timer = getattr(self, "benchmark_phase_timer", None)
        if timer is not None and timer.accumulate:
            timer.mark(name)

    def _rollout_reward_details(self, images, prompts, metadata):
        self._rollout_phase("rollout_reward_preprocessing")
        timer = getattr(self, "benchmark_phase_timer", None)
        options = {"only_strict": self.reward_only_strict}
        if timer is not None and timer.accumulate:
            options["phase_callback"] = self._rollout_phase
        with torch.no_grad():
            details, _ = self.reward_fn(
                _to_uint8(images).float().cpu() / 255.0,
                list(prompts), list(metadata), **options,
            )
        self._rollout_phase("rollout_reward_collection")
        return details

    def _score_buffer_group(self, images, prompts, metadata):
        if len(set(prompts)) != 1:
            raise RuntimeError("one reward group must repeat exactly one prompt")
        details = self._rollout_reward_details(images, prompts, metadata)
        local_rewards = torch.as_tensor(
            details[self.reward_detail_key], device=self.device
        ).float()
        global_rewards = self.accelerator.gather(local_rewards).detach().cpu()
        global_components = {}
        for name in getattr(self, "reward_component_names", ()):
            local_component = torch.as_tensor(
                details[name], device=self.device
            ).float()
            global_components[name] = (
                self.accelerator.gather(local_component).detach().cpu()
            )
        expected_group_size = int(self.config.sample.group_size)
        if global_rewards.numel() != expected_group_size:
            raise RuntimeError(
                "gathered reward group size does not match sample.group_size: "
                f"{global_rewards.numel()} != {expected_group_size}"
            )
        if any(
            values.numel() != expected_group_size
            for values in global_components.values()
        ):
            raise RuntimeError(
                "gathered reward component size does not match sample.group_size"
            )
        return local_rewards.detach(), global_rewards, global_components

    @staticmethod
    def _compact_model_kwargs(model_kwargs):
        return {
            key: value[:1].detach().cpu()
            for key, value in model_kwargs.items()
            if torch.is_tensor(value)
        }

    def _trajectory_generator(self, global_step, group_index):
        process_index = int(getattr(self.accelerator, "process_index", 0))
        seed = (
            int(self.config.seed)
            + int(global_step) * 1_000_003
            + process_index * 100_003
            + int(group_index) * 10_007
        ) & ((1 << 63) - 1)
        return torch.Generator(device=self.device).manual_seed(seed)

    def _generate_group_batch(self, groups, *, global_step=0, first_group_index=0):
        """Generate a bundle, retaining one unscored CPU entry per prompt group."""
        from rise_dmd.pipeline.scheduler import set_scheduler_timesteps

        local_group = int(self.config.sample.per_device_batch_size)
        if not groups or any(len(p) != local_group or len(m) != local_group
                             or len(set(p)) != 1 for p, m in groups):
            raise ValueError("rollout requires complete repeated-prompt local groups")
        mode = str(getattr(self.config.sample, "trajectory_sampler", "euler"))
        if len(groups) > 1 and mode != "euler":
            raise ValueError("multiple rollout groups require Euler sampling")
        prompts = [p for group_prompts, _ in groups for p in group_prompts]
        self._rollout_phase("rollout_text_encoding")
        model_kwargs = self.encode_prompts(prompts)
        set_scheduler_timesteps(self.pipeline.scheduler, int(self.config.sample.num_steps), self.device)
        timesteps = self.pipeline.scheduler.timesteps.clone()
        # Preserve the original per-group noise draw boundaries and order.
        initial = torch.cat([self.prepare_latents(local_group) for _ in groups], dim=0)
        generator = (self._trajectory_generator(global_step, first_group_index)
                     if mode == "consistency_resample" else None)
        self._rollout_phase("rollout_transformer_generation")
        with create_autocast_context(self.accelerator):
            x0, states = self._student_sample_with_trajectory(
                initial, timesteps, model_kwargs, generator=generator)
        self._rollout_phase("rollout_cpu_cache")
        # Preserve decoder input precision; training casts at collation as before.
        x0_cpu = x0.detach().to(device="cpu")
        states_cpu = states.detach().to(device="cpu", dtype=self.dtype)
        for index, (group_prompts, metadata) in enumerate(groups):
            start, end = index * local_group, (index + 1) * local_group
            kwargs = {key: value[start:end] for key, value in model_kwargs.items()}
            self.reward_buffer.append(RewardBufferEntry(
                x0=x0_cpu[start:end], trajectory_states=states_cpu[start:end],
                trajectory_timesteps=timesteps.detach().float().cpu(),
                model_kwargs=self._compact_model_kwargs(kwargs),
                prompts=list(group_prompts), metadata=list(metadata),
                group_index=first_group_index + index,
            ))
        self.generated_group_count = len(self.reward_buffer)

    def _collect_rollout_buffer(self, groups, global_step):
        if len(groups) != int(self.config.rise.buffer_groups):
            raise ValueError("rollout requires the complete configured group buffer")
        count = int(getattr(self.config.rise, "rollout_groups_per_batch", 1))
        if count <= 0 or len(groups) % count:
            raise ValueError("rollout group batch must divide the full buffer")
        self.reward_buffer.clear()
        self.generated_group_count = self.scored_group_count = 0
        self.decoded_sample_count = self.decoded_batch_count = 0
        for start in range(0, len(groups), count):
            self._generate_group_batch(groups[start:start + count],
                global_step=global_step, first_group_index=start)

    def _decode_rollout_entries(self, entries):
        """Decode independently of scoring batch size, retaining image order."""
        self._rollout_phase("rollout_vae_decode")
        latents = torch.cat([e.x0 for e in entries]) if len(entries) > 1 else entries[0].x0
        limit = int(getattr(self.config.rise, "vae_decode_batch_size_per_device", 0))
        if limit < 0:
            raise ValueError("VAE decode batch size must be nonnegative")
        limit = limit or latents.shape[0]
        images = []
        with torch.no_grad(), create_autocast_context(self.accelerator):
            for start in range(0, latents.shape[0], limit):
                part = self.model_adapter.decode_latents(
                    latents[start:start + limit].to(self.device), self.pipeline.vae,
                    self.pipeline.image_processor, "pt")
                images.append(part)
                self.decoded_sample_count = int(getattr(self, "decoded_sample_count", 0)) + part.shape[0]
                self.decoded_batch_count = int(getattr(self, "decoded_batch_count", 0)) + 1
        # Keep decoded images resident; no model or image CPU offload is added.
        return images[0] if len(images) == 1 else torch.cat(images)

    def _score_cached_group(self, entry):
        if entry.global_rewards is not None:
            raise RuntimeError("cached rollout group must be scored exactly once")
        local_group = int(self.config.sample.per_device_batch_size)
        if entry.prompts is None or entry.metadata is None or entry.x0.shape[0] != local_group:
            raise RuntimeError("cached rollout is missing its complete local prompt group")
        images = self._decode_rollout_entries([entry])
        self.runtime_phase = "rollout_reward_scoring"
        local, rewards, components = self._score_buffer_group(images, entry.prompts, entry.metadata)
        validate_full_reward_group(rewards, expected_group_size=int(self.config.sample.group_size))
        entry.global_rewards, entry.global_reward_components = rewards, components
        self.scored_group_count = int(getattr(self, "scored_group_count", 0)) + 1
        return local

    def _score_cached_groups(self, entries):
        if len(entries) == 1:
            return [self._score_cached_group(entries[0]).mean()]
        local_group = int(self.config.sample.per_device_batch_size)
        for entry in entries:
            if entry.global_rewards is not None:
                raise RuntimeError("cached rollout group must be scored exactly once")
            if (entry.prompts is None or entry.metadata is None
                    or entry.x0.shape[0] != local_group
                    or len(entry.prompts) != local_group
                    or len(entry.metadata) != local_group
                    or len(set(entry.prompts)) != 1):
                raise RuntimeError("scoring requires complete repeated-prompt local groups")
        images = self._decode_rollout_entries(entries)
        details = self._rollout_reward_details(
            images, [p for e in entries for p in e.prompts],
            [m for e in entries for m in e.metadata])
        count = len(entries)
        local_rewards = torch.as_tensor(details[self.reward_detail_key], device=self.device).float()

        def gather_groups(values):
            if values.ndim != 1 or values.numel() != count * local_group:
                raise RuntimeError("scorer batch size does not match the cached group batch")
            gathered = self.accelerator.gather(values).detach().cpu()
            expected = count * int(self.config.sample.group_size)
            if gathered.numel() != expected:
                raise RuntimeError("gathered reward batch size does not match full prompt groups")
            # Gather is rank-major; normalize only complete individual prompt groups.
            return gathered.reshape(-1, count, local_group).permute(1, 0, 2).reshape(count, -1)

        rewards = gather_groups(local_rewards)
        components = {
            name: gather_groups(torch.as_tensor(details[name], device=self.device).float())
            for name in getattr(self, "reward_component_names", ())
        }
        for index, entry in enumerate(entries):
            validate_full_reward_group(rewards[index], expected_group_size=int(self.config.sample.group_size))
            entry.global_rewards = rewards[index]
            entry.global_reward_components = {name: values[index] for name, values in components.items()}
        self.scored_group_count = int(getattr(self, "scored_group_count", 0)) + count
        return list(local_rewards.detach().reshape(count, local_group).mean(dim=1).unbind())

    def _score_rollout_buffer(self):
        count = int(getattr(self.config.rise, "score_groups_per_batch", 1))
        if count <= 0 or len(self.reward_buffer) % count:
            raise ValueError("score group batch must divide the full buffer")
        local_means = []
        for start in range(0, len(self.reward_buffer), count):
            local_means.extend(self._score_cached_groups(self.reward_buffer[start:start + count]))
        return local_means

    def _collect_group(self, prompts, metadata, *, global_step=0, group_index=0):
        """Single-group compatibility entry for the existing field-memory probe."""
        self._generate_group_batch([(prompts, metadata)], global_step=global_step,
                                   first_group_index=group_index)
        return self._score_cached_group(self.reward_buffer[-1])

    def rollout_probe(self, groups, global_step):
        """Collect and score a full buffer without optimizer/EMA/scheduler updates."""
        timer = (BenchmarkPhases(self.device, accumulate=True)
                 if getattr(self, "benchmark_phase_timing", False) else None)
        self.benchmark_phase_timer = timer
        self._collect_rollout_buffer(groups, global_step)
        rewards = self._score_rollout_buffer()
        if timer is not None:
            timer.mark("buffer_preparation")
        stats = self._finalize_buffer_advantages()
        if timer is not None:
            timer.finish()
        return {"phase": "rollout_probe", "reward": torch.stack(rewards).mean().detach(),
                "buffer_groups": float(len(self.reward_buffer)),
                "buffer_local_samples": float(sum(e.x0.shape[0] for e in self.reward_buffer)),
                "decoded_local_samples": float(self.decoded_sample_count),
                "vae_decode_batches": float(self.decoded_batch_count),
                "generated_groups": float(self.generated_group_count),
                "scored_groups": float(self.scored_group_count),
                "student_updates": 0., "fake_score_updates": 0., "reward_fake_updates": 0.,
                "student_backwards": 0., "fake_score_backwards": 0., "reward_fake_backwards": 0.,
                **stats}


    def _finalize_buffer_advantages(self):
        if any(entry.global_rewards is None for entry in self.reward_buffer):
            raise RuntimeError("all rollout groups must be scored before advantage normalization")
        raw_rewards = torch.stack(
            [entry.global_rewards for entry in self.reward_buffer], dim=0
        )
        advantages, info = buffered_prompt_advantages(
            raw_rewards,
            normalization=str(
                getattr(
                    getattr(self.config, "rise", None),
                    "advantage_normalization",
                    "global_std",
                )
            ),
        )
        # Keep reward metrics in the scorer's raw units; only the field-fitting
        # advantages consume the strict full-group normalized scores.
        info["reward_mean"] = raw_rewards.mean().detach()
        info["reward_global_std"] = (
            raw_rewards.std(unbiased=False) + 1e-4
        ).detach()
        info["reward_group_std_mean"] = (
            raw_rewards.std(dim=1, unbiased=False).mean()
        ).detach()
        for name in getattr(self, "reward_component_names", ()):
            component_rewards = torch.stack(
                [
                    entry.global_reward_components[name]
                    for entry in self.reward_buffer
                ],
                dim=0,
            ).float()
            info[f"reward_component_{name}_mean"] = (
                component_rewards.mean().detach()
            )
            info[f"reward_component_{name}_global_std"] = (
                component_rewards.std(unbiased=False).detach()
            )
        local_batch = int(self.config.sample.per_device_batch_size)
        start = int(self.accelerator.process_index) * local_batch
        end = start + local_batch
        for entry, group_advantages in zip(
            self.reward_buffer, advantages, strict=True
        ):
            entry.advantages = group_advantages[start:end].contiguous()
        return info

    def _collate_entries(self, entries):
        if not entries:
            raise ValueError("cannot collate an empty reward-buffer microbatch")
        if any(entry.advantages is None for entry in entries):
            raise RuntimeError("buffer advantages must be finalized before training")
        local_group = int(self.config.sample.per_device_batch_size)
        if any(e.x0.shape[0] != local_group or e.trajectory_states.shape[0] != local_group
               or e.advantages.shape[0] != local_group for e in entries):
            raise ValueError("training requires complete local prompt groups")
        x0 = torch.cat([entry.x0 for entry in entries], dim=0).to(
            self.device, dtype=self.dtype
        )
        reference_timesteps = entries[0].trajectory_timesteps
        for entry in entries[1:]:
            if not torch.equal(entry.trajectory_timesteps, reference_timesteps):
                raise RuntimeError("buffer entries use different inference timestep grids")
        trajectory_states = torch.cat(
            [entry.trajectory_states for entry in entries], dim=0
        ).to(self.device, dtype=self.dtype)
        trajectory_timesteps = reference_timesteps.to(self.device).float()
        model_kwargs = {}
        for key in entries[0].model_kwargs:
            values = []
            for entry in entries:
                local_batch = int(entry.x0.shape[0])
                single = entry.model_kwargs[key].to(self.device, dtype=self.dtype)
                values.append(single.expand(local_batch, *single.shape[1:]))
            model_kwargs[key] = torch.cat(values, dim=0)
        advantages = torch.cat(
            [entry.advantages for entry in entries], dim=0
        ).to(self.device)
        return x0, trajectory_states, trajectory_timesteps, model_kwargs, advantages

    def _make_microbatches(self, global_step):
        local_group = int(self.config.sample.per_device_batch_size)
        train_batch = int(self.config.rise.train_batch_size_per_device)
        if train_batch < local_group or train_batch % local_group:
            raise ValueError("training microbatches must contain complete local prompt groups")
        groups_per_microbatch = train_batch // local_group
        _samples, num_microbatches, _updates = outer_step_counts(
            buffer_groups=len(self.reward_buffer),
            local_group_size=local_group,
            train_batch_size=train_batch,
        )
        generator = torch.Generator(device="cpu").manual_seed(
            int(self.config.seed) + int(global_step) * 10_007
        )
        order = torch.randperm(len(self.reward_buffer), generator=generator).tolist()
        if train_batch % local_group == 0:
            # Preserve historical whole-group order and object identity exactly.
            return [
                [self.reward_buffer[index] for index in order[
                    microbatch * groups_per_microbatch:
                    (microbatch + 1) * groups_per_microbatch
                ]]
                for microbatch in range(num_microbatches)
            ]
        raise ValueError("training microbatches must contain complete local prompt groups")

    def _frozen_adapter_forward(self, adapter_name, hidden, timestep, model_kwargs):
        """Run a target field without registering another DDP forward.

        This matters in the student phase: its differentiable forward must be
        the forward paired with the subsequent DDP backward.  Reward/fake
        targets are detached and therefore safely evaluated on the unwrapped
        module, after which the student adapter is re-enabled before backward.
        """
        self._activate(adapter_name, trainable=False)
        with torch.no_grad():
            prediction = self.model_adapter.model_forward(
                self._unwrapped(), hidden, timestep, **model_kwargs
            )
        return prediction.detach()

    def _frozen_fake_score_forward(
        self, hidden, timestep, model_kwargs, *, use_ema=False
    ):
        """Evaluate online or EMA fake-score without leaving parameters swapped."""
        if use_ema:
            if self.fake_score_ema is None:
                raise RuntimeError("EMA fake-score requested but it is not configured")
            self.fake_score_ema.copy_ema_to(self.fake_params, store_temp=True)
            try:
                return self._frozen_adapter_forward(
                    "fake_score", hidden, timestep, model_kwargs
                )
            finally:
                self.fake_score_ema.copy_temp_to(self.fake_params)
        return self._frozen_adapter_forward(
            "fake_score", hidden, timestep, model_kwargs
        )

    def _frozen_reward_fake_ema_forward(
        self, hidden, timestep, model_kwargs
    ):
        # Evaluate the reward field EMA while restoring online parameters.
        if self.reward_fake_ema is None:
            raise RuntimeError("reward fake EMA is not initialized")
        self.reward_fake_ema.copy_ema_to(self.reward_params, store_temp=True)
        try:
            return self._frozen_adapter_forward(
                "reward_fake", hidden, timestep, model_kwargs
            )
        finally:
            self.reward_fake_ema.copy_temp_to(self.reward_params)

    def _frozen_nft_old_forward(self, hidden, timestep, model_kwargs):
        """Evaluate and detach the configured DiffusionNFT old-policy field."""
        source = str(self.config.rise.nft_old_source)
        if source == "reward_fake_ema":
            prediction = self._frozen_reward_fake_ema_forward(
                hidden, timestep, model_kwargs
            )
        elif source == "fake_score":
            prediction = self._frozen_fake_score_forward(
                hidden, timestep, model_kwargs, use_ema=False
            )
        else:
            raise ValueError(
                "rise.nft_old_source must be reward_fake_ema or fake_score"
            )
        return prediction.detach()

    def _construct_reward_fields(
        self,
        fake_prediction,
        reward_prediction,
        *,
        beta=None,
    ):
        """Build fields from the complete reward score predicted by reward_fake."""
        beta = float(self.config.rise.beta if beta is None else beta)
        return reward_score_fields(
            fake_prediction=fake_prediction,
            reward_prediction=reward_prediction,
            beta=beta,
        )

    def _frozen_reward_fields(
        self, hidden, timestep, model_kwargs, fake_prediction, *, beta=None
    ):
        reward_prediction = self._frozen_adapter_forward(
            "reward_fake", hidden, timestep, model_kwargs
        )
        return self._construct_reward_fields(
            fake_prediction,
            reward_prediction,
            beta=beta,
        )


    def _field_generator(
        self,
        *,
        global_step,
        stage,
        inner_step=0,
        microbatch_index=0,
        time_index=0,
    ):
        process_index = int(getattr(self.accelerator, "process_index", 0))
        generator = torch.Generator(device=self.device)
        generator.manual_seed(field_rng_seed(
            seed=int(self.config.seed),
            global_step=int(global_step),
            process_index=process_index,
            stage=str(stage),
            inner_step=int(inner_step),
            microbatch_index=int(microbatch_index),
            time_index=int(time_index),
        ))
        return generator

    def _sample_field_sigmas(self, batch_size, *, generator=None):
        """Draw continuous times shared by every RISE training path."""
        return sample_field_sigmas(
            batch_size,
            method=str(self.config.rise.field_time_sampling),
            shift=float(self.config.rise.field_time_shift),
            device=self.device,
            sigma_min=float(self.config.dmd.sigma_min),
            sigma_max=float(self.config.dmd.sigma_max),
            generator=generator,
        )

    def _sample_field_state(self, x0, *, generator=None):
        """Draw one continuous-time state from the configured distribution."""
        sigma = self._sample_field_sigmas(
            x0.shape[0], generator=generator
        )
        noise = torch.randn(
            x0.shape,
            device=x0.device,
            dtype=x0.dtype,
            generator=generator,
        )
        xt, sigma_expanded, timestep, _ = self.construct_noisy_xt(
            x0, sigma, noise
        )
        return xt, sigma, sigma_expanded, timestep, noise


    def _fit_reward_and_fake(self, microbatches, *, global_step, fit_fake=True, fit_reward=True):
        """Fit the fake field, then fit the reward field on one rollout buffer.

        Each field gets ``nft_inner_steps`` independent optimizer rounds. The
        buffer's x0/advantages stay fixed, while every round draws fresh
        continuous times and noise. ``reward_fake`` always predicts the full
        reward score. DiffusionNFT uses the detached field selected by
        ``rise.nft_old_source`` as v_old; this does not change the student's
        mandatory reward_fake EMA teacher.
        """
        count = len(microbatches)
        if count <= 0:
            raise ValueError("joint-buffer fitting requires microbatches")
        fake_num_times, reward_num_times = resolve_field_time_counts(
            self.config.rise.joint_train_timesteps,
            getattr(self.config.rise, "reward_train_timesteps", 0),
        )
        fake_inner_steps, reward_inner_steps = resolve_field_inner_steps(
            self.config.rise.nft_inner_steps,
            getattr(self.config.rise, "reward_inner_steps", 0),
        )
        if not fit_fake:
            fake_inner_steps = 0
        fake_backwards_per_step = count * fake_num_times
        reward_backwards_per_step = count * reward_num_times

        fake_grad_norms = []
        fake_update_records = []
        fake_records = []
        log_update_norms = bool(
            getattr(self.config.rise, "log_parameter_update_norms", False)
        )
        timer = (None if getattr(getattr(self.config, "rise", None), "mode", "joint_buffer_nft_dmd") == "alternating_reward_dmd"
                 else getattr(self, "benchmark_phase_timer", None))
        if timer is not None:
            timer.mark("fake_score_fit")
        for inner_step in range(fake_inner_steps):
            self.optimizers["fake_score"].zero_grad()
            for microbatch_index, entries in enumerate(microbatches):
                x0, _states, _times, model_kwargs, _advantages = self._collate_entries(
                    entries
                )
                for time_index in range(fake_num_times):
                    generator = self._field_generator(
                        global_step=global_step,
                        stage="fake_fit",
                        inner_step=inner_step,
                        microbatch_index=microbatch_index,
                        time_index=time_index,
                    )
                    xt, sigma, _sigma_expanded, timestep, noise = (
                        self._sample_field_state(x0, generator=generator)
                    )
                    sync = (
                        microbatch_index + 1 == count
                        and time_index + 1 == fake_num_times
                    )
                    with self._sync_context(sync), create_autocast_context(self.accelerator):
                        fake_prediction = self.forward(
                            "fake_score",
                            xt.to(self.dtype),
                            timestep,
                            requires_grad=True,
                            **model_kwargs,
                        )
                        fake_loss, fake_info = fake_score_loss(
                            fake_prediction, x0, noise
                        )
                        self.accelerator.backward(
                            fake_loss / fake_backwards_per_step
                        )
                    fake_records.append({
                        "fake_score_loss": fake_loss.detach(),
                        "fake_fit_sigma": sigma.detach().mean(),
                        "fake_fit_timestep": timestep.detach().mean(),
                        "fake_inner_step": float(inner_step + 1),
                        **fake_info,
                    })
            fake_before = (
                snapshot_parameters(self.fake_params) if log_update_norms else None
            )
            fake_grad_norms.append(self._clip_and_step("fake_score", self.fake_params))
            if fake_before is not None:
                fake_update_records.append(
                    parameter_update_metrics(fake_before, self.fake_params)
                )

        if timer is not None and fit_reward:
            timer.mark("reward_score_fit_and_ema")
        reward_records = []
        pre_nft_mse = []
        reward_grad_norms = []
        reward_update_records = []
        if not fit_reward:
            self.optimizers["fake_score"].zero_grad()
            return {**self._mean_scalars(fake_records),
                "fake_score_grad_norm": sum(map(float, fake_grad_norms)) / len(fake_grad_norms),
                "fake_score_updates": float(fake_inner_steps),
                "fake_score_backwards": float(fake_backwards_per_step * fake_inner_steps),
                "reward_fake_updates": 0.0, "reward_fake_backwards": 0.0,
                "fit_backwards": float(fake_backwards_per_step * fake_inner_steps),
                "reward_optimizer_step": float(self.algorithm_state["reward_optimizer_step"])}
        reward_step = int(self.algorithm_state["reward_optimizer_step"])
        for inner_step in range(reward_inner_steps):
            self.optimizers["reward_fake"].zero_grad()
            for microbatch_index, entries in enumerate(microbatches):
                x0, _states, _times, model_kwargs, advantages = self._collate_entries(
                    entries
                )
                for time_index in range(reward_num_times):
                    generator = self._field_generator(
                        global_step=global_step,
                        stage="reward_fit",
                        inner_step=inner_step,
                        microbatch_index=microbatch_index,
                        time_index=time_index,
                    )
                    xt, sigma, sigma_expanded, timestep, noise = (
                        self._sample_field_state(x0, generator=generator)
                    )
                    base_prediction = None
                    if self.nft_config.reference_weight:
                        base_prediction = self.teacher(
                            xt.to(self.dtype), timestep, **model_kwargs
                        )
                    old_prediction = self._frozen_nft_old_forward(
                        xt.to(self.dtype), timestep, model_kwargs
                    )
                    sync = (
                        microbatch_index + 1 == count
                        and time_index + 1 == reward_num_times
                    )
                    with self._sync_context(sync), create_autocast_context(
                        self.accelerator
                    ):
                        reward_prediction = self.forward(
                            "reward_fake",
                            xt.to(self.dtype),
                            timestep,
                            requires_grad=True,
                            **model_kwargs,
                        )
                        (
                            _reward_score,
                            _positive_prediction,
                            _negative_prediction,
                            delta_v,
                        ) = self._construct_reward_fields(
                            old_prediction,
                            reward_prediction,
                        )
                        reward_score_loss = str(
                            getattr(self.config.rise, "reward_score_loss", "diffusion_nft")
                        )
                        if reward_score_loss == "diffusion_nft":
                            reward_loss, reward_info = diffusion_nft_loss(
                                forward_prediction=reward_prediction,
                                old_prediction=old_prediction,
                                reference_prediction=base_prediction,
                                xt=xt,
                                x0=x0,
                                sigma_expanded=sigma_expanded,
                                advantages=advantages,
                                config=self.nft_config,
                            )
                        elif reward_score_loss == "weighted_fm":
                            reward_weight_mode = str(
                                getattr(
                                    self.config.rise,
                                    "reward_score_weight_mode",
                                    "exp",
                                )
                            )
                            raw_weights = reward_weighted_fm_raw_weights(
                                advantages,
                                weight_mode=reward_weight_mode,
                                temperature=float(
                                    getattr(
                                        self.config.rise,
                                        "reward_score_weight_temperature",
                                        1.0,
                                    )
                                ),
                                log_weight_clip=float(
                                    getattr(
                                        self.config.rise,
                                        "reward_score_weight_log_clip",
                                        4.0,
                                    )
                                ),
                                advantage_clip_max=float(
                                    self.nft_config.advantage_clip_max
                                ),
                            )
                            global_weight_sum = self.accelerator.reduce(
                                raw_weights.sum(), reduction="sum"
                            )
                            global_weight_count = self.accelerator.reduce(
                                raw_weights.new_tensor(float(raw_weights.numel())),
                                reduction="sum",
                            )
                            global_weight_mean = global_weight_sum / global_weight_count.clamp(
                                min=1e-6
                            )
                            reward_loss, reward_info = reward_weighted_fm_loss(
                                forward_prediction=reward_prediction,
                                x0=x0,
                                noise=noise,
                                advantages=advantages,
                                weight_mode=reward_weight_mode,
                                advantage_clip_max=float(
                                    self.nft_config.advantage_clip_max
                                ),
                                temperature=float(
                                    getattr(
                                        self.config.rise,
                                        "reward_score_weight_temperature",
                                        1.0,
                                    )
                                ),
                                log_weight_clip=float(
                                    getattr(
                                        self.config.rise,
                                        "reward_score_weight_log_clip",
                                        4.0,
                                    )
                                ),
                                reference_prediction=base_prediction,
                                reference_weight=float(
                                    self.nft_config.reference_weight
                                ),
                                weight_mean=global_weight_mean,
                            )
                        else:
                            raise ValueError(
                                "unsupported rise.reward_score_loss: "
                                f"{reward_score_loss}"
                            )
                        self.accelerator.backward(
                            reward_loss / reward_backwards_per_step
                        )
                    if inner_step == 0:
                        pre_nft_mse.append(
                            torch.nn.functional.mse_loss(
                                reward_prediction.detach().float(),
                                old_prediction.float(),
                            )
                        )
                    reward_records.append({
                        "reward_fake_loss": reward_loss.detach(),
                        "reward_fit_sigma": sigma.detach().mean(),
                        "reward_fit_timestep": timestep.detach().mean(),
                        "nft_inner_step": float(inner_step + 1),
                        "reward_delta_v_rms": delta_v.detach().float().square().mean().sqrt(),
                        **reward_info,
                    })
            reward_before = (
                snapshot_parameters(self.reward_params) if log_update_norms else None
            )
            if not fit_fake and not bool(torch.isfinite(torch.stack([
                row["reward_fake_loss"] for row in reward_records
            ])).all()):
                raise FloatingPointError("nonfinite alternating reward loss before optimizer update")
            reward_grad_norms.append(
                self._clip_and_step("reward_fake", self.reward_params)
            )
            ema_decay = resolve_reward_fake_ema_decay(
                reward_step + 1,
                str(self.config.rise.reward_fake_ema_schedule),
                float(self.config.rise.reward_fake_ema_fixed_decay),
                int(getattr(self, "reward_fake_ema_decay_type", 1)),
            )
            self.reward_fake_ema.step(
                self.reward_params,
                reward_step,
                decay_override=ema_decay,
            )
            reward_step += 1
            self.algorithm_state["reward_optimizer_step"] = reward_step
            if reward_before is not None:
                reward_update_records.append(
                    parameter_update_metrics(reward_before, self.reward_params)
                )

        if timer is not None:
            timer.mark("field_metrics_and_cleanup")
        reward_grad_norm = sum(float(value) for value in reward_grad_norms) / len(
            reward_grad_norms
        )
        fake_grad_norm = sum(float(value) for value in fake_grad_norms) / len(
            fake_grad_norms or [0]
        )

        metrics = self._mean_scalars(fake_records)
        metrics.update(self._mean_scalars(reward_records))
        if log_update_norms:
            for prefix, records in (
                ("fake_score", fake_update_records),
                ("reward_fake", reward_update_records),
            ):
                update_metrics = self._mean_scalars(records)
                metrics.update({
                    f"{prefix}_{key}": value
                    for key, value in update_metrics.items()
                })
        # ``old_prediction`` is the resolved DiffusionNFT v_old field.  Keep
        # the historical key for checkpoint/log compatibility, but expose an
        # unambiguous name so the EMA-vs-fake-score ablation can be read
        # directly from metrics.jsonl.
        metrics["reward_fake_vs_v_old_mse_pre_nft"] = torch.stack(
            pre_nft_mse
        ).mean()
        metrics["reward_fake_vs_fake_score_mse_pre_nft"] = metrics[
            "reward_fake_vs_v_old_mse_pre_nft"
        ]
        metrics["fit_sigma"] = 0.5 * (
            metrics["reward_fit_sigma"] + metrics.get("fake_fit_sigma", metrics["reward_fit_sigma"])
        )
        metrics.update({
            "reward_fake_grad_norm": reward_grad_norm,
            "fake_score_grad_norm": fake_grad_norm,
            "reward_optimizer_step": float(reward_step),
            "reward_fake_ema_enabled": 1.0,
            "nft_old_source_reward_fake_ema": float(
                str(self.config.rise.nft_old_source) == "reward_fake_ema"
            ),
            "nft_old_source_fake_score": float(
                str(self.config.rise.nft_old_source) == "fake_score"
            ),
            "reward_fake_ema_decay_current": float(
                resolve_reward_fake_ema_decay(
                    reward_step,
                    str(self.config.rise.reward_fake_ema_schedule),
                    float(self.config.rise.reward_fake_ema_fixed_decay),
                    int(getattr(self, "reward_fake_ema_decay_type", 1)),
                )
            ),
            "reward_fake_ema_decay_type": float(
                getattr(self, "reward_fake_ema_decay_type", 1)
            ),
            "reward_score_is_full_field": 1.0,
            "reward_copy_updates": 0.0,
            "nft_inner_steps": float(fake_inner_steps if fit_fake else reward_inner_steps),
            "fake_inner_steps": float(fake_inner_steps),
            "reward_inner_steps": float(reward_inner_steps),
            "reward_fake_updates": float(reward_inner_steps),
            "fake_score_updates": float(fake_inner_steps),
            "reward_fake_backwards": float(
                reward_backwards_per_step * reward_inner_steps
            ),
            "fake_score_backwards": float(
                fake_backwards_per_step * fake_inner_steps
            ),
            "fit_backwards": float(
                fake_backwards_per_step * fake_inner_steps
                + reward_backwards_per_step * reward_inner_steps
            ),
            "field_train_timesteps": float(fake_num_times),
            "fake_field_train_timesteps": float(fake_num_times),
            "reward_field_train_timesteps": float(reward_num_times),
            "field_times_shared": 0.0,
            "field_time_shift": float(self.config.rise.field_time_shift),
        })
        raw_reward_optimizer = getattr(
            self.optimizers["reward_fake"],
            "optimizer",
            self.optimizers["reward_fake"],
        )
        raw_fake_optimizer = getattr(
            self.optimizers["fake_score"],
            "optimizer",
            self.optimizers["fake_score"],
        )
        metrics["reward_fake_learning_rate"] = float(
            raw_reward_optimizer.param_groups[0]["lr"]
        )
        metrics["fake_score_learning_rate"] = float(
            raw_fake_optimizer.param_groups[0]["lr"]
        )
        metrics["reward_field_loss"] = str(
            getattr(self.config.rise, "reward_score_loss", "diffusion_nft")
        )
        metrics["reward_weight_mode"] = str(
            getattr(self.config.rise, "reward_score_weight_mode", "exp")
            if metrics["reward_field_loss"] == "weighted_fm"
            else "diffusion_nft"
        )
        for prefix, grad_norm in (
            ("fake_score", fake_grad_norm),
            ("reward_fake", reward_grad_norm),
        ):
            update_norm = metrics.get(f"{prefix}_update_norm")
            if update_norm is not None:
                metrics[f"{prefix}_update_to_grad_ratio"] = float(
                    update_norm
                ) / max(float(grad_norm), 1e-12)
        return metrics

    def _sample_trajectory_indices(self, global_step, num_steps, count):
        if num_steps <= 0:
            raise ValueError("trajectory must contain at least one state")
        if not 1 <= count <= num_steps:
            raise ValueError("trajectory timestep count must be in [1, num_steps]")
        targets = torch.zeros(count, device=self.device, dtype=torch.long)
        is_main = bool(getattr(self.accelerator, "is_main_process", True))
        if is_main:
            generator = torch.Generator(device="cpu").manual_seed(
                int(self.config.seed) + int(global_step) * 65_537
            )
            policy = str(self.config.rise.trajectory_state_sampling)
            if policy == "uniform":
                selected = torch.randperm(num_steps, generator=generator)[:count]
            elif policy == "force_first":
                tail = torch.randperm(num_steps - 1, generator=generator)[:count - 1] + 1
                selected = torch.cat((torch.zeros(1, dtype=torch.long), tail))
            elif policy in {"fixed_first_two", "first_two_to_uniform"}:
                if count != 2 or num_steps < 2:
                    raise ValueError(
                        "fixed-first-two trajectory sampling requires two of at least two states"
                    )
                probability = trajectory_fixed_probability(
                    policy,
                    int(global_step),
                    int(self.config.rise.trajectory_state_anneal_steps),
                )
                force_first_two = policy == "fixed_first_two" or (
                    torch.rand((), generator=generator).item() < probability
                )
                selected = (
                    torch.tensor([0, 1], dtype=torch.long)
                    if force_first_two
                    else torch.randperm(num_steps, generator=generator)[:count]
                )
            else:
                raise ValueError(f"unsupported trajectory state sampling: {policy}")
            targets.copy_(selected.to(device=self.device))
        if torch.distributed.is_initialized():
            torch.distributed.broadcast(targets, 0)
        return [int(item) for item in targets.tolist()]


    def _sample_per_image_trajectory_indices(
        self, global_step, num_steps, count, batch_size, microbatch_index
    ):
        """Independent ordered samples without replacement; no rank broadcast.

        A dedicated RNG stream leaves field time/noise draws unchanged. Sparse
        rollouts supply their flattened rollout step, so each rollout is fresh.
        """
        if batch_size <= 0 or not 1 <= count <= num_steps:
            raise ValueError("invalid per-image trajectory sample dimensions")
        generator = self._field_generator(
            global_step=global_step, stage="student_trajectory",
            microbatch_index=microbatch_index,
        )
        return torch.multinomial(
            torch.ones(batch_size, num_steps, device=self.device),
            count, replacement=False, generator=generator,
        )

    def _project_student_trajectory_reward(
        self, microbatches, *, global_step, target_indices
    ):
        """Project the student toward the Reward Score EMA field only."""
        count = len(microbatches)
        num_times = int(self.config.rise.joint_train_timesteps)
        if count <= 0 or (target_indices is not None and len(target_indices) != num_times):
            raise ValueError("student projection requires every configured timestep")
        total_backwards = count * num_times
        self.optimizers["student"].zero_grad()
        records = []
        for microbatch_index, entries in enumerate(microbatches):
            (
                buffer_x0,
                trajectory_states,
                trajectory_timesteps,
                model_kwargs,
                _advantages,
            ) = self._collate_entries(entries)
            batch_size = trajectory_states.shape[0]
            if target_indices is None:
                indices = self._sample_per_image_trajectory_indices(
                    global_step, trajectory_timesteps.numel(), num_times,
                    batch_size, microbatch_index,
                )
            else:
                indices = torch.as_tensor(target_indices, device=self.device).expand(batch_size, -1)
            if bool(((indices < 0) | (indices >= trajectory_timesteps.numel())).any()):
                raise ValueError("target trajectory index is out of range")
            for time_index in range(num_times):
                target_index = indices[:, time_index]
                student_input = trajectory_states[
                    torch.arange(batch_size, device=self.device), target_index
                ].detach()
                target_timestep = trajectory_timesteps[target_index]
                sigma_in_expanded = (
                    target_timestep.float() / 1000.0
                ).view(target_timestep.shape[0], *([1] * (student_input.ndim - 1)))
                sync = (
                    microbatch_index + 1 == count
                    and time_index + 1 == num_times
                )
                with self._sync_context(sync), create_autocast_context(self.accelerator):
                    student_velocity = self.forward(
                        "default",
                        student_input.to(self.dtype),
                        target_timestep,
                        requires_grad=True,
                        **model_kwargs,
                    )
                    student_x0 = (
                        student_input.float()
                        - sigma_in_expanded.float() * student_velocity.float()
                    )
                    (
                        xt_dmd,
                        sigma_dmd,
                        sigma_dmd_expanded,
                        timestep_dmd,
                        _noise,
                    ) = self._sample_field_state(
                        student_x0.detach(),
                        generator=self._field_generator(
                            global_step=global_step,
                            stage="student_reward",
                            microbatch_index=microbatch_index,
                            time_index=time_index,
                        ),
                    )
                    fake_prediction = self._frozen_adapter_forward(
                        "fake_score",
                        xt_dmd.to(self.dtype),
                        timestep_dmd,
                        model_kwargs,
                    )
                    reward_teacher_prediction = self._frozen_reward_fake_ema_forward(
                        xt_dmd.to(self.dtype), timestep_dmd, model_kwargs
                    )
                    self._activate("default", trainable=True)
                    reward_loss, reward_info = dmd_loss(
                        student_x0=student_x0,
                        xt=xt_dmd,
                        sigma=sigma_dmd_expanded,
                        teacher_prediction=reward_teacher_prediction,
                        fake_prediction=fake_prediction,
                        norm_clip_min=self.config.dmd.norm_clip_min,
                    )
                    reward_weight = float(self.config.rise.reward_field_strength)
                    generation_loss = reward_weight * reward_loss
                    dmd_info = {
                        "reward_dmd_loss": reward_loss.detach(),
                        "reward_dmd_weight": torch.as_tensor(
                            reward_weight,
                            device=student_x0.device,
                            dtype=torch.float32,
                        ),
                        "reward_dm_effect_norm": reward_info["dm_effect_norm"],
                        "reward_dm_norm_factor_mean": reward_info[
                            "dm_norm_factor_mean"
                        ],
                        "reward_raw_effect_norm": reward_info[
                            "x0_real_x0_fake_norm"
                        ],
                        "reward_teacher_sigma": reward_info["teacher_sigma"],
                        "reward_student_dmd_sigma": sigma_dmd.detach().mean(),
                        "reward_teacher_vs_fake_mse": torch.nn.functional.mse_loss(
                            reward_teacher_prediction.detach().float(),
                            fake_prediction.detach().float(),
                        ),
                        "reward_teacher_norm": reward_teacher_prediction.detach().float().square().mean().sqrt(),
                        "fake_score_norm": fake_prediction.detach().float().square().mean().sqrt(),
                        "reward_teacher_fake_cosine": torch.nn.functional.cosine_similarity(
                            reward_teacher_prediction.detach().float().flatten(1),
                            fake_prediction.detach().float().flatten(1),
                            dim=1,
                        ).mean(),
                    }
                    self.accelerator.backward(generation_loss / total_backwards)
                rollout_gap = student_x0.detach().float() - buffer_x0.detach().float()
                rollout_gap_l1 = rollout_gap.abs().mean()
                rollout_gap_rms = rollout_gap.square().mean().sqrt()
                records.append({
                    "generator_loss": generation_loss.detach(),
                    "student_x0_mean": student_x0.detach().float().mean(),
                    "student_x0_var": student_x0.detach().float().var(),
                    "student_input_sigma": target_timestep.detach().mean() / 1000.0,
                    "student_dmd_sigma": sigma_dmd.detach().mean(),
                    "student_target_index": target_index.float().mean(),
                    "student_x0_to_rollout_l1": rollout_gap_l1,
                    "student_x0_to_rollout_rms": rollout_gap_rms,
                    **({
                        f"student_trajectory_fraction_index_{j}": (target_index == j).float().mean()
                        for j in range(trajectory_timesteps.numel())
                    } if target_indices is None else {
                        f"student_x0_to_rollout_l1_index_{int(target_indices[time_index])}": rollout_gap_l1,
                        f"student_x0_to_rollout_rms_index_{int(target_indices[time_index])}": rollout_gap_rms,
                    }),
                    **dmd_info,
                })

        student_before = (
            snapshot_parameters(self.student_params)
            if bool(getattr(self.config.rise, "log_parameter_update_norms", False))
            else None
        )
        student_grad_norm = self._clip_and_step("student", self.student_params)
        metrics = self._mean_scalars(records)
        if student_before is not None:
            metrics.update({
                f"student_{key}": value
                for key, value in parameter_update_metrics(
                    student_before, self.student_params
                ).items()
            })
        metrics["student_grad_norm"] = student_grad_norm
        reward_effect = metrics.get("reward_dm_effect_norm")
        raw_reward_effect = metrics.get("reward_raw_effect_norm")
        if reward_effect is not None and raw_reward_effect is not None:
            metrics["reward_projection_gain"] = float(reward_effect) / max(
                float(raw_reward_effect), 1e-12
            )
            metrics["student_grad_to_reward_effect_ratio"] = float(
                student_grad_norm
            ) / max(float(reward_effect), 1e-12)
        positive_norm = metrics.get("reward_positive_norm_factor_mean")
        negative_norm = metrics.get("reward_negative_norm_factor_mean")
        if positive_norm is not None and negative_norm is not None:
            metrics["reward_positive_to_negative_norm_ratio"] = float(
                positive_norm
            ) / max(float(negative_norm), 1e-12)
        if metrics.get("student_update_norm") is not None:
            metrics["student_update_to_grad_ratio"] = float(
                metrics["student_update_norm"]
            ) / max(float(student_grad_norm), 1e-12)
        metrics["student_updated"] = 1.0
        metrics["student_updates"] = 1.0
        metrics["student_backwards"] = float(total_backwards)
        metrics["student_target_timesteps"] = float(num_times)
        metrics["dmd_train_timesteps"] = float(num_times)
        return metrics


    def save_checkpoint(self, path, global_step, runtime_state=None):
        if getattr(getattr(self.config, "rise", None), "mode", "joint_buffer_nft_dmd") == "joint_buffer_sparse_reward" and not self.algorithm_state.get("sparse_cycle_complete"):
            raise RuntimeError("refusing to checkpoint an incomplete sparse-reward cycle")
        if getattr(getattr(self.config, "rise", None), "mode", "joint_buffer_nft_dmd") == "alternating_reward_dmd" and not self.algorithm_state.get("alternating_cycle_complete"):
            raise RuntimeError("refusing to checkpoint an incomplete alternating cycle")
        self.algorithm_state["trajectory_indices_per_image"] = (
            getattr(self.config.rise, "trajectory_state_sampling", "uniform") == "uniform_per_image"
        )
        return super().save_checkpoint(path, global_step, runtime_state=runtime_state)



    def step(self, groups, global_step, *, fit_reward=True, student_ema_step=None):
        expected = int(self.config.rise.buffer_groups)
        if len(groups) != expected:
            raise ValueError(
                f"RISE requires exactly {expected} groups per outer step"
            )
        timer = (BenchmarkPhases(self.device)
                 if (getattr(self, "benchmark_phase_timing", False)
                     or (getattr(getattr(self.config, "rise", None), "mode", "joint_buffer_nft_dmd") == "joint_buffer_sparse_reward"
                         and getattr(self.config.train, "record_compute_cost", False))) else None)
        self.benchmark_phase_timer = timer
        if timer is not None:
            timer.mark("rollout_generation")
        self._collect_rollout_buffer(groups, global_step)
        if timer is not None:
            timer.mark("decode_and_reward_scoring")
        if fit_reward:
            local_reward_means = self._score_rollout_buffer()
            reward_stats = self._finalize_buffer_advantages()
        else:
            local_reward_means, reward_stats = [], {}
            # Collation has a fixed shape contract. These placeholders never
            # enter an objective: fake FM and student DMD do not use advantages.
            for entry in self.reward_buffer:
                entry.advantages = torch.zeros(entry.x0.shape[0], device=entry.x0.device)
        if timer is not None:
            timer.mark("buffer_preparation")
        microbatches = self._make_microbatches(global_step)
        transfer_metrics = {}
        offload_text = bool(getattr(self.config.rise, "text_encoder_offload", False))
        offload_reward = bool(getattr(self.config.rise, "reward_scorer_offload", False))
        if offload_text and offload_reward:
            raise ValueError("text and reward scorer offload are mutually exclusive")
        if offload_text:
            if timer is not None:
                timer.mark("text_encoder_offload")
            self.runtime_phase = "text_encoder_offload"
            self.text_encoder_transfer_metrics = transfer_metrics
            moved = self.move_text_encoders("cpu")
            transfer_metrics.update({
                "text_encoder_offload_seconds": moved["seconds"],
                "text_encoder_allocated_before_offload": moved["allocated_before"],
                "text_encoder_allocated_after_offload": moved["allocated_after"],
            })
            self.runtime_phase = "field_fit"
        if offload_reward:
            if timer is not None:
                timer.mark("reward_scorer_offload")
            self.runtime_phase = "reward_scorer_offload"
            self.reward_scorer_transfer_metrics = transfer_metrics
            moved = self.move_reward_scorers("cpu")
            transfer_metrics.update({
                "reward_scorer_offload_seconds": moved["seconds"],
                "reward_scorer_allocated_before_offload": moved["allocated_before"],
                "reward_scorer_allocated_after_offload": moved["allocated_after"],
            })
            self.runtime_phase = "field_fit"
        # On failure leave the encoders on CPU and propagate the original error;
        # restoring them while an OOM traceback holds activations can mask it.
        fit_metrics = self._fit_reward_and_fake(
            microbatches, global_step=global_step, **({} if fit_reward else {"fit_reward": False})
        )
        first = self.reward_buffer[0]
        if timer is not None:
            timer.mark("student_projection")
        per_image = self.config.rise.trajectory_state_sampling == "uniform_per_image"
        target_indices = None if per_image else self._sample_trajectory_indices(
            global_step,
            int(first.trajectory_timesteps.numel()),
            int(self.config.rise.joint_train_timesteps),
        )
        if offload_text or offload_reward:
            self.runtime_phase = "student_projection"
        student_metrics = self._project_student_trajectory_reward(
            microbatches,
            global_step=global_step,
            target_indices=target_indices,
        )
        trajectory_policy = str(self.config.rise.trajectory_state_sampling)
        student_metrics.update({
            "trajectory_indices_per_image": float(per_image),
            "trajectory_index_0": float(target_indices[0]) if target_indices is not None else -1.0,
            "trajectory_index_1": float(
                target_indices[1] if target_indices is not None and len(target_indices) > 1 else -1
            ),
            "trajectory_first_two_selected": float(
                target_indices is not None and len(target_indices) == 2 and sorted(target_indices) == [0, 1]
            ),
            "trajectory_first_two_probability": trajectory_fixed_probability(
                trajectory_policy,
                int(global_step),
                int(self.config.rise.trajectory_state_anneal_steps),
            ),
        })
        phase = "joint_trajectory_reward_outer_step"
        if timer is not None:
            timer.mark("student_ema_and_cleanup")
        self._update_student_ema(global_step if student_ema_step is None else student_ema_step)
        self.reward_buffer.clear()
        if offload_text:
            if timer is not None:
                timer.mark("text_encoder_restore")
            self.runtime_phase = "text_encoder_restore"
            moved = self.move_text_encoders(self.device)
            transfer_metrics.update({
                "text_encoder_restore_seconds": moved["seconds"],
                "text_encoder_allocated_after_restore": moved["allocated_after"],
                "text_encoder_gpu_restored": 1.0,
            })
            self.runtime_phase = "complete"
        if offload_reward:
            if timer is not None:
                timer.mark("reward_scorer_restore")
            self.runtime_phase = "reward_scorer_restore"
            moved = self.move_reward_scorers(self.device)
            transfer_metrics.update({
                "reward_scorer_restore_seconds": moved["seconds"],
                "reward_scorer_allocated_after_restore": moved["allocated_after"],
                "reward_scorer_gpu_restored": 1.0,
            })
            self.runtime_phase = "complete"
        if timer is not None:
            timer.finish()

        return {
            "phase": phase,
            "buffer_groups": float(expected),
            "buffer_local_samples": float(
                expected * int(self.config.sample.per_device_batch_size)
            ),
            **({"reward": torch.stack(local_reward_means).mean().detach()} if fit_reward else {}),
            **reward_stats,
            **fit_metrics,
            **student_metrics,
            **transfer_metrics,
            **({"phase_seconds_" + k: v["seconds"] for k, v in timer.rows.items()} if timer is not None else {}),
        }
