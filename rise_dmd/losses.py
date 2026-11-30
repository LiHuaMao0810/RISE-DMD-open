"""Clean and reward-directed DMD loss primitives."""
import math
import torch

def should_update_student(global_step, update_ratio):
    """Test an update counter; clean DMD passes completed outer rounds."""
    update_ratio = int(update_ratio)
    if update_ratio <= 0:
        raise ValueError("train.student_update_ratio must be positive")
    return int(global_step) % update_ratio == 0


def apply_teacher_guidance(unconditional, conditional, scale):
    """Fold classifier-free guidance into the frozen teacher score."""
    return unconditional + float(scale) * (conditional - unconditional)


def flow_sigma(timestep: torch.Tensor, ndim: int) -> torch.Tensor:
    """Convert SD3's [0, 1000] timestep convention to broadcast flow sigma."""
    return (timestep.float() / 1000.0).view(timestep.shape[0], *([1] * (ndim - 1)))


def expand_sigma(sigma: torch.Tensor, ndim: int) -> torch.Tensor:
    return sigma.view(-1, *([1] * (ndim - 1)))


def fake_score_loss(prediction, x0, noise):
    """Flow-matching regression used to fit the score of student samples."""
    target = noise - x0
    loss = torch.nn.functional.mse_loss(
        prediction.float(), target.detach().float(), reduction="mean"
    )
    return loss, {
        "v_target_norm": target.abs().mean().detach(),
        "fake_score_pred_norm": prediction.abs().mean().detach(),
        "prediction_error": (prediction - target).abs().mean().detach(),
    }


def dmd_loss(
    *,
    student_x0,
    xt,
    sigma,
    teacher_prediction,
    fake_prediction,
    reward_prediction=None,
    reward_strength=0.0,
    norm_clip_min=0.1,
):
    """Normalized x0-space score-field difference.

    Gradients flow only through ``student_x0``.  Target fields are detached.
    When ``teacher_prediction`` is None the reward field is the sole real
    score, matching RISE's reward-branch generator objective.
    """
    student_x0 = student_x0.float()
    fake_x0 = xt.float() - sigma.float() * fake_prediction.detach().float()
    real_x0 = (
        None
        if teacher_prediction is None
        else xt.float() - sigma.float() * teacher_prediction.detach().float()
    )
    reward_x0 = (
        None
        if reward_prediction is None
        else xt.float() - sigma.float() * reward_prediction.detach().float()
    )

    if real_x0 is None:
        effect = float(reward_strength) * (reward_x0 - fake_x0)
        anchor = reward_x0
        base_effect = None
    else:
        base_effect = real_x0 - fake_x0
        effect = base_effect
        if reward_x0 is not None and reward_strength != 0.0:
            effect = effect + float(reward_strength) * (reward_x0 - fake_x0)
        anchor = real_x0

    spatial_dims = tuple(range(1, student_x0.ndim))
    norm = (anchor - student_x0.detach()).abs().mean(
        dim=spatial_dims, keepdim=True
    ).add(1e-8).clamp(min=float(norm_clip_min))
    normalized_effect = torch.nan_to_num(effect / norm)
    target = student_x0.detach() + normalized_effect
    loss = torch.nn.functional.mse_loss(student_x0, target.detach(), reduction="mean")
    info = {
        "dm_effect_norm": normalized_effect.abs().mean().detach(),
        "dm_norm_factor_mean": norm.mean().detach(),
        "x0_student_mean": student_x0.mean().detach(),
        "x0_student_var": student_x0.var().detach(),
        "teacher_sigma": sigma.flatten().mean().detach(),
    }
    if base_effect is not None:
        info["x0_real_x0_fake_norm"] = base_effect.abs().mean().detach()
        info["x0_real_x0_student_norm"] = (
            real_x0 - student_x0.detach()
        ).abs().mean().detach()
    else:
        info["reward_effect_norm"] = (reward_x0 - fake_x0).abs().mean().detach()
        info["reward_strength"] = torch.as_tensor(
            reward_strength, device=student_x0.device, dtype=torch.float32
        )
    return loss, info


def cosine_decay(step: int, duration: int) -> float:
    """1 at step 0, 0 at and after ``duration``."""
    if duration <= 0 or step >= duration:
        return 0.0
    progress = max(step, 0) / float(duration)
    return 0.5 * (1.0 + math.cos(math.pi * progress))
