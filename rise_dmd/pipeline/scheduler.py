"""FlowMatch Euler policies shared by the supported model families.

Training, online previews, and standalone evaluation deliberately use the
same four-step solver. Sana checkpoints ship with a flow DPM-Solver for
inference, so their adapter replaces it explicitly instead of silently
changing the controlled few-step protocol.
"""

from __future__ import annotations

import torch


SCHEDULER_NAME = "flow_match_euler"
DEFAULT_SHIFT = 3.0
DEFAULT_STUDENT_STEPS = 4


def configure_sd35_scheduler(pipeline, shift: float = DEFAULT_SHIFT):
    """Rebuild the pretrained SD3.5 FlowMatch Euler scheduler with ``shift``."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    scheduler = pipeline.scheduler
    if not isinstance(scheduler, FlowMatchEulerDiscreteScheduler):
        raise TypeError(
            "RISE-DMD requires FlowMatchEulerDiscreteScheduler, got "
            f"{type(scheduler).__name__}"
        )
    pipeline.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
        scheduler.config,
        shift=float(shift),
    )
    return pipeline.scheduler


def configure_sana_scheduler(pipeline, shift: float = DEFAULT_SHIFT):
    """Install Sana's linear-flow Euler solver with the configured shift."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    pipeline.scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=float(shift),
        use_dynamic_shifting=False,
    )
    return pipeline.scheduler


def set_scheduler_timesteps(scheduler, num_inference_steps, device):
    """Reset and return the native Euler grid for an independent trajectory."""
    scheduler.set_timesteps(
        num_inference_steps=int(num_inference_steps),
        device=device,
    )
    return scheduler.timesteps


def consistency_resample_step(
    sample,
    velocity,
    sigma,
    next_sigma,
    *,
    generator=None,
):
    """Estimate x0, then re-noise it at the next flow sigma.

    This is the project-local stochastic consistency ablation. The caller
    supplies the scheduler's actual sigma values, so no timestep shift is
    reconstructed or applied here.
    """
    sample_float = sample.float()
    velocity_float = velocity.float()
    sigma = torch.as_tensor(sigma, device=sample.device, dtype=torch.float32)
    next_sigma = torch.as_tensor(
        next_sigma, device=sample.device, dtype=torch.float32
    )
    sigma = sigma.reshape(1, *([1] * (sample.ndim - 1)))
    next_sigma = next_sigma.reshape(1, *([1] * (sample.ndim - 1)))
    x0 = sample_float - sigma * velocity_float
    noise = torch.randn(
        sample.shape,
        device=sample.device,
        dtype=sample_float.dtype,
        generator=generator,
    )
    next_sample = (1.0 - next_sigma) * x0 + next_sigma * noise
    return next_sample.to(sample.dtype), x0


def scheduler_metadata(scheduler) -> dict:
    """Return fields that are persisted in every resolved experiment config."""
    return {
        "name": SCHEDULER_NAME,
        "class": type(scheduler).__name__,
        "shift": float(getattr(scheduler.config, "shift", DEFAULT_SHIFT)),
    }
