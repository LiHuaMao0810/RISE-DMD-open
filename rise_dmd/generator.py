"""Single-time velocity student and FlowMatch Euler trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rise_dmd.losses import flow_sigma
from rise_dmd.pipeline.scheduler import set_scheduler_timesteps
from rise_dmd.utils.common import create_autocast_context


@dataclass(frozen=True)
class StudentRolloutOutput:
    x0: torch.Tensor
    final_input: torch.Tensor
    target_index: int
    num_steps: int
    target_timestep: torch.Tensor


class Generator:
    """Sampling operations on the active student adapter."""

    def prepare_latents(self, batch_size, generator=None):
        return self.pipeline.prepare_latents(
            batch_size,
            self._unwrapped().config.in_channels,
            self.config.height,
            self.config.width,
            self.model_adapter.get_latent_dtype(self.dtype),
            self.device,
            generator,
        )

    def student_rollout(
        self, initial_latents, timesteps, model_kwargs, target_index, *, generator=None
    ):
        """Detached Euler prefix plus a detached x0 prediction at the target state.

        The differentiable student forward is intentionally *not* performed
        here.  Callers run it in a fresh autocast context.
        """
        del generator
        if timesteps.ndim != 1 or timesteps.numel() == 0:
            raise ValueError("timesteps must be a non-empty 1D tensor")
        if not 0 <= target_index < timesteps.numel():
            raise ValueError(
                f"target_index={target_index} is outside [0, {timesteps.numel() - 1}]"
            )
        current = initial_latents
        set_scheduler_timesteps(
            self.pipeline.scheduler, int(self.config.sample.num_steps), self.device
        )
        for index in range(target_index):
            timestep = timesteps[index]
            with torch.no_grad():
                velocity = self.forward(
                    "default",
                    current.to(self.dtype),
                    timestep.expand(current.shape[0]),
                    requires_grad=False,
                    **model_kwargs,
                )
                current = self.pipeline.scheduler.step(
                    velocity, timestep, current, return_dict=False
                )[0].to(current.dtype)
        final_input = current.detach()
        final_timestep = timesteps[target_index].expand(final_input.shape[0])
        sigma = flow_sigma(final_timestep, final_input.ndim)
        with torch.no_grad():
            velocity = self.forward(
                "default",
                final_input.to(self.dtype),
                final_timestep,
                requires_grad=False,
                **model_kwargs,
            )
            x0 = final_input.float() - sigma * velocity.float()
        return StudentRolloutOutput(
            x0=x0.detach(),
            final_input=final_input,
            target_index=int(target_index),
            num_steps=int(target_index + 1),
            target_timestep=final_timestep,
        )

    def student_x0_forward(self, rollout: StudentRolloutOutput, model_kwargs):
        """Exactly one differentiable student forward at the detached target state."""
        final_input = rollout.final_input.detach()
        velocity = self.forward(
            "default",
            final_input.to(self.dtype),
            rollout.target_timestep,
            requires_grad=True,
            **model_kwargs,
        )
        sigma = flow_sigma(rollout.target_timestep, final_input.ndim)
        return final_input.float() - sigma * velocity.float()

    def student_sample(self, initial_latents, timesteps, model_kwargs, *, generator=None):
        del generator
        current = initial_latents
        set_scheduler_timesteps(self.pipeline.scheduler, int(timesteps.numel()), self.device)
        with torch.no_grad():
            for timestep in timesteps:
                batch_timestep = timestep.expand(current.shape[0])
                velocity = self.forward(
                    "default",
                    current.to(self.dtype),
                    batch_timestep,
                    requires_grad=False,
                    **model_kwargs,
                )
                current = self.pipeline.scheduler.step(
                    velocity, timestep, current, return_dict=False
                )[0].to(current.dtype)
        return current

    @torch.no_grad()
    def sample(self, group, nfe, seed=None):
        prompts, _metadata = group
        was_training = self.transformer.training
        self.transformer.eval()
        self._activate("default", trainable=False)
        model_kwargs = self.encode_prompts(prompts)
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
        initial = self.prepare_latents(len(prompts), generator)
        set_scheduler_timesteps(self.pipeline.scheduler, int(nfe), self.device)
        timesteps = self.pipeline.scheduler.timesteps.clone()
        with create_autocast_context(self.accelerator):
            x0 = self.student_sample(
                initial, timesteps, model_kwargs, generator=generator
            )
            images = self.model_adapter.decode_latents(
                x0, self.pipeline.vae, self.pipeline.image_processor, "pt"
            )
        if was_training:
            self.transformer.train()
        return images

    def _student_sample_with_trajectory(
        self, initial_latents, timesteps, model_kwargs, *, generator=None
    ):
        """Run the exact inference Euler scheduler and cache each model-input state."""
        del generator
        if timesteps.ndim != 1 or timesteps.numel() == 0:
            raise ValueError("timesteps must be a non-empty 1D tensor")
        set_scheduler_timesteps(
            self.pipeline.scheduler, int(timesteps.numel()), self.device
        )
        actual_timesteps = self.pipeline.scheduler.timesteps
        if not torch.equal(actual_timesteps.float(), timesteps.float()):
            raise RuntimeError("scheduler timestep grid changed while collecting rollout")
        current = initial_latents
        states = []
        with torch.no_grad():
            for timestep in actual_timesteps:
                states.append(current.detach())
                batch_timestep = timestep.expand(current.shape[0])
                velocity = self.forward(
                    "default",
                    current.to(self.dtype),
                    batch_timestep,
                    requires_grad=False,
                    **model_kwargs,
                )
                current = self.pipeline.scheduler.step(
                    velocity, timestep, current, return_dict=False
                )[0].to(current.dtype)
        return current.detach(), torch.stack(states, dim=1).detach()
