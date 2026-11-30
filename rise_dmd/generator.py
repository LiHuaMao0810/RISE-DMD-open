"""SD3.5 one-time velocity student and FlowMatch Euler trajectories."""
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
        if timesteps.ndim != 1 or timesteps.numel() == 0:
            raise ValueError("timesteps must be a non-empty 1D tensor")
        if not 0 <= target_index < timesteps.numel():
            raise ValueError(
                f"target_index={target_index} is outside [0, {timesteps.numel() - 1}]"
            )
        current = initial_latents
        sampler_mode = str(
            getattr(self.config.sample, "trajectory_sampler", "euler")
        )
        if sampler_mode not in {"euler", "consistency_resample"}:
            raise ValueError(f"unsupported trajectory sampler: {sampler_mode}")
        set_scheduler_timesteps(
            self.pipeline.scheduler, int(self.config.sample.num_steps), self.device
        )
        sigmas = None
        if sampler_mode == "consistency_resample":
            if not hasattr(self.pipeline.scheduler, "sigmas"):
                raise RuntimeError("consistency_resample requires scheduler sigmas")
            sigmas = self.pipeline.scheduler.sigmas[: timesteps.numel() + 1].to(
                device=current.device, dtype=torch.float32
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
                if sampler_mode == "euler":
                    current = self.pipeline.scheduler.step(
                        velocity, timestep, current, return_dict=False
                    )[0].to(current.dtype)
                else:
                    from rise_dmd.pipeline.scheduler import consistency_resample_step

                    current, _x0 = consistency_resample_step(
                        current,
                        velocity,
                        sigmas[index],
                        sigmas[index + 1],
                        generator=generator,
                    )
        final_input = current.detach()
        final_timestep = timesteps[target_index].expand(final_input.shape[0])
        sigma = (
            sigmas[target_index]
            if sampler_mode == "consistency_resample"
            else flow_sigma(final_timestep, final_input.ndim)
        )
        # Euler's ``flow_sigma`` is already batched, while consistency
        # sampling supplies one scalar scheduler sigma per trajectory state.
        # Normalize both forms to [batch, 1, ...] before x0 conversion.
        sigma_shape = (final_input.shape[0], *([1] * (final_input.ndim - 1)))
        if sigma.numel() == 1:
            sigma = sigma.reshape(1, *([1] * (final_input.ndim - 1))).expand(
                *sigma_shape
            )
        elif sigma.numel() == final_input.shape[0]:
            sigma = sigma.reshape(*sigma_shape)
        else:
            raise RuntimeError(
                "terminal sigma must be scalar or have one value per sample"
            )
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
        current = initial_latents
        set_scheduler_timesteps(self.pipeline.scheduler, int(timesteps.numel()), self.device)
        sampler_mode = str(
            getattr(self.config.sample, "trajectory_sampler", "euler")
        )
        if sampler_mode not in {"euler", "consistency_resample"}:
            raise ValueError(f"unsupported trajectory sampler: {sampler_mode}")
        sigmas = None
        if sampler_mode == "consistency_resample":
            if not hasattr(self.pipeline.scheduler, "sigmas"):
                raise RuntimeError("consistency_resample requires scheduler sigmas")
            sigmas = self.pipeline.scheduler.sigmas[: timesteps.numel() + 1].to(
                device=current.device, dtype=torch.float32
            )
        with torch.no_grad():
            for index, timestep in enumerate(timesteps):
                batch_timestep = timestep.expand(current.shape[0])
                velocity = self.forward(
                    "default",
                    current.to(self.dtype),
                    batch_timestep,
                    requires_grad=False,
                    **model_kwargs,
                )
                if sampler_mode == "euler":
                    current = self.pipeline.scheduler.step(
                        velocity, timestep, current, return_dict=False
                    )[0].to(current.dtype)
                elif index + 1 < timesteps.numel():
                    from rise_dmd.pipeline.scheduler import consistency_resample_step

                    current, _x0 = consistency_resample_step(
                        current,
                        velocity,
                        sigmas[index],
                        sigmas[index + 1],
                        generator=generator,
                    )
                else:
                    current = (
                        current.float()
                        - sigmas[index] * velocity.float()
                    ).to(current.dtype)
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
        """Run the exact inference scheduler and cache each model-input state.

        ``timesteps`` already contains the scheduler's shift. Both those actual
        values and the states seen by the model are cached verbatim. The
        consistency sampler re-noises only with the scheduler's next actual
        sigma and never re-applies the shift.
        """
        from rise_dmd.pipeline.scheduler import set_scheduler_timesteps

        if timesteps.ndim != 1 or timesteps.numel() == 0:
            raise ValueError("timesteps must be a non-empty 1D tensor")
        set_scheduler_timesteps(
            self.pipeline.scheduler, int(timesteps.numel()), self.device
        )
        actual_timesteps = self.pipeline.scheduler.timesteps
        if not torch.equal(actual_timesteps.float(), timesteps.float()):
            raise RuntimeError("scheduler timestep grid changed while collecting rollout")
        current = initial_latents
        sampler_mode = str(
            getattr(self.config.sample, "trajectory_sampler", "euler")
        )
        if sampler_mode not in {"euler", "consistency_resample"}:
            raise ValueError(f"unsupported trajectory sampler: {sampler_mode}")
        sigmas = None
        if sampler_mode == "consistency_resample":
            if not hasattr(self.pipeline.scheduler, "sigmas"):
                raise RuntimeError(
                    "consistency_resample requires scheduler sigmas"
                )
            sigmas = self.pipeline.scheduler.sigmas[
                : actual_timesteps.numel() + 1
            ].to(device=current.device, dtype=torch.float32)
        states = []
        with torch.no_grad():
            for index, timestep in enumerate(actual_timesteps):
                states.append(current.detach())
                batch_timestep = timestep.expand(current.shape[0])
                velocity = self.forward(
                    "default",
                    current.to(self.dtype),
                    batch_timestep,
                    requires_grad=False,
                    **model_kwargs,
                )
                if sampler_mode == "euler":
                    current = self.pipeline.scheduler.step(
                        velocity, timestep, current, return_dict=False
                    )[0].to(current.dtype)
                elif index + 1 < actual_timesteps.numel():
                    from rise_dmd.pipeline.scheduler import consistency_resample_step

                    current, _x0 = consistency_resample_step(
                        current,
                        velocity,
                        sigmas[index],
                        sigmas[index + 1],
                        generator=generator,
                    )
                else:
                    current = (
                        current.float()
                        - sigmas[index] * velocity.float()
                    ).to(current.dtype)
        return current.detach(), torch.stack(states, dim=1).detach()
