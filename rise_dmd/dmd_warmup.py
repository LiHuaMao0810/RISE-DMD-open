"""Clean DMD: DMD2 core with a complete generator + fake-score step."""

from __future__ import annotations

from rise_dmd.backbone import BaseTrainer
from rise_dmd.losses import dmd_loss, should_update_student
from rise_dmd.utils.common import create_autocast_context


class DMDWarmupTrainer(BaseTrainer):
    def step(self, groups, global_step):
        timer = None
        if getattr(self, "benchmark_phase_timing", False):
            from rise_dmd.utils.benchmark import BenchmarkPhases
            timer = BenchmarkPhases(self.device, accumulate=True)
            self.benchmark_phase_timer = timer
        group_count = len(groups)
        loss_scale = 1.0 / group_count
        update_student = should_update_student(
            global_step + 1, self.config.train.student_update_ratio
        )
        self._zero_grad()
        records = []
        for index, (prompts, _metadata) in enumerate(groups):
            if timer is not None:
                timer.mark("prompt_encoding_and_prepare")
            sync = index + 1 == group_count
            batch_size, model_kwargs, timesteps, target_index, initial = self._prepare_group(
                prompts
            )
            del batch_size
            if timer is not None:
                timer.mark("student_rollout")
            with create_autocast_context(self.accelerator):
                rollout = self.student_rollout(
                    initial, timesteps, model_kwargs, target_index
                )
                if timer is not None:
                    timer.mark("student_dmd_loss_and_backward")
                targets = (
                    self.dmd_targets(rollout.x0, model_kwargs)
                    if update_student else None
                )
            generation_loss = None
            dmd_info = {}
            if update_student:
                with self._sync_context(sync), create_autocast_context(self.accelerator):
                    student_x0 = self.student_x0_forward(rollout, model_kwargs)
                    generation_loss, dmd_info = dmd_loss(
                        student_x0=student_x0,
                        xt=targets.xt,
                        sigma=targets.sigma_expanded,
                        teacher_prediction=targets.teacher_prediction,
                        fake_prediction=targets.fake_prediction,
                        norm_clip_min=self.config.dmd.norm_clip_min,
                    )
                    self.accelerator.backward(generation_loss * loss_scale)
            if timer is not None:
                timer.mark("fake_fit_and_backward")
            fake = self.fake_score_update(
                rollout.x0, model_kwargs, loss_scale=loss_scale, sync=sync
            )
            records.append({
                "generator_loss": (
                    None if generation_loss is None else generation_loss.detach()
                ),
                "fake_score_loss": fake["loss"].detach(),
                "student_updated": float(update_student),
                **dmd_info,
            })
        if timer is not None:
            timer.mark("optimizer_updates_and_ema")
        student_grad_norm = (
            self._clip_and_step("student", self.student_params)
            if update_student else 0.0
        )
        fake_grad_norm = self._clip_and_step("fake_score", self.fake_params)
        if update_student:
            self._update_student_ema(global_step)
        if timer is not None:
            timer.finish()
        metrics = self._mean_scalars(records)
        metrics["student_grad_norm"] = student_grad_norm
        metrics["fake_score_grad_norm"] = fake_grad_norm
        metrics["adam_beta1_student"] = self._live_adam_beta1("student")
        metrics["adam_beta1_fake_score"] = self._live_adam_beta1("fake_score")
        metrics["student_updates"] = float(update_student)
        metrics["fake_score_updates"] = 1.0
        metrics["student_backwards"] = float(group_count if update_student else 0)
        metrics["fake_score_backwards"] = float(group_count)
        metrics["rollout_groups"] = float(group_count)
        return metrics
