# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared sampling, EMA decay schedule, and mixed-precision helpers."""

from __future__ import annotations

import contextlib

import torch


def sample_sigmas(batch_size, method, device, sigma_min=0.02, sigma_max=0.98, **kwargs):
    """Sample continuous flow sigmas in float32, clamped to ``[sigma_min, sigma_max]``."""
    if method == "uniform_capped":
        upper_bound = kwargs.get("upper_bound")
        if upper_bound is None:
            raise ValueError(
                "method='uniform_capped' requires 'upper_bound' kwarg "
                "(scalar or tensor of shape (batch_size,))"
            )
        upper_bound = torch.as_tensor(upper_bound, device=device, dtype=torch.float32)
        sigmas = torch.rand(batch_size, device=device, dtype=torch.float32) * upper_bound
    elif method == "logit_normal":
        u = torch.normal(
            mean=kwargs.get("logit_mean", 0.0),
            std=kwargs.get("logit_std", 1.0),
            size=(batch_size,),
            device=device,
            dtype=torch.float32,
        )
        sigmas = torch.nn.functional.sigmoid(u)
    else:  # uniform
        sigmas = torch.rand(batch_size, device=device, dtype=torch.float32)
    return sigmas.clamp(sigma_min, sigma_max)


def return_decay(step, decay_type):
    """Calculate the DiffusionNFT old-policy EMA decay for ``step`` and ``decay_type``."""
    if decay_type == 0:
        flat, uprate, uphold = 0, 0.0, 0.0
    elif decay_type == 1:
        flat, uprate, uphold = 0, 0.001, 0.5
    elif decay_type == 2:
        flat, uprate, uphold = 75, 0.0075, 0.999
    else:
        raise ValueError(f"unsupported decay_type: {decay_type}")

    if step < flat:
        return 0.0
    return min((step - flat) * uprate, uphold)


def get_mixed_precision_dtype(mp_setting):
    """Map mixed-precision config string to torch dtype."""
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(mp_setting)


def create_autocast_context(accelerator):
    """Return an autocast context appropriate for DDP/single-GPU or FSDP."""
    from accelerate.utils import DistributedType

    if accelerator is None:
        return contextlib.nullcontext()
    if accelerator.distributed_type == DistributedType.FSDP:
        return contextlib.nullcontext()
    return accelerator.autocast()
