"""Architecture boundaries for SD3.5 Medium and Sana 1.6B."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from rise_dmd.pipeline.scheduler import (
    configure_sana_scheduler,
    configure_sd35_scheduler,
)


SD3_LORA_TARGET_MODULES = [
    "attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.to_add_out",
    "attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v",
]
SD3_LORA_FF_MODULES = [
    "ff.net.0.proj", "ff.net.2", "ff_context.net.0.proj", "ff_context.net.2",
]


class SD35ModelAdapter:
    """Thin architecture adapter; sampling stays in the native pipeline."""

    def __init__(self, config):
        self.config = config
        self.pipeline = None

    def get_model_type(self) -> str:
        return "sd3"

    def load_pipeline(self, pretrained_path: str, **kwargs):
        from diffusers import StableDiffusion3Pipeline

        pipeline = StableDiffusion3Pipeline.from_pretrained(pretrained_path, **kwargs)
        configure_sd35_scheduler(
            pipeline, shift=float(getattr(self.config, "scheduler_shift", 3.0))
        )
        self.pipeline = pipeline
        return pipeline

    def get_text_encoders(self, pipeline) -> List:
        return [pipeline.text_encoder, pipeline.text_encoder_2, pipeline.text_encoder_3]

    def get_tokenizers(self, pipeline) -> List:
        return [pipeline.tokenizer, pipeline.tokenizer_2, pipeline.tokenizer_3]

    def freeze_non_trainable(self, pipeline):
        for model in (
            pipeline.vae, pipeline.text_encoder, pipeline.text_encoder_2,
            pipeline.text_encoder_3,
        ):
            model.requires_grad_(False)

    def compute_text_embeddings(
        self, prompts, text_encoders, tokenizers, max_sequence_length, device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del text_encoders, tokenizers
        with torch.no_grad():
            prompt_embeds, _, pooled_prompt_embeds, _ = self.pipeline.encode_prompt(
                prompt=prompts, prompt_2=prompts, prompt_3=prompts,
                device=device, do_classifier_free_guidance=False,
                max_sequence_length=max_sequence_length,
            )
        return prompt_embeds, pooled_prompt_embeds

    def compute_negative_embeddings(self, text_encoders, tokenizers, batch_size, device):
        prompt_embeds, pooled = self.compute_text_embeddings(
            [""] * batch_size, text_encoders, tokenizers,
            self.get_max_sequence_length(), device,
        )
        return {"prompt_embeds": prompt_embeds, "auxiliary_text_embeds": pooled}

    def get_max_sequence_length(self) -> int:
        return int(getattr(self.config, "max_sequence_length", 256))

    def get_lora_target_modules(self, include_ff=False) -> List[str]:
        modules = list(SD3_LORA_TARGET_MODULES)
        if include_ff:
            modules.extend(SD3_LORA_FF_MODULES)
        return modules

    def get_fsdp_wrap_cls_names(self) -> List[str]:
        return ["JointTransformerBlock"]

    def get_latent_dtype(self, model_dtype: torch.dtype) -> torch.dtype:
        return model_dtype

    def get_vae_dtype(self, model_dtype: torch.dtype) -> torch.dtype:
        return model_dtype

    def prepare_forward_kwargs(
        self, prompt_embeds: torch.Tensor, auxiliary_text_embeds: torch.Tensor,
        img_ids: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        del img_ids
        return {
            "encoder_hidden_states": prompt_embeds,
            "pooled_projections": auxiliary_text_embeds,
        }

    def model_forward(self, model, hidden_states, timestep, **model_kwargs):
        return model(
            hidden_states=hidden_states, timestep=timestep, **model_kwargs,
            return_dict=False,
        )[0]

    def model_forward_cfg_batched(
        self, model, xt, timestep, cond_kwargs, uncond_kwargs, **extra_kwargs
    ):
        del extra_kwargs
        batch_size = xt.shape[0]
        merged = {}
        for key, conditional in cond_kwargs.items():
            unconditional = uncond_kwargs.get(key)
            merged[key] = (
                torch.cat([unconditional[:batch_size], conditional], dim=0)
                if torch.is_tensor(conditional) and unconditional is not None
                else conditional
            )
        prediction = self.model_forward(
            model, torch.cat([xt, xt], dim=0),
            torch.cat([timestep, timestep], dim=0), **merged,
        )
        return prediction.chunk(2, dim=0)

    def decode_latents(
        self, latents, vae, image_processor=None, output_type="pt", latent_ids=None
    ):
        del latent_ids
        scaled = (
            latents / vae.config.scaling_factor
            + getattr(vae.config, "shift_factor", 0.0)
        ).to(dtype=vae.dtype)
        decoded = vae.decode(scaled, return_dict=False)[0]
        if image_processor is not None:
            return image_processor.postprocess(decoded, output_type=output_type)
        return (decoded / 2 + 0.5).clamp(0, 1).float()

    def encode_images(self, images: torch.Tensor, vae) -> torch.Tensor:
        latent = vae.encode(images.to(dtype=vae.dtype)).latent_dist.sample()
        return (
            latent - getattr(vae.config, "shift_factor", 0.0)
        ) * vae.config.scaling_factor


SANA_LORA_TARGET_MODULES = ["to_q", "to_k", "to_v"]


class SanaModelAdapter:
    """Sana 1.6B Diffusers boundary with official prompt conditioning."""

    def __init__(self, config):
        self.config = config
        self.pipeline = None

    def get_model_type(self) -> str:
        return "sana"

    def load_pipeline(self, pretrained_path: str, **kwargs):
        from diffusers import SanaPipeline

        kwargs.setdefault("variant", "bf16")
        pipeline = SanaPipeline.from_pretrained(pretrained_path, **kwargs)
        configure_sana_scheduler(
            pipeline, shift=float(getattr(self.config, "scheduler_shift", 3.0))
        )
        self.pipeline = pipeline
        return pipeline

    def get_text_encoders(self, pipeline) -> List:
        return [pipeline.text_encoder]

    def get_tokenizers(self, pipeline) -> List:
        return [pipeline.tokenizer]

    def freeze_non_trainable(self, pipeline):
        pipeline.vae.requires_grad_(False)
        pipeline.text_encoder.requires_grad_(False)

    def _complex_instruction(self):
        if self.config.prompt_encoding == "native":
            return None
        if self.config.prompt_encoding != "sana_complex_instruction":
            raise ValueError(
                f"unsupported Sana prompt encoding: {self.config.prompt_encoding}"
            )
        import inspect

        parameter = inspect.signature(self.pipeline.__call__).parameters.get(
            "complex_human_instruction"
        )
        instruction = None if parameter is None else parameter.default
        if not isinstance(instruction, list) or not instruction:
            raise RuntimeError(
                "installed SanaPipeline has no official complex prompt instruction"
            )
        return instruction

    def compute_text_embeddings(
        self, prompts, text_encoders, tokenizers, max_sequence_length, device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del text_encoders, tokenizers
        with torch.no_grad():
            prompt_embeds, prompt_mask, _, _ = self.pipeline.encode_prompt(
                prompt=prompts,
                do_classifier_free_guidance=False,
                device=device,
                clean_caption=False,
                max_sequence_length=max_sequence_length,
                complex_human_instruction=self._complex_instruction(),
            )
        return prompt_embeds, prompt_mask

    def compute_negative_embeddings(
        self, text_encoders, tokenizers, batch_size, device
    ):
        del text_encoders, tokenizers
        with torch.no_grad():
            prompt_embeds, prompt_mask, _, _ = self.pipeline.encode_prompt(
                prompt=[""] * batch_size,
                do_classifier_free_guidance=False,
                device=device,
                clean_caption=False,
                max_sequence_length=self.get_max_sequence_length(),
                complex_human_instruction=None,
            )
        return {
            "prompt_embeds": prompt_embeds,
            "auxiliary_text_embeds": prompt_mask,
        }

    def get_max_sequence_length(self) -> int:
        return int(getattr(self.config, "max_sequence_length", 300))

    def get_lora_target_modules(self, include_ff=False) -> List[str]:
        if include_ff:
            raise ValueError("Sana controlled runs support attention q/k/v LoRA only")
        return list(SANA_LORA_TARGET_MODULES)

    def get_fsdp_wrap_cls_names(self) -> List[str]:
        return ["SanaTransformerBlock"]

    def get_latent_dtype(self, model_dtype: torch.dtype) -> torch.dtype:
        del model_dtype
        return torch.float32

    def get_vae_dtype(self, model_dtype: torch.dtype) -> torch.dtype:
        del model_dtype
        return torch.float32

    def prepare_forward_kwargs(
        self, prompt_embeds: torch.Tensor, auxiliary_text_embeds: torch.Tensor,
        img_ids: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        del img_ids
        return {
            "encoder_hidden_states": prompt_embeds,
            "encoder_attention_mask": auxiliary_text_embeds,
        }

    def model_forward(self, model, hidden_states, timestep, **model_kwargs):
        timestep_scale = float(getattr(model.config, "timestep_scale", 1.0))
        output = model(
            hidden_states=hidden_states,
            timestep=timestep * timestep_scale,
            **model_kwargs,
            return_dict=False,
        )[0]
        in_channels = int(model.config.in_channels)
        if output.shape[1] == 2 * in_channels:
            output = output[:, :in_channels]
        if output.shape[1] != in_channels:
            raise RuntimeError(
                f"Sana output channels {output.shape[1]} do not match {in_channels}"
            )
        return output

    def model_forward_cfg_batched(
        self, model, xt, timestep, cond_kwargs, uncond_kwargs, **extra_kwargs
    ):
        del extra_kwargs
        batch_size = xt.shape[0]
        merged = {}
        for key, conditional in cond_kwargs.items():
            unconditional = uncond_kwargs.get(key)
            merged[key] = (
                torch.cat([unconditional[:batch_size], conditional], dim=0)
                if torch.is_tensor(conditional) and unconditional is not None
                else conditional
            )
        prediction = self.model_forward(
            model,
            torch.cat([xt, xt], dim=0),
            torch.cat([timestep, timestep], dim=0),
            **merged,
        )
        return prediction.chunk(2, dim=0)

    def decode_latents(
        self, latents, vae, image_processor=None, output_type="pt", latent_ids=None
    ):
        del latent_ids
        scaled = (latents / vae.config.scaling_factor).to(dtype=vae.dtype)
        decoded = vae.decode(scaled, return_dict=False)[0]
        if image_processor is not None:
            return image_processor.postprocess(decoded, output_type=output_type)
        return (decoded / 2 + 0.5).clamp(0, 1).float()

    def encode_images(self, images: torch.Tensor, vae) -> torch.Tensor:
        latent = vae.encode(images.to(dtype=vae.dtype), return_dict=True).latent
        return latent * vae.config.scaling_factor


def create_model_adapter(base_model: str, config=None):
    if base_model in {"sd3", "sd35_medium"}:
        return SD35ModelAdapter(config)
    if base_model == "sana_1600m":
        return SanaModelAdapter(config)
    raise ValueError(f"unsupported base model: {base_model}")
