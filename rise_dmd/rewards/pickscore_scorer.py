import os

from transformers import AutoProcessor, AutoModel
from PIL import Image
import torch
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as F

from rise_dmd.rewards.reward_ckpt_path import get_reward_cache_dir

PICKSCORE_PROCESSOR_REPO = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
PICKSCORE_MODEL_REPO = "yuvalkirstain/PickScore_v1"


class PickScoreScorer(torch.nn.Module):
    def __init__(self, device="cuda", dtype=torch.float32):
        super().__init__()
        cache_dir = get_reward_cache_dir()
        self.device = device
        self.dtype = dtype
        processor_repo = os.environ.get("RISE_PICKSCORE_PROCESSOR", PICKSCORE_PROCESSOR_REPO)
        model_repo = os.environ.get("RISE_PICKSCORE_MODEL", PICKSCORE_MODEL_REPO)
        self.processor = AutoProcessor.from_pretrained(processor_repo, cache_dir=cache_dir)
        self.model = AutoModel.from_pretrained(model_repo, cache_dir=cache_dir).eval().to(device)
        self.model = self.model.to(dtype=dtype)
        self.model.requires_grad_(False)

    def _tensor_image_inputs(self, images):
        """Differentiable equivalent of the PickScore CLIP image processor."""
        pixels = images.to(device=self.device, dtype=self.dtype)
        if not torch.is_floating_point(images):
            pixels = pixels / 255.0
        processor = self.processor.image_processor
        if getattr(processor, "do_resize", True):
            size = processor.size
            if isinstance(size, dict):
                size = size.get("shortest_edge", size.get("height"))
            pixels = F.resize(
                pixels,
                size,
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
        if getattr(processor, "do_center_crop", True):
            crop_size = processor.crop_size
            if isinstance(crop_size, dict):
                crop_size = (
                    crop_size["height"], crop_size["width"]
                )
            pixels = F.center_crop(pixels, crop_size)
        if getattr(processor, "do_normalize", True):
            pixels = F.normalize(
                pixels,
                mean=processor.image_mean,
                std=processor.image_std,
            )
        return {"pixel_values": pixels}

    def __call__(self, prompt, images):
        """Score PIL images or image tensors, retaining tensor gradients."""
        if isinstance(images, torch.Tensor):
            image_inputs = self._tensor_image_inputs(images)
        else:
            image_inputs = self.processor(
                images=images,
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            )
            image_inputs = {
                key: value.to(device=self.device)
                for key, value in image_inputs.items()
            }
        # Preprocess text
        text_inputs = self.processor(
            text=prompt,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        text_inputs = {k: v.to(device=self.device) for k, v in text_inputs.items()}

        # Get embeddings
        image_embs = self.model.get_image_features(**image_inputs)
        if not isinstance(image_embs, torch.Tensor):
            image_embs = image_embs.pooler_output
        image_embs = image_embs / image_embs.norm(p=2, dim=-1, keepdim=True)

        with torch.no_grad():
            text_embs = self.model.get_text_features(**text_inputs)
        if not isinstance(text_embs, torch.Tensor):
            text_embs = text_embs.pooler_output
        text_embs = text_embs / text_embs.norm(p=2, dim=-1, keepdim=True)

        # Calculate scores
        logit_scale = self.model.logit_scale.exp()
        scores = logit_scale * (text_embs @ image_embs.T)
        scores = scores.diag()
        # DiffusionNFT normalizes PickScore to the same approximate [0, 1]
        # range used by the other components before multi-reward summation.
        return scores / 26


# Usage example
def main():
    scorer = PickScoreScorer(device="cuda", dtype=torch.float32)
    images = [
        "test_cases/nasa.jpg",
    ]
    pil_images = [Image.open(img) for img in images]
    prompts = [
        'An astronaut’s glove floating in zero-g with "NASA 2049" on the wrist',
    ]
    print(scorer(prompts, pil_images))


if __name__ == "__main__":
    main()
