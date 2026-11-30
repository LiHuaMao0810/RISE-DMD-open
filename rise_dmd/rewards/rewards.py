from PIL import Image
import io
import math
import numpy as np
import torch
from collections import defaultdict


def jpeg_incompressibility():
    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC
        images = [Image.fromarray(image) for image in images]
        buffers = [io.BytesIO() for _ in images]
        for image, buffer in zip(images, buffers):
            image.save(buffer, format="JPEG", quality=95)
        sizes = [buffer.tell() / 1000 for buffer in buffers]
        return np.array(sizes), {}

    return _fn


def jpeg_compressibility():
    jpeg_fn = jpeg_incompressibility()

    def _fn(images, prompts, metadata):
        rew, meta = jpeg_fn(images, prompts, metadata)
        return -rew / 500, meta

    return _fn


def aesthetic_score(device):
    from rise_dmd.rewards.aesthetic_scorer import AestheticScorer

    scorer = AestheticScorer(dtype=torch.float32, device=device)

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8)
        else:
            images = images.transpose(0, 3, 1, 2)  # NHWC -> NCHW
            images = torch.tensor(images, dtype=torch.uint8)
        scores = scorer(images)
        return scores, {}

    _fn._scorer = scorer
    return _fn


def clip_score(device):
    from rise_dmd.rewards.clip_scorer import ClipScorer

    scorer = ClipScorer(device=device)

    def _fn(images, prompts, metadata):
        if not isinstance(images, torch.Tensor):
            images = images.transpose(0, 3, 1, 2)  # NHWC -> NCHW
            images = torch.tensor(images, dtype=torch.uint8) / 255.0
        scores = scorer(images, prompts)
        return scores, {}

    _fn._scorer = scorer
    return _fn


def hpsv2_score(device):
    from rise_dmd.rewards.hpsv2_scorer import HPSv2Scorer

    scorer = HPSv2Scorer(dtype=torch.float32, device=device)

    def _fn(images, prompts, metadata):
        if not isinstance(images, torch.Tensor):
            images = images.transpose(0, 3, 1, 2)  # NHWC -> NCHW
            images = torch.tensor(images, dtype=torch.uint8) / 255.0
        scores = scorer(images, prompts)
        return scores, {}

    _fn._scorer = scorer
    return _fn


def hpsv3_score(device):
    from rise_dmd.rewards.hpsv3_scorer import HPSv3Scorer

    scorer = HPSv3Scorer(dtype=torch.float32, device=device)

    def _fn(images, prompts, metadata):
        if not isinstance(images, torch.Tensor):
            images = images.transpose(0, 3, 1, 2)  # NHWC -> NCHW
            images = torch.tensor(images, dtype=torch.float32) / 255.0
        scores = scorer(images, prompts)
        return scores, {}

    _fn._scorer = scorer
    return _fn


def pickscore_score(device):
    from rise_dmd.rewards.pickscore_scorer import PickScoreScorer

    scorer = PickScoreScorer(dtype=torch.float32, device=device)

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC
            images = [Image.fromarray(image) for image in images]
        scores = scorer(prompts, images)
        return scores, {}

    _fn._scorer = scorer
    return _fn


def imagereward_score(device):
    from rise_dmd.rewards.imagereward_scorer import ImageRewardScorer

    scorer = ImageRewardScorer(dtype=torch.float32, device=device)

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC
            images = [Image.fromarray(image) for image in images]
        prompts = [prompt for prompt in prompts]
        scores = scorer(prompts, images)
        return scores, {}

    return _fn


def geneval_score(device):
    from rise_dmd.rewards.gen_eval import load_geneval

    batch_size = 64
    compute_geneval = load_geneval(device)

    def _fn(images, prompts, metadatas, only_strict):
        del prompts
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC
        images_batched = np.array_split(images, np.ceil(len(images) / batch_size))
        metadatas_batched = np.array_split(metadatas, np.ceil(len(metadatas) / batch_size))
        all_scores = []
        all_rewards = []
        all_strict_rewards = []
        all_group_strict_rewards = []
        all_group_rewards = []
        for image_batch, metadata_batched in zip(images_batched, metadatas_batched):
            pil_images = [Image.fromarray(image) for image in image_batch]

            data = {
                "images": pil_images,
                "metadatas": list(metadata_batched),
                "only_strict": only_strict,
            }
            scores, rewards, strict_rewards, group_rewards, group_strict_rewards = compute_geneval(**data)

            all_scores += scores
            all_rewards += rewards
            all_strict_rewards += strict_rewards
            all_group_strict_rewards.append(group_strict_rewards)
            all_group_rewards.append(group_rewards)
        all_group_strict_rewards_dict = defaultdict(list)
        all_group_rewards_dict = defaultdict(list)
        for current_dict in all_group_strict_rewards:
            for key, value in current_dict.items():
                all_group_strict_rewards_dict[key].extend(value)
        all_group_strict_rewards_dict = dict(all_group_strict_rewards_dict)

        for current_dict in all_group_rewards:
            for key, value in current_dict.items():
                all_group_rewards_dict[key].extend(value)
        all_group_rewards_dict = dict(all_group_rewards_dict)

        return all_scores, all_rewards, all_strict_rewards, all_group_rewards_dict, all_group_strict_rewards_dict

    return _fn


def ocr_score(device):
    from rise_dmd.rewards.ocr import OcrScorer

    scorer = OcrScorer(device=device)

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC
        scores = scorer(images, prompts)
        # change tensor to list
        return scores, {}

    return _fn


def parse_unifiedreward_score(text, *, strict=False, allow_bare_numeric=False):
    import re
    match = re.search(r"Final Score:\s*([0-9]+(?:\.[0-9]+)?)", text or "")
    if match and 1 <= float(match.group(1)) <= 5:
        return float(match.group(1))
    if allow_bare_numeric:
        numeric = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*", text or "")
        if numeric and 1 <= float(numeric.group(1)) <= 5:
            return float(numeric.group(1))
    if strict:
        raise ValueError("UnifiedReward response has no valid Final Score in [1, 5]")
    return 0.0


def unifiedreward_score_sglang(device):
    import asyncio
    import base64
    import os
    from io import BytesIO
    import re
    from openai import AsyncOpenAI

    def pil_image_to_base64(image):
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        encoded_image_text = base64.b64encode(buffered.getvalue()).decode("utf-8")
        base64_qwen = f"data:image;base64,{encoded_image_text}"
        return base64_qwen

    def _extract_scores(text_outputs):
        return [parse_unifiedreward_score(
                    text, strict=os.environ.get("RISE_STRICT_SCORING") == "1",
                    allow_bare_numeric=os.environ.get("RISE_UNIFIED_ALLOW_BARE_NUMERIC") == "1")
                for text in text_outputs]

    model_name = os.environ.get(
        "UNIFIED_REWARD_MODEL", "UnifiedReward-7b-v1.5"
    )

    async def evaluate_image(client, prompt, image):
        # The chat template inserts the image placeholder for image_url below.
        # Adding it to the rubric too would give one image two placeholders.
        question = f"You are given a text caption and a generated image based on that caption. Your task is to evaluate this image based on two key criteria:\n1. Alignment with the Caption: Assess how well this image aligns with the provided caption. Consider the accuracy of depicted objects, their relationships, and attributes as described in the caption.\n2. Overall Image Quality: Examine the visual quality of this image, including clarity, detail preservation, color accuracy, and overall aesthetic appeal.\nBased on the above criteria, assign a score from 1 to 5 after 'Final Score:'.\nYour task is provided as follows:\nText Caption: [{prompt}]"
        images_base64 = pil_image_to_base64(image)
        response = await client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": images_base64},
                        },
                        {
                            "type": "text",
                            "text": question,
                        },
                    ],
                },
            ],
            temperature=0,
        )
        return response.choices[0].message.content

    async def evaluate_batch_image(images, prompts):
        # Each batch owns its event loop via asyncio.run. Do not reuse pooled
        # HTTP transports belonging to a previous, already-closed event loop.
        async with AsyncOpenAI(
            base_url=os.environ.get("UNIFIED_REWARD_BASE_URL", "http://127.0.0.1:17140/v1"),
            api_key=os.environ.get("UNIFIED_REWARD_API_KEY", "flowgrpo"),
        ) as client:
            tasks = [evaluate_image(client, prompt, img) for prompt, img in zip(prompts, images)]
            return await asyncio.gather(*tasks)

    def _fn(images, prompts, metadata):
        # 处理Tensor类型转换
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC

        # 转换为PIL Image并调整尺寸
        images = [Image.fromarray(image).resize((512, 512)) for image in images]

        # 执行异步批量评估
        text_outputs = asyncio.run(evaluate_batch_image(images, prompts))
        if os.environ.get("RISE_SCORING_AUDIT_DIR"):
            import json
            import hashlib
            from pathlib import Path
            audit = Path(os.environ["RISE_SCORING_AUDIT_DIR"])
            audit.mkdir(parents=True, exist_ok=True)
            with (audit / "unifiedreward.raw.jsonl").open("a") as stream:
                for prompt, image, output in zip(prompts, images, text_outputs):
                    stream.write(json.dumps({"prompt": prompt, "text": output,
                        "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                        "model": model_name, "temperature": 0,
                        "allow_bare_numeric": os.environ.get("RISE_UNIFIED_ALLOW_BARE_NUMERIC") == "1"}) + "\n")
        score = _extract_scores(text_outputs)
        score = [sc / 5.0 for sc in score]
        return score, {}

    return _fn


SCORE_FUNCTIONS = {
    "ocr": ocr_score,
    "imagereward": imagereward_score,
    "pickscore": pickscore_score,
    "aesthetic": aesthetic_score,
    "jpeg_compressibility": jpeg_compressibility,
    "unifiedreward": unifiedreward_score_sglang,
    "geneval": geneval_score,
    "clipscore": clip_score,
    "hpsv2": hpsv2_score,
    "hpsv3": hpsv3_score,
}


def weighted_score_sum(score_details, score_dict):
    """Return DiffusionNFT's per-sample weighted reward sum.

    The public implementation calls this value ``avg``, but it is deliberately
    not divided by the number or total weight of reward components.
    """
    total_scores = None
    expected_size = None
    for score_name, weight in score_dict.items():
        if score_name not in score_details:
            raise KeyError(f"missing reward component: {score_name}")
        scores = score_details[score_name]
        if expected_size is None:
            expected_size = len(scores)
        elif len(scores) != expected_size:
            raise ValueError("reward components returned different batch sizes")
        weighted_scores = [float(weight) * score for score in scores]
        if total_scores is None:
            total_scores = weighted_scores
        else:
            total_scores = [
                total + weighted
                for total, weighted in zip(
                    total_scores, weighted_scores, strict=True
                )
            ]
    if total_scores is None:
        raise ValueError("at least one reward component is required")
    return total_scores


class DifferentiableMultiScorer(torch.nn.Module):
    """Equal-interface tensor scorers for direct reward backpropagation.

    Reward-model parameters stay frozen while gradients are retained with
    respect to the generated image tensor.  Component scaling is identical to
    :func:`multi_score`, including PickScore / 26 and CLIPScore / 100.
    """

    SUPPORTED = {"pickscore", "clipscore", "hpsv2"}

    def __init__(self, device, score_dict):
        super().__init__()
        if not score_dict:
            raise ValueError("score_dict must contain at least one reward")
        unknown = set(score_dict).difference(self.SUPPORTED)
        if unknown:
            raise ValueError(
                "unsupported differentiable reward scorers: "
                f"{sorted(unknown)}"
            )
        if any(
            not math.isfinite(float(weight)) or float(weight) <= 0.0
            for weight in score_dict.values()
        ):
            raise ValueError("reward weights must be finite and positive")

        from rise_dmd.rewards.clip_scorer import ClipScorer
        from rise_dmd.rewards.hpsv2_scorer import HPSv2Scorer
        from rise_dmd.rewards.pickscore_scorer import PickScoreScorer

        constructors = {
            "pickscore": lambda: PickScoreScorer(
                device=device, dtype=torch.float32
            ),
            "clipscore": lambda: ClipScorer(device=device),
            "hpsv2": lambda: HPSv2Scorer(
                dtype=torch.float32, device=device
            ),
        }
        self.component_names = tuple(score_dict)
        self.weights = {
            name: float(score_dict[name]) for name in self.component_names
        }
        self.scorers = torch.nn.ModuleDict(
            {name: constructors[name]() for name in self.component_names}
        )
        self.requires_grad_(False)
        self.eval()

    def forward(self, images, prompts):
        details = {}
        total = None
        for name in self.component_names:
            scorer = self.scorers[name]
            if name == "pickscore":
                scores = scorer(prompts, images)
            else:
                scores = scorer(images, prompts)
            scores = scores.float()
            details[name] = scores
            weighted = self.weights[name] * scores
            total = weighted if total is None else total + weighted
        return total, details


def multi_score(device, score_dict):
    if not score_dict:
        raise ValueError("score_dict must contain at least one reward")
    unknown = set(score_dict).difference(SCORE_FUNCTIONS)
    if unknown:
        raise ValueError(f"unknown reward scorers: {sorted(unknown)}")
    if any(
        not math.isfinite(float(weight)) or float(weight) <= 0.0
        for weight in score_dict.values()
    ):
        raise ValueError("reward weights must be finite and positive")
    score_fns = {}
    for score_name, weight in score_dict.items():
        score_fns[score_name] = (
            SCORE_FUNCTIONS[score_name](device)
            if "device" in SCORE_FUNCTIONS[score_name].__code__.co_varnames
            else SCORE_FUNCTIONS[score_name]()
        )

    # only_strict is only for geneval. During training, only the strict reward is needed, and non-strict rewards don't need to be computed, reducing reward calculation time.
    def _fn(images, prompts, metadata, only_strict=True, phase_callback=None):
        score_details = {}

        for score_name, weight in score_dict.items():
            if phase_callback is not None:
                phase_callback("reward_" + score_name)
            if score_name == "geneval":
                scores, rewards, strict_rewards, group_rewards, group_strict_rewards = score_fns[score_name](
                    images, prompts, metadata, only_strict
                )
                score_details["accuracy"] = rewards
                score_details["strict_accuracy"] = strict_rewards
                for key, value in group_strict_rewards.items():
                    score_details[f"{key}_strict_accuracy"] = value
                for key, value in group_rewards.items():
                    score_details[f"{key}_accuracy"] = value
            else:
                scores, rewards = score_fns[score_name](images, prompts, metadata)
            score_details[score_name] = scores
        if phase_callback is not None:
            phase_callback("reward_weighted_sum")
        score_details["avg"] = weighted_score_sum(score_details, score_dict)
        return score_details, {}

    _fn._score_fns = score_fns
    return _fn


def get_scorer_models(reward_fn):
    """Extract nn.Module scorer models from a multi_score reward function.

    Returns a list of (score_name, scorer) tuples for scorers that are
    ``torch.nn.Module`` instances and can be wrapped by ``accelerator.prepare()``.
    """
    score_fns = getattr(reward_fn, '_score_fns', {})
    models = []
    for score_name, fn in score_fns.items():
        scorer = getattr(fn, '_scorer', None)
        if scorer is not None and isinstance(scorer, torch.nn.Module):
            models.append((score_name, scorer))
    return models


def main():
    import torchvision.transforms as transforms

    image_paths = [
        "test_cases/nasa.jpg",
    ]

    transform = transforms.Compose(
        [
            transforms.ToTensor(),  # Convert to tensor
        ]
    )

    images = torch.stack([transform(Image.open(image_path).convert("RGB")) for image_path in image_paths])
    prompts = [
        'A astronaut’s glove floating in zero-g with "NASA 2049" on the wrist',
    ]
    metadata = {}  # Example metadata
    score_dict = {"unifiedreward": 1.0}
    # Initialize the multi_score function with a device and score_dict
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scoring_fn = multi_score(device, score_dict)
    # Get the scores
    scores, _ = scoring_fn(images, prompts, metadata)
    # Print the scores
    print("Scores:", scores)


if __name__ == "__main__":
    main()
