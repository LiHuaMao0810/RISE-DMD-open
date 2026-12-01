import os
try:
    import torch
except ImportError:  # The isolated Paddle worker does not need PyTorch.
    torch = None
import numpy as np
from typing import List, Union, Optional
from PIL import Image


def _patch_numpy_sctypes():
    """Patch np.sctypes for NumPy 2.0+ compatibility with imgaug."""
    import numpy as _np
    if not hasattr(_np, "sctypes"):
        _np.sctypes = {
            "int": [_np.int8, _np.int16, _np.int32, _np.int64],
            "uint": [_np.uint8, _np.uint16, _np.uint32, _np.uint64],
            "float": [_np.float16, _np.float32, _np.float64],
            "complex": [_np.complex64, _np.complex128],
            "others": [bool, object, bytes, str, _np.void],
        }


def _torch_device_to_paddle(device) -> str:
    """Convert PyTorch device specification to PaddleOCR device string.

    Examples:
        "cuda"      -> "gpu"
        "cuda:0"    -> "gpu:0"
        "cuda:2"    -> "gpu:2"
        "cpu"       -> "cpu"
        torch.device("cuda", 1) -> "gpu:1"
    """
    if torch is not None and isinstance(device, torch.device):
        device_type = device.type
        device_index = device.index
    else:
        device_str = str(device)
        if ":" in device_str:
            device_type, idx = device_str.split(":")
            device_index = int(idx)
        else:
            device_type = device_str
            device_index = None

    if device_type == "cuda":
        return f"gpu:{device_index}" if device_index is not None else "gpu"
    return "cpu"


def _no_grad():
    return torch.no_grad() if torch is not None else (lambda function: function)


class OcrScorer:
    """OCR reward calculator that runs PaddleOCR on the same GPU as other reward models."""

    def __init__(self, device="cpu", **kwargs):
        """
        OCR reward calculator
        :param device: Device to run PaddleOCR on (e.g. "cuda:0", "cpu")
        """
        self.device = os.environ.get("RISE_OCR_DEVICE", device)
        self._ocr_instance = None
        self._worker = None

    def _get_ocr(self):
        """Lazily initialize PaddleOCR on first use."""
        if self._ocr_instance is not None:
            return self._ocr_instance

        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        # Hugging Face is not reachable on the training cluster without a
        # proxy. ModelScope is PaddleX's supported domestic mirror and avoids
        # a long failed connection before every rank falls back to it.
        os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "modelscope")
        _patch_numpy_sctypes()

        from paddleocr import PaddleOCR

        paddle_device = _torch_device_to_paddle(self.device)
        # PaddleOCR can silently fall back to CPU when the installed Paddle
        # build has no CUDA support. Detect that case before construction so
        # the CPU-safe oneDNN setting is applied and reward scoring remains
        # valid instead of returning empty text after inference errors.
        if paddle_device.startswith("gpu"):
            paddle_cuda_available = None
            try:
                import paddle

                paddle_cuda_available = bool(paddle.is_compiled_with_cuda())
                if paddle_cuda_available:
                    try:
                        paddle_cuda_available = (
                            paddle.device.cuda.device_count() > 0
                        )
                    except Exception:
                        pass
            except Exception:
                # Keep the requested GPU path if Paddle itself cannot be
                # inspected; PaddleOCR will report any runtime device error.
                pass
            if paddle_cuda_available is False:
                if os.environ.get("RISE_STRICT_SCORING") == "1":
                    raise RuntimeError("requested PaddleOCR GPU is unavailable")
                paddle_device = "cpu"
        ocr_kwargs = dict(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            lang="en",
            device=paddle_device,
        )
        for key, variable in (
            ("text_detection_model_dir", "RISE_OCR_DETECTION_MODEL_DIR"),
            ("text_recognition_model_dir", "RISE_OCR_RECOGNITION_MODEL_DIR"),
            ("text_detection_model_name", "RISE_OCR_DETECTION_MODEL_NAME"),
            ("text_recognition_model_name", "RISE_OCR_RECOGNITION_MODEL_NAME"),
        ):
            if os.environ.get(variable):
                ocr_kwargs[key] = os.environ[variable]
        # PaddlePaddle 3.x's CPU oneDNN/PIR path is incompatible with the
        # PP-OCRv6 models on some cluster images.  Keep GPU acceleration
        # unchanged, but use the portable dynamic engine on CPU.
        if paddle_device == "cpu":
            ocr_kwargs["enable_mkldnn"] = False
        self._ocr_instance = PaddleOCR(**ocr_kwargs)
        return self._ocr_instance

    def _ocr_single_image(self, img_array) -> str:
        """Run OCR on a single image and return recognized text."""
        ocr = self._get_ocr()
        try:
            results = ocr.predict(img_array)
            if results:
                result = results[0]
                rec_texts = result.get("rec_texts", [])
                rec_scores = result.get("rec_scores", [])
                return "".join(
                    text for text, score in zip(rec_texts, rec_scores) if score > 0
                )
            return ""
        except Exception as error:
            if os.environ.get("RISE_STRICT_SCORING") == "1":
                raise RuntimeError("OCR inference failed; not a valid zero score") from error
            print(f"OCR processing failed: {error}")
            return ""

    @_no_grad()
    def __call__(self, images: Union[List[Image.Image], List[np.ndarray]], prompts: List[str]) -> List[float]:
        """
        Calculate OCR reward
        :param images: List of input images (PIL or numpy format)
        :param prompts: Corresponding target text list
        :return: List of reward scores
        """
        if os.environ.get("RISE_OCR_WORKER_PYTHON"):
            if self._worker is None:
                from rise_dmd.rewards.ocr_worker import OcrWorkerClient
                self._worker = OcrWorkerClient(self.device)
            return self._worker(images, prompts)
        from Levenshtein import distance
        prompts_extracted = [prompt.split('"')[1] for prompt in prompts]

        assert len(images) == len(prompts_extracted), "Images and prompts must have the same length"

        img_arrays = []
        for img in images:
            if isinstance(img, Image.Image):
                img_arrays.append(np.array(img))
            else:
                img_arrays.append(img)

        recognized_texts = [self._ocr_single_image(img) for img in img_arrays]

        rewards = []
        for recognized_text, prompt in zip(recognized_texts, prompts_extracted):
            recognized_text = recognized_text.replace(" ", "").lower()
            prompt_clean = prompt.replace(" ", "").lower()

            if prompt_clean in recognized_text:
                dist = 0
            else:
                dist = distance(recognized_text, prompt_clean)

            if dist > len(prompt_clean):
                dist = len(prompt_clean)

            reward = 1 - dist / len(prompt_clean) if len(prompt_clean) > 0 else 0.0
            rewards.append(reward)

        audit_dir = os.environ.get("RISE_SCORING_AUDIT_DIR")
        if audit_dir:
            import hashlib
            import json
            from pathlib import Path
            root = Path(audit_dir)
            root.mkdir(parents=True, exist_ok=True)
            with (root / "ocr.raw.jsonl").open("a", encoding="utf-8") as stream:
                for image, full_prompt, target, recognized, reward in zip(
                    img_arrays, prompts, prompts_extracted, recognized_texts, rewards
                ):
                    stream.write(json.dumps({
                        "prompt": full_prompt, "target": target,
                        "recognized_text": recognized, "score": reward,
                        "device": str(self.device),
                        "image_pixels_sha256": hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest(),
                    }, ensure_ascii=False) + "\n")
        return rewards


if __name__ == "__main__":
    example_image_path = "test_cases/hello world.jpg"
    example_image = Image.open(example_image_path)
    example_prompt = 'New York Skyline with "Hello World" written with fireworks on the sky'
    scorer = OcrScorer(device="cuda")

    reward = scorer([example_image], [example_prompt])
    print(f"OCR Reward: {reward}")
