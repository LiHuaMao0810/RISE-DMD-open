"""Opt-in fixed previews with no training RNG, sampler or model-state drift."""
from contextlib import contextmanager
import copy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch


@contextmanager
def preserve_preview_runtime(method):
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.random.get_rng_state().clone()
    device = torch.device(method.device)
    cuda_rng = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    scheduler = method.pipeline.scheduler
    scheduler_state = copy.deepcopy(scheduler.__dict__)
    model = method._unwrapped()
    active = copy.copy(getattr(model, "active_adapters", None))
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    modes = [(module, module.training) for module in method.transformer.modules()]
    try:
        yield
    finally:
        scheduler.__dict__.clear()
        scheduler.__dict__.update(scheduler_state)
        if active is not None:
            model.set_adapter(active[0] if len(active) == 1 else active)
        for parameter, requires_grad in flags:
            parameter.requires_grad_(requires_grad)
        for module, training in modes:
            module.training = training
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.random.set_rng_state(torch_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)


def fixed_preview(method, accelerator, config, run_dir, global_step):
    entries = json.loads(Path(config.sample.fixed_preview_manifest).read_text())
    if len(entries) != accelerator.num_processes:
        raise ValueError("fixed preview manifest must have exactly one entry per rank")
    for entry in entries:
        if not isinstance(entry.get("prompt"), str) or not isinstance(entry.get("seed"), int):
            raise ValueError("invalid fixed preview prompt/seed")
    started = time.perf_counter()
    accelerator.wait_for_everyone()
    own = entries[accelerator.process_index]
    with preserve_preview_runtime(method):
        for nfe in config.sample.validation_nfe:
            images = method.sample(([own["prompt"]], [{}]), int(nfe), seed=own["seed"])
            gathered = accelerator.gather(images)
            if accelerator.is_main_process:
                from PIL import Image

                output = Path(run_dir) / "samples" / f"step-{global_step:06d}" / f"{nfe}nfe"
                output.mkdir(parents=True, exist_ok=True)
                pixels = (gathered.detach().float().clamp(0, 1) * 255).round().to(torch.uint8).cpu()
                grid = Image.new("RGB", (int(config.width) * 4, int(config.height) * ((len(entries) + 3) // 4)))
                for index, (entry, image) in enumerate(zip(entries, pixels)):
                    pil = Image.fromarray(image.permute(1, 2, 0).numpy())
                    pil.save(output / f"sample-{index:02d}_seed-{entry['seed']}.png")
                    grid.paste(pil, ((index % 4) * int(config.width), (index // 4) * int(config.height)))
                grid.save(output / "grid.png")
                (output / "manifest.json").write_text(json.dumps({"step": global_step,
                    "student": "online", "nfe": int(nfe), "samples": entries}, indent=2))
        accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        with (Path(run_dir) / "preview_timings.jsonl").open("a") as f:
            f.write(json.dumps({"step": global_step, "seconds": time.perf_counter() - started,
                                "nfe": list(config.sample.validation_nfe), "samples_per_nfe": len(entries)}) + "\n")
