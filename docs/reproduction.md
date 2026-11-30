# Deployment and acceptance

The SD3.5 Medium deployment used eight RTX PRO 5000 72GB GPUs, driver 580.126.20, Python 3.10.12 and PyTorch 2.7.1+cu128. A separate Python environment hosted PaddleOCR. The two lock files record packages in these environments. The deployment used relocated copies of existing packages, registered this checkout with `python -m pip install --no-deps --no-build-isolation -e .`, and loaded the native CUDA 12.8 NCCL library. Local model paths and the OCR worker record directory are set in the host activation script.

Training smoke runs use a separate output root. The warm-up ran five outer rounds, saved weights, and resumed step 5 to step 6 in a fresh eight-rank process. Pick and OCR each ran one full 48-group update from DMD-4000, with 24 samples per group. Pick restored the sampler at pointer 3840. OCR reset the sampler at pointer zero and produced 1,152 OCR records. `acceptance.json` lists measured optimizer counters, scalar metrics and timing. Seconds include process startup and checkpoint serialization. Allocated GPU-hours for these eight-card commands use wall seconds times eight divided by 3,600.

A separate one-group Pick run saved steps 4001 and 4002. Resuming step 4001 originally consumed an extra CPU RNG draw during DataLoader iterator construction. The fixed replay preserves all eight sampler/RNG states and the scheduler state exactly. The largest absolute differences from uninterrupted execution are 0.00000119 for the student, 0.00006104 for the fake field, and 0.00012208 for the reward field and its EMA. Use the raw measurements when assessing reproducibility on other GPU stacks.

The reference comparison used the same prompt and seed 42 for DMD-4000 and OCR-4400 in separate processes. All cached model inputs and terminal latents matched the reference at 1 and 4 NFE, as did the four PNG files. The new Pick smoke student was exported and loaded in a fresh process. All three models appear in `acceptance-preview.jpg`. The explicit OCR test recognized HELLO with normalized score 1.0. A one-candidate checkpoint sweep exercised sample generation and the three primary Pick metrics on one smoke prompt. Use a separate held-out prompt file for formal checkpoint selection.

## Model-family recipes and 12-image training batches

Release source `f00157d` passed 33 tests on the eight-card host. The built wheel loaded all five model-family recipes from outside the checkout. Sana used the 1024px BF16 Diffusers weights at revision `e2b3c0cbffebcd09d83805e88b9f5f106afc74ac` with teacher CFG 7 and q/k/v LoRA rank 32, alpha 64.

| Eight-GPU smoke run | Initialization and training | Maximum allocated / reserved across ranks |
|---|---|---|
| Sana DMD | Pretrained Sana to step 5, five fake updates and one student update | Peak tracking disabled for minimal warm-up logging |
| Sana Pick | Warm start from step 5, sampler pointer 480, one full update to step 6 | 59.29 / 61.11 GiB |
| Sana Pick resume | Restored step 6, sampler pointer 528, one full update to step 7, cumulative reward optimizer step 2 | 59.29 / 61.11 GiB |
| SD3.5 OCR | Historical DMD-4000, reset sampler, one full update to step 4001 using four scorers | 42.26 / 45.48 GiB |

Each RISE update processed 48 complete 24-image prompt groups, or 144 images per rank. Each rank ran 12 training microbatches of 12 images at two times, producing 24 backwards and one optimizer step for each of fake, reward and student. The Sana online student exported from step 7 produced one 1024px PNG at each of 1 and 4 NFE from the same test prompt and seed 42. These short runs validate loading, capacity, updates, resume and sampling. The formal Sana recipes specify 4000 warm-up steps followed by 1000 Pick updates.
