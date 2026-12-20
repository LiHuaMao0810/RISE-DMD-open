# Using RISE-DMD

Run these commands from the repository root on Linux. Replace `/path/to/...` with your local paths. Model weights, reward checkpoints, and prompt data are separate inputs, not Python dependencies. Sampling can use one CUDA GPU; the public training recipes expect eight.

## Install for your task

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

| Dependency file | When to install it |
| --- | --- |
| [Core](../requirements.txt) | DMD training, backbone loading, student sampling and export |
| [Rewards](../requirements-rewards.txt) | In the main environment for RISE training or PickScore, CLIPScore and HPSv2.1 evaluation |
| [OCR](../requirements-ocr.txt) | Only in a separate Python environment for the PaddleOCR worker |
| [Development](../requirements-dev.txt) | In the main environment to run the repository tests |

For Pick or OCR training, run `python -m pip install -r requirements-rewards.txt` in the main environment. GenEval, FID, ImageReward, UnifiedReward and other extended scorers are outside this installation. The lock files cited in the [historical deployment notes](reproduction.md) are records, not installation requirements.

## Checkpoint status

Public checkpoints cover **SD3.5 Medium** at [`LiHuaMao-0810/RISE-DMD`](https://huggingface.co/LiHuaMao-0810/RISE-DMD): the DMD-4000 warm-up bundle (`sd35-dmd-4000-warmup`) plus the exported Pick-a-Pic (`sd35-rise-pickapic`) and OCR (`sd35-rise-ocr`) student adapters. Sana 1.6B recipes are included for training from scratch, without pre-released checkpoints.

## Models and prompts

Set only the paths needed for your recipe. Use local Diffusers model directories. For both tasks the loader reads plain UTF-8 text: one nonempty prompt per line, **not JSONL**. Training reads `train.txt`; independent sampling reads `test.txt`. You can prepare the standard Pick-a-Pic prompt files (with SHA-256 verification) using:

```bash
bash scripts/prepare_pickscore_prompts.sh /path/to/pick-prompts
```

For OCR, enclose the target in straight double quotes, e.g. `A shop window with "OPEN" painted on the glass`.

```bash
export RISE_OUTPUT="$PWD/outputs"
export PICK_DATA=/path/to/pick-prompts
export SD35_MODEL_PATH=/path/to/stable-diffusion-3.5-medium  # SD3.5 only
export SANA_MODEL_PATH=/path/to/Sana_1600M_1024px_BF16_diffusers  # Sana only
export OCR_DATA=/path/to/ocr-prompts                         # OCR only
```

The three preference scorers can download their weights, or use a populated Hugging Face Hub cache (`REWARD_CKPT_DIR`). For offline use without a Hub cache layout, point directly to the local assets:

```bash
export RISE_PICKSCORE_MODEL=/path/to/PickScore_v1
export RISE_PICKSCORE_PROCESSOR=/path/to/CLIP-ViT-H-14-laion2B-s32B-b79K
export RISE_CLIP_MODEL=/path/to/clip-vit-large-patch14
export RISE_HPSV2_MODEL=/path/to/HPS_v2.1_compressed.pt
export HF_HUB_OFFLINE=1
```

## OCR worker (SD3.5 OCR only)

Leave the main environment active. Use a second interpreter for Paddle so each training rank can start its worker on the same GPU. The distributed worker requires a writable record directory owned by the current user.

```bash
python3.10 -m venv .venv-ocr
.venv-ocr/bin/python -m pip install -r requirements-ocr.txt
export RISE_OCR_WORKER_PYTHON="$PWD/.venv-ocr/bin/python"
export RISE_OCR_WORKER_RECORD_DIR="$RISE_OUTPUT/ocr-worker-records"
mkdir -p "$RISE_OCR_WORKER_RECORD_DIR"
export RISE_OCR_DETECTION_MODEL_DIR=/path/to/PP-OCRv5_server_det_infer
export RISE_OCR_RECOGNITION_MODEL_DIR=/path/to/en_PP-OCRv5_mobile_rec_infer
export RISE_OCR_DETECTION_MODEL_NAME=PP-OCRv5_server_det
export RISE_OCR_RECOGNITION_MODEL_NAME=en_PP-OCRv5_mobile_rec
```

The OCR requirements select a CUDA 13.0 Paddle GPU wheel. Use a compatible driver; a different CUDA stack needs a matching Paddle wheel and index. On minimal Ubuntu installations, `python3.10-venv` may be needed to create the environments and `libgl1` to load OpenCV.

## Check the installation

```bash
python scripts/check_environment.py --report "$RISE_OUTPUT/environment.json"
# With the reward dependencies installed:
python scripts/check_environment.py --with-rewards --report "$RISE_OUTPUT/rewards.json"
# With both the reward dependencies and the GPU OCR worker configured:
python scripts/check_environment.py --with-rewards --with-ocr --report "$RISE_OUTPUT/ocr.json"
# Optional developer tests:
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The core check parses all five YAMLs, using placeholder paths for unset variables; that does **not** verify that weights or data exist. The reward check imports the preference scorers. The OCR check additionally sends an image with known text to the worker. To inspect a specific recipe with your own paths, run `python scripts/train.py --config configs/sd35/dmd_warmup_4000.yaml --dry-run`.

## Train and resume

Pick one backbone. The following shell function launches a recipe on eight GPUs:

```bash
train8() { python -m torch.distributed.run --standalone --nproc-per-node=8 scripts/train.py --config "$1"; }

# SD3.5: warm up once, then choose Pick or OCR.
train8 configs/sd35/dmd_warmup_4000.yaml
export DMD4000="$RISE_OUTPUT/dmd_warmup_4000/checkpoints/checkpoint-step-004000"
train8 configs/sd35/rise_pickapic.yaml
# Alternative after the same warm-up, with the worker configured:
# train8 configs/sd35/rise_ocr.yaml
```

```bash
# Sana: use its own warm-up weights, never the SD3.5 checkpoint.
train8 configs/sana/dmd_warmup_4000.yaml
export SANA_DMD4000="$RISE_OUTPUT/sana_dmd_warmup_4000/checkpoints/checkpoint-step-004000"
train8 configs/sana/rise_pickapic.yaml
```

If you already have a matching full DMD-4000 checkpoint, skip warm-up and set the corresponding variable to that directory. All public RISE recipes use **1:3 alternating training (`rise.mode=alternating_reward_dmd`, `alternating_dmd_rounds=3`)** and **mandatory `rise.reference=frozen_init_fake_score`** (`v_init`, snapshotted once from the warm-start clean-DMD `fake_score` and saved in every RISE checkpoint). Each outer step scores 48 prompt groups of 24 images (12 images/GPU per microbatch for the single reward-field update) and then runs 3 fresh mixed-prompt online DMD rounds (16 images/GPU = global batch 128) updating both `student` and `fake_score`. SD3.5 Pick-a-Pic runs for 500 outer steps (500 reward / 1,500 fake / 1,500 student updates); SD3.5 OCR and Sana 1.6B Pick-a-Pic run for 400 outer steps (400 reward / 1,200 fake / 1,200 student updates). Pick retains the DMD sampler/RNG stream; OCR resets it for the OCR prompt dataset. The legacy `joint_buffer_nft_dmd` (1:1:1) mode remains available in code for reproducing earlier paper schedules while still enforcing `frozen_init_fake_score`.

To **resume interrupted RISE training**, copy the original recipe, remove `initialize_from` and `initialize_runtime_state`, and set the following top-level keys in the copy. Keep the same backbone, dataset, run name, output root and world size. `train.max_steps` is the desired final global step, not the number of extra steps. Launch the copy with `train8 /absolute/path/to/resume.yaml`.

```yaml
resume_from: /path/to/full-rise-checkpoint
resume_runtime_state: restore
```

A full training checkpoint restores optimizers, schedulers, reward EMA, RNG and sampler state. An exported student is **inference only**. Export a self-describing PEFT-compatible student directory with:

```bash
python scripts/export_student.py /path/to/full-checkpoint /path/to/exported-student
```

To export a sanitized DMD warm-up checkpoint that retains `fake_score.safetensors` and `training.pt` (for both inference and warm-starting RISE), add `--include-warmup-state`.

For quick single-prompt sampling without a training YAML or prompt directory, pass `--prompt` directly (and optionally `--subfolder` when `--checkpoint` is a Hugging Face Hub repo ID):

```bash
python scripts/sample.py --checkpoint /path/to/exported-student \
  --base-model "$SD35_MODEL_PATH" --prompt "A sunlit wooden cabin beside a mountain lake" \
  --nfe 1 4 --seed 42 --output-dir "$RISE_OUTPUT/quick-sample"
```

## Evaluate and choose a Pick or OCR checkpoint

Generate fixed-seed samples as in the [Quick Start](../README.md#quick-start). Score one NFE directory at a time. `scripts/evaluate.py` defaults to `--metrics pickscore clipscore hpsv2`:

```bash
python scripts/evaluate.py --input-dir "$RISE_OUTPUT/sample/4nfe"
```

`evaluation_results.jsonl` contains per-image scores; `average_scores.json` contains their means. For OCR scoring, use samples generated from prompts with quoted text, configure the worker, and request `--metrics ocr`.

For per-100-step checkpoint selection (using `--nproc-per-node 8` for multi-GPU generation):

```bash
# Pick-a-Pic (scores DMD-4000 and steps 4100–5000 on 512 prompts at 4 NFE;
# ranks by PickScore/26 + CLIPScore + HPSv2.1):
python scripts/score_pick_checkpoints.py --task pick --nproc-per-node 8 \
  --config configs/sd35/rise_pickapic.yaml \
  --initialization "$DMD4000" --checkpoints "$RISE_OUTPUT/rise_pickapic/checkpoints" \
  --prompt-dir "$PICK_DATA" --output-dir "$RISE_OUTPUT/pick-selection"

# OCR (scores DMD-4000 and steps 4100–4400 on the complete OCR test split at 4 NFE;
# ranks by OCR + PickScore/26 + CLIPScore + HPSv2.1):
python scripts/score_pick_checkpoints.py --task ocr --nproc-per-node 8 \
  --config configs/sd35/rise_ocr.yaml \
  --initialization "$DMD4000" --checkpoints "$RISE_OUTPUT/rise_ocr/checkpoints" \
  --prompt-dir "$OCR_DATA" --output-dir "$RISE_OUTPUT/ocr-selection"
```

Pass `--steps` (e.g. `--steps 4000 4100`) for a partial run, or `--num-samples 0` to score the full prompt split. `pick-selection.json` / `ocr-selection.json` record every candidate's scores and the selected step. After selection, evaluate the chosen checkpoint and DMD-4000 on the full test split separately at 4 NFE and 1 NFE.
