<div align="center">

# RISE-DMD: Reward-Improved Self-Evolving Distribution Matching Distillation for Black-Box Reward Optimization

<p>
  <strong>Yixiang Zhou</strong><sup>1</sup>,
  <strong>An Zhao</strong><sup>1</sup>,
  <strong>Xuanyi Liu</strong><sup>3</sup>,
  <strong>Zejian Li</strong><sup>1,*</sup>,
  <strong>Yuxiang Xu</strong><sup>4</sup>,<br>
  <strong>Qi Zhu</strong><sup>2</sup>,
  <strong>Sida Peng</strong><sup>1,*</sup>,
  <strong>Lanyun Zhu</strong><sup>5</sup>,
  <strong>Tianrun Chen</strong><sup>1,2</sup>,
  <strong>Deyi Ji</strong><sup>2,&dagger;</sup>
</p>

<p>
  <sup>1</sup>Zhejiang University &nbsp;&middot;&nbsp;
  <sup>2</sup>KOKONI 3D, Moxin Technology<br>
  <sup>3</sup>Peking University &nbsp;&middot;&nbsp;
  <sup>4</sup>University of the Chinese Academy of Sciences &nbsp;&middot;&nbsp;
  <sup>5</sup>Tongji University
</p>

<p>
  <sup>*</sup>Corresponding Authors &nbsp;&middot;&nbsp;
  <sup>&dagger;</sup>Project Lead
</p>

<p>
  <a href="#citation"><img src="https://img.shields.io/badge/ICLR%202027-Accepted-2ea44f.svg" alt="ICLR 2027 Accepted"></a>
  <a href="https://lihuamao0810.github.io/RISE-DMD-open/"><img src="https://img.shields.io/badge/Project%20Page-Live%20Demo-0f766e.svg" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.01483"><img src="https://img.shields.io/badge/arXiv-2612.01483-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2612.01483"><img src="https://img.shields.io/badge/Hugging%20Face-Paper-ffd21e.svg?logo=huggingface&logoColor=black" alt="Hugging Face Paper"></a>
  <a href="https://huggingface.co/LiHuaMao-0810/RISE-DMD"><img src="https://img.shields.io/badge/Hugging%20Face-Checkpoints-ff9d00.svg?logo=huggingface&logoColor=black" alt="Hugging Face Checkpoints"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License"></a>
</p>

<p>
  <a href="https://lihuamao0810.github.io/RISE-DMD-open/">Project Page</a> &middot;
  <a href="#method">Method</a> &middot;
  <a href="#main-results">Results</a> &middot;
  <a href="#model-zoo">Model Zoo</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#training-recipes">Training Recipes</a> &middot;
  <a href="#citation">Citation</a>
</p>

</div>

**TL;DR:** RISE-DMD optimizes deterministic **4-NFE** flow-matching generators directly against arbitrary **black-box scalar rewards**—without backpropagating through the reward scorer—by learning an on-policy **Reward Score** velocity field and projecting the student via distribution matching distillation (DMD).

<p align="center">
  <img src="docs/figures/qualitative-dmd-rt-dm-rise.png" width="100%" alt="Matched-input four-NFE comparison of DMD, RT-DM, and RISE-DMD">
</p>
<p align="center">
  <em>Matched-input comparison of DMD, RT-DM, and RISE-DMD at four function evaluations (SD3.5 Medium, 512px).</em>
</p>

---

## News

- **[2026-12]** **Project Page Live:** Interactive bilingual (`EN / 中文`) project page with before/after comparison sliders, full matched-input galleries, two-stage comparisons, and ICLR 2027 paper PDF is live at [lihuamao0810.github.io/RISE-DMD-open](https://lihuamao0810.github.io/RISE-DMD-open/)!
- **[2026-12]** **ICLR 2027 Accepted & Pick-a-Pic Update:** RISE-DMD has been accepted to **ICLR 2027**! We updated the public SD3.5 Pick-a-Pic recipe (`configs/sd35/rise_pickapic.yaml`) and `sd35-rise-pickapic` verification results to **step 500** of the **1:3 alternating + `frozen_init_fake_score` (`v_init`)** recipe.
- **[2026-12]** **v0.2.0 Release:** Upgraded all public RISE-DMD recipes to the **1:3 alternating online DMD** schedule (`alternating_reward_dmd`) with **mandatory `frozen_init_fake_score` (`v_init`) reference anchoring** (replacing the legacy `CFG=1` `frozen_base` reference), and released the official **`sd35-rise-ocr`** 4-NFE checkpoint on [Hugging Face Hub (`LiHuaMao-0810/RISE-DMD`)](https://huggingface.co/LiHuaMao-0810/RISE-DMD/tree/main/sd35-rise-ocr)!
- **[2026-12]** Official SD3.5 Medium checkpoints (`sd35-dmd-4000-warmup` and `sd35-rise-pickapic`) are live on [Hugging Face Hub (`LiHuaMao-0810/RISE-DMD`)](https://huggingface.co/LiHuaMao-0810/RISE-DMD)!
- **[2026-12]** Paper released on [arXiv (2612.01483)](https://arxiv.org/abs/2612.01483) and public training/evaluation code released in this repository.

## Highlights

- **Pure black-box reward optimization:** Requires only scalar reward feedback on generated images—no reward differentiation and no reward-specific surrogate architecture.
- **Self-evolving target field:** Learns an on-policy **Reward Score** velocity field from the student's own 4-step rollouts, then projects the student via one-sided Reward-DMD against the student's **Fake Score**.
- **Zero inference overhead:** Trains standard LoRA adapters for deterministic **4-NFE** FlowMatch Euler sampling.
- **Multi-backbone support:** Clean, self-contained recipes for **SD3.5 Medium (512px)** and **Sana 1.6B (1024px)**.

---

## Method

Standard DMD matches a few-step student $p_\phi$ to a fixed pretrained reference $p_{\text{ref}}$; once $p_\phi \approx p_{\text{ref}}$, the DMD gradient vanishes even when higher-reward regions exist. A black-box reward scores finished images $x_0$, not intermediate noisy states $x_t$.

<p align="center">
  <img src="docs/figures/rise-dmd-motivation.png" width="96%" alt="Why Reward Score provides a nonzero reward signal beyond the pretrained reference">
</p>
<p align="center">
  <em>When the student already matches the pretrained teacher, standard DMD produces zero gradient. RISE-DMD replaces the target with a reward-tilted field so the field difference drives the student toward higher-reward regions.</em>
</p>

In each training round, RISE-DMD: (1) rolls out the 4-step student on-policy and normalizes black-box rewards within each prompt group; (2a) fits **Fake Score** to the current student distribution via flow matching; (2b) updates **Reward Score** via DiffusionNFT with a frozen-reference anchor and updates its EMA; and (3) updates the student with DMD using the difference between the stabilized Reward Score EMA and Fake Score.

<p align="center">
  <img src="docs/figures/rise-dmd-algorithm.png" width="100%" alt="One RISE-DMD training round">
</p>
<p align="center">
  <em>Overview of one RISE-DMD training round: on-policy rollout and group normalization, Fake Score &amp; Reward Score learning, and student DMD update.</em>
</p>

---

## Main Results

All tables below report **4-NFE** evaluation from the paper under matched prompts, seeds, and sampling schedules. **Bold** and <u>underline</u> denote first and second place.

### SD3.5 Medium on Pick-a-Pic (2,048 prompts, 4-NFE, 3 seeds)

| Method | PickScore &uarr; | CLIPScore &uarr; | HPSv2.1 &uarr; | Aesthetic &uarr; | ImageReward &uarr; | UnifiedReward &uarr; |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| DMD | 21.930 &plusmn; 0.008 | 0.28322 &plusmn; 0.00048 | 0.3230 &plusmn; 0.0003 | 6.091 &plusmn; 0.003 | 1.305 &plusmn; 0.007 | 0.6901 &plusmn; 0.0017 |
| DMD2 | 21.970 &plusmn; 0.010 | 0.28542 &plusmn; 0.00007 | 0.3262 &plusmn; 0.0002 | 6.154 &plusmn; 0.002 | 1.315 &plusmn; 0.003 | 0.6918 &plusmn; 0.0012 |
| DMDR | <u>22.818</u> &plusmn; 0.002 | **0.29210** &plusmn; 0.00019 | <u>0.3516</u> &plusmn; 0.0002 | 6.362 &plusmn; 0.002 | <u>1.458</u> &plusmn; 0.006 | <u>0.7199</u> &plusmn; 0.0015 |
| RT-DM | 21.781 &plusmn; 0.006 | 0.28418 &plusmn; 0.00025 | 0.3175 &plusmn; 0.0003 | 5.986 &plusmn; 0.007 | 1.281 &plusmn; 0.002 | 0.6845 &plusmn; 0.0008 |
| TDM-R1 | 22.401 &plusmn; 0.003 | 0.28695 &plusmn; 0.00031 | 0.3383 &plusmn; 0.0002 | <u>6.422</u> &plusmn; 0.004 | 1.443 &plusmn; 0.003 | 0.6894 &plusmn; 0.0013 |
| **RISE-DMD (ours)** | **22.984** &plusmn; 0.011 | <u>0.29208</u> &plusmn; 0.00032 | **0.3532** &plusmn; 0.0002 | **6.522** &plusmn; 0.004 | **1.519** &plusmn; 0.004 | **0.7247** &plusmn; 0.0011 |

RISE-DMD ranks first on **five of six** metrics—including all three held-out metrics not used during training (Aesthetic, ImageReward, UnifiedReward).

### Sana 1.6B (1024px, 4-NFE)

| Method | PickScore &uarr; | CLIPScore &uarr; | HPSv2.1 &uarr; | Aesthetic &uarr; | ImageReward &uarr; | UnifiedReward &uarr; |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| DMD | 21.624 | <u>0.279</u> | 0.314 | <u>6.331</u> | 1.216 | 0.688 |
| RT-DM | <u>21.649</u> | **0.280** | <u>0.316</u> | 6.319 | <u>1.244</u> | <u>0.691</u> |
| **RISE-DMD (ours)** | **22.244** | 0.275 | **0.331** | **6.576** | **1.269** | **0.699** |

> Additional DrawBench generalization, two-stage Distillation comparisons, and ablations are reported in the [paper](https://arxiv.org/abs/2612.01483).

---

## Model Zoo

All official checkpoints are hosted at **[`LiHuaMao-0810/RISE-DMD`](https://huggingface.co/LiHuaMao-0810/RISE-DMD)**. We release standard PEFT LoRA adapters (plus the full DMD warm-up state for reproducible RISE training); base model weights (`stabilityai/stable-diffusion-3.5-medium`) are not redistributed and remain under their original license.

| Checkpoint | Backbone | Resolution | Default NFE | Bundle Type | Download |
| --- | --- | :---: | :---: | --- | :---: |
| `sd35-dmd-4000-warmup` | SD3.5 Medium | 512px | 4 | Full warm-up (`student` + `fake_score` + `training.pt`) | [Hugging Face](https://huggingface.co/LiHuaMao-0810/RISE-DMD/tree/main/sd35-dmd-4000-warmup) |
| `sd35-rise-pickapic` | SD3.5 Medium | 512px | 4 | Inference LoRA (`adapter_model.safetensors`, step 500, 1:3 + `v_init`) | [Hugging Face](https://huggingface.co/LiHuaMao-0810/RISE-DMD/tree/main/sd35-rise-pickapic) |
| `sd35-rise-ocr` | SD3.5 Medium | 512px | 4 | Inference LoRA (`adapter_model.safetensors`, step 400, 1:3 + `v_init`) | [Hugging Face](https://huggingface.co/LiHuaMao-0810/RISE-DMD/tree/main/sd35-rise-ocr) |

**Released Checkpoint Verification:**
- `sd35-rise-pickapic` (step 500 of the 1:3 alternating `frozen_init_fake_score` recipe, matching `configs/sd35/rise_pickapic.yaml`; exact-restore continuation `400 → 600` on 4&times; A800 with identical global batch sizes, 500 reward / 1,500 fake / 1,500 student updates; Pick-a-Pic `test.txt`, all 2,048 prompts, `seed=42`, `shift=3.0`):
  - **4-NFE:** **PickScore `22.9265`** (+1.2559), **CLIPScore `0.29329`** (+0.01304), **HPSv2.1 `0.35231`** (+0.03189), **Aesthetic `6.5623`** (+0.4546), **ImageReward `1.5061`** (+0.2361), and **UnifiedReward `0.71948`** (+0.04308) over the A800 `dmd4000` warm-start checkpoint (`21.6706` / `0.28024` / `0.32041` / `6.1077` / `1.2700` / `0.67641`).
  - **1-NFE:** **PickScore `21.2279`** (+0.8012), **CLIPScore `0.27615`** (+0.00462), **HPSv2.1 `0.27571`** (+0.02897), **Aesthetic `5.9189`** (+0.3322), **ImageReward `0.9988`** (+0.2822), and **UnifiedReward `0.55707`** (+0.04175) over the A800 `dmd4000` warm-start checkpoint (`20.4267` / `0.27152` / `0.24674` / `5.5867` / `0.7167` / `0.51531`).
  - *Note:* Deltas above are computed strictly against the A800 `dmd4000` warm-start (`bea696b6965e`), which differs from the earlier Shanghai `sd35-dmd-4000-warmup` baseline (`32bdd410060c`).
- `sd35-rise-ocr` (exported from step 400 of the 1:3 alternating `frozen_init_fake_score` OCR recipe `configs/sd35/rise_ocr.yaml`, initialized from `sd35-dmd-4000-warmup`, 400 reward / 1,200 fake / 1,200 student updates): on-policy 4-NFE OCR accuracy climbs from `0.376` to `0.935` with `HPSv2.1 = 0.309`, `PickScore/26 = 0.892`, and `CLIPScore = 0.319` (`generator_loss = 0.040`, zero contrast/whiteout drift).

*For Sana 1.6B, full training recipes are provided below for self-training; the initial checkpoint release focuses on SD3.5 Medium.*

---

## Quick Start

### Installation

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

### Zero-Config Inference (1 GPU)

Exported RISE-DMD / DMD bundles contain a self-describing `state.json` (backbone, resolution, scheduler, LoRA config), so no training YAML or reward assets are required for sampling:

```bash
# Load Pick-a-Pic or OCR adapter directly from Hugging Face Hub:
python scripts/sample.py \
  --checkpoint LiHuaMao-0810/RISE-DMD --subfolder sd35-rise-pickapic \
  --prompt "A cinematic photo of a red sports car driving along a misty coastal highway at sunset" \
  --seed 42 --nfe 4 --output-dir ./outputs/demo

python scripts/sample.py \
  --checkpoint LiHuaMao-0810/RISE-DMD --subfolder sd35-rise-ocr \
  --prompt 'A sleek glass medicine bottle with a crisp white label reading "TAKE WITH FOOD"' \
  --seed 42 --nfe 4 --output-dir ./outputs/demo-ocr

# Or sample from a local exported checkpoint directory:
python scripts/sample.py \
  --checkpoint /path/to/sd35-rise-pickapic \
  --prompt "A cinematic photo of a red sports car driving along a misty coastal highway at sunset" \
  --seed 42 --nfe 4 --output-dir ./outputs/demo
```

<details>
<summary>Batch sampling from a prompt file (<code>test.txt</code>) or training checkpoint</summary>

```bash
export SD35_MODEL_PATH=/path/to/stable-diffusion-3.5-medium   # optional if using default HF repo
export PICK_DATA=/path/to/prompts                             # contains test.txt, one prompt per line
export STUDENT=/path/to/checkpoint-step-004000
export RISE_OUTPUT="$PWD/outputs"

python scripts/sample.py --config configs/sd35/dmd_warmup_4000.yaml \
  --checkpoint "$STUDENT" --checkpoint-method rise_dmd --num-samples 2 \
  --seed 42 --nfe 1 4 --output-dir "$RISE_OUTPUT/sample"
```

For a DMD warm-up student, pass `--checkpoint-method dmd`. Outputs are written separately to `outputs/sample/1nfe/` and `outputs/sample/4nfe/`.

</details>

---

## Training Recipes

| Backbone | DMD Warm-up | RISE on Pick-a-Pic | RISE on OCR |
| --- | --- | --- | --- |
| SD3.5 Medium &middot; 512px | [dmd_warmup_4000.yaml](configs/sd35/dmd_warmup_4000.yaml) | [rise_pickapic.yaml](configs/sd35/rise_pickapic.yaml) | [rise_ocr.yaml](configs/sd35/rise_ocr.yaml) |
| Sana 1.6B &middot; 1024px | [dmd_warmup_4000.yaml](configs/sana/dmd_warmup_4000.yaml) | [rise_pickapic.yaml](configs/sana/rise_pickapic.yaml) | Not provided |

The public recipes use **4,000 DMD warm-up outer steps, TTUR=5, global batch size 128 (16 images/GPU on 8 GPUs), and `fake_score.adam_beta1=0.0`**: the fake field updates every step and the student every fifth step. RISE then initializes from that DMD checkpoint using the **1:3 alternating online DMD schedule (`rise.mode=alternating_reward_dmd`, `alternating_dmd_rounds=3`)** and **mandatory `rise.reference=frozen_init_fake_score`** (`v_init`, capturing the frozen initial clean-DMD `fake_score` snapshot at warm start with `reference_weight=0.01`, `student/fake adam_beta1=0.0`, `reward_fake adam_beta1=0.9`, and `type1` EMA). Each outer step performs 1 reward-field update on 48 prompt groups &times; 24 images (12 images/GPU per microbatch) followed by 3 fresh mixed-prompt online DMD rounds (16 images/GPU = 128 global batch). `configs/sd35/rise_pickapic.yaml` runs for **500 outer steps (500 reward / 1,500 fake / 1,500 student updates)**; `configs/sd35/rise_ocr.yaml` and `configs/sana/rise_pickapic.yaml` run for **400 outer steps (400 reward / 1,200 fake / 1,200 student updates)**. For 4-GPU execution with identical global batch sizes, set `expected_world_size: 4`, `sample.per_device_batch_size: 6`, and `rise.alternating_dmd_batch_size_per_device: 32`:

```bash
# Stage 1: DMD warm-up (8 GPUs)
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  scripts/train.py --config configs/sd35/dmd_warmup_4000.yaml

# Stage 2: RISE-DMD reward optimization (8 GPUs, initialized from DMD step 4000)
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  scripts/train.py --config configs/sd35/rise_pickapic.yaml
```

See the [usage guide](docs/usage.md) for dataset preparation, reward assets, OCR training, checkpoint export, and multi-GPU evaluation.

---

## Citation

If you find RISE-DMD useful in your research, please consider citing:

```bibtex
@inproceedings{zhou2027risedmd,
  title={{RISE-DMD}: Reward-Improved Self-Evolving Distribution Matching Distillation for Black-Box Reward Optimization},
  author={Zhou, Yixiang and Zhao, An and Liu, Xuanyi and Li, Zejian and Xu, Yuxiang and Zhu, Qi and Peng, Sida and Zhu, Lanyun and Chen, Tianrun and Ji, Deyi},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

## License and Acknowledgements

We thank the CDM and DiffusionNFT authors for the components used in this implementation. See the [license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and terms.
