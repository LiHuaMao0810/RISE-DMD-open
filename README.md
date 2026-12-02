# RISE-DMD: Reward-Improved Self-Evolving Distribution Matching Distillation for Black-Box Reward Optimization

RISE-DMD learns a reward-improved velocity field from black-box feedback on the student’s own samples, then uses distribution matching distillation to update the few-step generator.

![Four-step images from DMD, RT-DM, and RISE-DMD for matched prompts and initial noise](docs/figures/qualitative-dmd-reward-weighted-rwdmd.png)

*Matched-input comparison of DMD, RT-DM, and RISE-DMD at four function evaluations.*

[Method](#method) · [Quick Start](#quick-start) · [Training Recipes](#training-recipes)

[Repository](https://github.com/LiHuaMao0810/RISE-DMD-open) · Model checkpoints: **TODO**

## Method

A black-box reward can tell us which finished image it prefers, but not how to change the velocity at an intermediate noisy state. DMD needs that field, not just a score. RISE-DMD generates several images per prompt and uses their relative rewards to train **Reward Score**, a velocity field that favors higher-reward samples. As the student changes, it supplies fresh samples for learning the field. No gradient through the reward scorer is required.

![RISE-DMD algorithm: student rollout and scoring, reward-field learning, and student distillation](docs/figures/rise-dmd-algorithm.png)

*The student generates samples and receives rewards. Reward Score learns the target velocity from this feedback. DMD updates the student using the difference between the stabilized target field and the estimated field of the current student distribution.*

## Quick Start

To sample on one CUDA GPU, bring a local **SD3.5 Medium RISE-DMD student checkpoint** (full checkpoint or exported student directory). No reward models or OCR worker are needed. If you do not have a student yet, start with [DMD warm-up](#training-recipes).

```bash
# From the repository root; replace the three /path/to values with your local paths.
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .

export SD35_MODEL_PATH=/path/to/stable-diffusion-3.5-medium
export PICK_DATA=/path/to/prompts                  # contains test.txt, one prompt per line
export STUDENT=/path/to/sd35-rise-student          # contains state.json and student.safetensors
export RISE_OUTPUT="$PWD/outputs"
python scripts/sample.py --config configs/sd35/dmd_warmup_4000.yaml \
  --checkpoint "$STUDENT" --checkpoint-method rise_dmd --num-samples 2 \
  --seed 42 --nfe 1 4 --output-dir "$RISE_OUTPUT/sample"
```

The YAML selects the SD3.5 backbone; `--checkpoint` supplies the trained student. For a DMD student, use `--checkpoint-method dmd`. Compare the same prompt and seed in `outputs/sample/1nfe/` and `outputs/sample/4nfe/`.

## Training Recipes

| Backbone | DMD warm-up | RISE on Pick-a-Pic | RISE on OCR |
| --- | --- | --- | --- |
| SD3.5 Medium · 512px | [Config](configs/sd35/dmd_warmup_4000.yaml) | [Config](configs/sd35/rise_pickapic.yaml) | [Config](configs/sd35/rise_ocr.yaml) |
| Sana 1.6B · 1024px | [Config](configs/sana/dmd_warmup_4000.yaml) | [Config](configs/sana/rise_pickapic.yaml) | Not provided |

The public recipes use **4,000 DMD outer steps, TTUR=5, global batch size 128 (16 images per GPU on 8 GPUs), and `fake_score.adam_beta1=0.0`**: the fake field updates every step, the student every fifth step. RISE then starts from the same backbone’s DMD checkpoint (48 groups × 24 images, 12 images per GPU per microbatch). To train SD3.5 from pretrained weights, use the core environment and paths above with a `train.txt` in `PICK_DATA`; no student checkpoint is needed:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  scripts/train.py --config configs/sd35/dmd_warmup_4000.yaml
```

See the [usage guide](docs/usage.md) for reward assets, RISE training, checkpoint resume, and evaluation.

## License and Acknowledgements

We thank the CDM and DiffusionNFT authors for the components used in this implementation. See the [license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and terms.
