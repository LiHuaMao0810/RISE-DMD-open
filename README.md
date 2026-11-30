# RISE-DMD

Train a four-step SD3.5 Medium (512px) or Sana 1.6B (1024px) generator with black-box image rewards. Clean DMD produces a student and a matching fake field. RISE fits a reward field on scored student rollouts and projects the student using the reward EMA and the current fake field.

## Set up

Use Python 3.10 and a CUDA-enabled PyTorch build. Install `python -m pip install -r requirements-rewards.txt` and `python -m pip install -e .` in a virtual environment. Blackwell deployment uses PyTorch 2.7.1+cu128, native CUDA 12.8 NCCL and a separate PaddleOCR venv. The `docs/*.lock` files list installed package versions. Supply the SD3.5 Diffusers model, licensed scorer assets, and prompt directories containing `train.txt` and `test.txt`. Set `SD35_MODEL_PATH`, `PICK_DATA`, `OCR_DATA`, `RISE_OUTPUT`, and `REWARD_CKPT_DIR` to your local paths. For the isolated OCR worker, set `RISE_OCR_WORKER_PYTHON`, a writable `RISE_OCR_WORKER_RECORD_DIR`, and the detection/recognition model paths. Logs, checkpoints and samples go outside this checkout.

## Train

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 scripts/train.py --config configs/sd35/dmd_warmup_4000.yaml
export DMD4000="$RISE_OUTPUT/dmd_warmup_4000/checkpoints/checkpoint-step-004000"
python -m torch.distributed.run --standalone --nproc-per-node=8 scripts/train.py --config configs/sd35/rise_pickapic.yaml
python -m torch.distributed.run --standalone --nproc-per-node=8 scripts/train.py --config configs/sd35/rise_ocr.yaml
```

For Sana, set `SANA_MODEL_PATH` to the BF16 Diffusers model directory and run

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 scripts/train.py --config configs/sana/dmd_warmup_4000.yaml
export SANA_DMD4000="$RISE_OUTPUT/sana_dmd_warmup_4000/checkpoints/checkpoint-step-004000"
python -m torch.distributed.run --standalone --nproc-per-node=8 scripts/train.py --config configs/sana/rise_pickapic.yaml
```

All five recipes use 12 images per GPU for each training backward. In RISE, each GPU contributes three images to each 24-image prompt group and combines four prompt shards per training microbatch. The historical OCR-4400 checkpoint used six images per GPU per backward. The SD3.5 OCR recipe in this release uses twelve.

Pick and OCR start independently from DMD-4000. DMD performs 4,000 fake and 800 student optimizer updates. Pick performs 1,000 joint updates (4100 through 5000 saved every 100). OCR performs 400 joint updates with two field times and two trajectory positions. The original Pick paper result used 900 joint updates from DMD-1500. Use trusted full checkpoints for training because `training.pt` contains serialized optimizer and RNG state. To resume a RISE run, remove `initialize_from`, set `initialize_runtime_state: restore`, and set `resume_from` to its full checkpoint.

## Sample and score

```bash
python scripts/export_student.py "$DMD4000" outputs/student-4000
python scripts/sample.py --config configs/sd35/dmd_warmup_4000.yaml --checkpoint outputs/student-4000 --checkpoint-method dmd --num-samples 8 --seed 42 --nfe 1 4 --output-dir outputs/dmd-samples
python scripts/evaluate.py --input-dir outputs/dmd-samples/4nfe --metrics pickscore clipscore hpsv2
```

Student exports contain `state.json` and `student.safetensors`. `sample.py` reads the online adapter. Keep the same prompts, seed, model and NFE across candidates. For OCR use `--checkpoint-method rise_dmd` and the OCR task's prompt directory. OCR scores require prompts containing quoted target text. Inference outputs include provenance and a per-image manifest. The scoring entrypoint writes individual scores and their means.

For the 11-point Pick curve, supply a fixed validation directory with `test.txt` containing held-out prompts. After checkpoints are saved, run `python scripts/score_pick_checkpoints.py --config configs/sd35/rise_pickapic.yaml --initialization "$DMD4000" --checkpoints "$RISE_OUTPUT/rise_pickapic/checkpoints" --prompt-dir "$PICK_VALIDATION" --output-dir "$RISE_OUTPUT/pick-validation"`. The output records all three component means and selects among the ten trained checkpoints using their sum in training units. Use the official test split for the final model. To score a single ready checkpoint, specify `--steps 4100`.

For Sana sampling and scoring, use `configs/sana/rise_pickapic.yaml`, `$SANA_DMD4000` and `$RISE_OUTPUT/sana_rise_pickapic/checkpoints` with the corresponding commands above.
