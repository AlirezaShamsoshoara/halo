# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-9B
- Best-use tracks: modal, nebius, openrouter, lovable
- Team lead: @AlirezaShamsoshoara
- Branch of the public fork that holds the final code: work

## What changed and why

PorchEye post-trains Qwen3.5-9B to read 8 to 16 timestamped keyframes from a fixed home camera. It writes a JSON event log: people arriving and leaving, packages delivered and picked up, mail, vehicles, and animals with their species. It also writes a summary and answers questions about the clip. Halo itself is unchanged. Everything new is in `porcheye/`:

- the data pipeline: synthetic doorsteps from Qwen-Image edits, Caltech Camera Traps and MEVA
- the eval
- the zoom tool
- the recipes, which run on Halo's SFT and offline GRPO scripts

The model is a LoRA SFT on 7,299 rows, picked at 1 epoch on validation. Offline GRPO on top tied it on validation, so the SFT model is the submission.

## Result

Event F1 on the PorchEye test set (733 clips) is 0.797 for Qwen3.5-9B and 0.952 for PorchEye. Both are the mean of eval seeds 0, 1 and 2, run in vLLM on one H100 at temperature 0.6. Every point, base then PorchEye:

- event precision: 0.785 → 0.990
- event recall: 0.809 → 0.918
- false-alarm rate on quiet clips: 0.242 → 0.0
- start-time error: 1.19 s → 0.25 s
- questions answered correctly: 0.854 → 0.959
- valid JSON: 0.991 → 1.0
- event F1, synthetic clips (seed 0): 0.722 → 0.969
- event F1, Caltech Camera Traps (seed 0): 0.894 → 0.962
- event F1, MEVA (seed 0): 0.866 → 0.844, a drop
- MMStar, 300 items: 0.633 → 0.663
- MMLU-Pro, 300 items: 0.523 → 0.517, a drop

## How to reproduce

```bash
bash porcheye/eval/serve_and_eval.sh Crashbandicoote2/porcheye-qwen3.5-9b /tmp/porcheye-eval.json --seed 0
```

- Run it from a clean checkout in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one H100.
- It took 15 minutes there, downloads of the model and the eval set included.
- Replace the model with `Qwen/Qwen3.5-9B` for the base, and the seed with 1 or 2 for the other seeds.
- Training ran `scripts/training/sft.py` with `porcheye/recipes/sft-qwen3.5-9b-lora.yaml` in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H100, through `porcheye/train/modal_halo.py`.
- The run reports are in `porcheye/results/`.

## What it builds on

Public models and datasets, each with its license: Qwen3.5-9B, Qwen-Image, Qwen-Image-Edit-2511, lightx2v's Lightning adapter, RT-DETR, Caltech Camera Traps, MEVA, MMStar and MMLU-Pro. The writeup lists their versions. No one else's method or code was reused.

## Limits

- MEVA event F1 fell from 0.866 to 0.844. The validation split has no MEVA camera, so checkpoint selection could not see it.
- The model never uses the zoom tool at eval time, although training demonstrates it.
- No real doorbell footage is in the training or test data.
- Keyframes in the test set sit on labeled events. Keyframes picked from motion in uploaded video are untested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AlirezaShamsoshoara, 2026-12-07
