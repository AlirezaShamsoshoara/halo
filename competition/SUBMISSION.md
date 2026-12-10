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

PorchEye post-trains Qwen3.5-9B to read 8 to 16 timestamped keyframes from a fixed home camera. It writes a JSON event log: people arriving and leaving, packages delivered and picked up, mail, vehicles, and animals with their species. It also writes a summary and answers questions about the clip. On a request such as "Show me the package", it returns the keyframe and box that show it, and it can zoom into the full-resolution frame first. Halo itself is unchanged. Everything new is in `porcheye/`:

- the data pipeline: synthetic doorsteps from Qwen-Image edits, Caltech Camera Traps and MEVA
- the find-and-show set, built from each source's labeled boxes
- the eval, with the zoom tool loop
- the recipes, which run on Halo's SFT and offline GRPO scripts

Training has three LoRA stages, each merged into the next:

1. SFT on 7,299 event-log rows, picked at 1 epoch on validation.
2. Find-and-show SFT on zoom demonstrations, with 2,500 event-log rows replayed.
3. Offline GRPO rewarded by how well the answer's box overlaps the true box.

Qwen3.5's chat template writes the empty think block only on the last assistant turn, so zoom requests trained as an earlier turn never matched inference. Stage 2 trains each turn as the last turn of its own row; before that fix no model zoomed. The GRPO checkpoint was picked on validation.

## Result

Event F1 on the PorchEye test set (733 clips) is 0.797 for Qwen3.5-9B and 0.9828 for PorchEye. Both are the mean of eval seeds 0, 1 and 2, run in vLLM on one H100 at temperature 0.6. Every point, base then PorchEye:

- event precision: 0.785 → 0.989
- event recall: 0.809 → 0.9766
- false-alarm rate on quiet clips: 0.242 → 0.004
- start-time error: 1.19 s → 0.276 s
- questions answered correctly: 0.854 → 0.971
- valid JSON: 0.991 → 1.0
- event F1, synthetic clips (seed 0): 0.722 → 0.9965
- event F1, Caltech Camera Traps (seed 0): 0.894 → 0.9735
- event F1, MEVA (seed 0): 0.866 → 0.9476
- event F1 on the 660 test clips an independent judge (GLM-5.4) did not flag: 0.8188 → 0.9880
- find and show, 504 requests: box hit 0.2127 → 0.5293, mean IoU 0.2789 → 0.5151, species right 0.5391 → 0.818, box hit on targets under 1% of the frame 0.039 → 0.1861
- MMStar, 300 items: 0.633 → 0.6266, a drop
- MMLU-Pro, 300 items: 0.523 → 0.51, a drop

## How to reproduce

```bash
bash porcheye/eval/serve_and_eval.sh Crashbandicoote2/porcheye-qwen3.5-9b /tmp/porcheye-eval.json --seed 0
```

- Run it from a clean checkout in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one H100.
- It took 19 minutes there, downloads of the model and the eval set included.
- Replace the model with `Qwen/Qwen3.5-9B` for the base, and the seed with 1 or 2 for the other seeds.
- Training ran `scripts/training/sft.py` and `scripts/training/grpo/offline.py` with the recipes in `porcheye/recipes/`, in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H100, through `porcheye/train/modal_halo.py`.
- The run reports are in `porcheye/results/`.

## What it builds on

Public models and datasets, each with its license: Qwen3.5-9B, Qwen-Image, Qwen-Image-Edit-2511, lightx2v's Lightning adapter, RT-DETR, Caltech Camera Traps, MEVA, MMStar and MMLU-Pro. GLM-5.4 on Nebius Token Factory audited the eval labels. The writeup lists their versions. No one else's method or code was reused.

## Limits

- No real doorbell footage is in the training or test data. Many synthetic clips show one person in different clothes from frame to frame.
- The general check dipped slightly on both benchmarks.
- On find and show, the GRPO stage gained on camera-trap and synthetic clips and lost on MEVA and small targets against the find SFT stage. MEVA has no validation split, so selection could not see it.
- Keyframes in the test set sit on labeled events. Keyframes picked from motion in uploaded video are untested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AlirezaShamsoshoara, 2026-12-07
