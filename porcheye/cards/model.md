---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
pipeline_tag: image-text-to-text
tags:
- halo-competition
- security-camera
- event-detection
- visual-grounding
datasets:
- Crashbandicoote2/porcheye-sft
- Crashbandicoote2/porcheye-find
- Crashbandicoote2/porcheye-find-grpo
---

# PorchEye: Qwen3.5-9B fine-tuned to log home-camera events and show what it saw

Made for the White Circle Halo Competition and trained with [Halo](https://github.com/whitecircle/halo).

Give it 8 to 16 keyframes from a fixed home or security camera, each preceded by its `[HH:MM:SS]` stamp. It does two
things:

- **Event log.** With `INSTRUCTION` from `porcheye/records.py` as the prompt, it writes one JSON object: the event
  log, a one-sentence summary, and the answer to an optional question. Event types: `person_arrives`,
  `person_leaves`, `package_delivered`, `package_picked_up`, `mail_delivered`, `vehicle_arrives`, `vehicle_leaves`,
  `animal_passes`.
- **Find and show.** With `FIND_INSTRUCTION` from `porcheye/find.py` and a request such as "Show me the package", it
  returns `{"answer", "evidence": {"time", "box"}}`: the keyframe and box that show it, or `null` when nothing matches.

Either way it may first ask to zoom: `{"tool": "zoom", "time": "HH:MM:SS", "box": [x0, y0, x1, y1]}`. The caller
returns a crop of that region of the full-resolution frame as the next user turn (`porcheye/eval/run.py` runs this
loop). People are described by role and action only, never by identity.

## Training

Three stages, all LoRA on one H100 on Modal, each merged into the next:

1. **Event-log SFT.** r64, all linear layers including the vision tower, 1 epoch. 7,299 rows from 2,433 clips: 1,400
   synthetic doorstep scenes (Qwen-Image and Qwen-Image-Edit-2511), 900 Caltech Camera Traps clips, 133 MEVA clips.
2. **Find SFT.** r64, 1 epoch, 6,958 rows: find-and-show demonstrations from 2,233 clips (zoom on targets under 4% of
   the frame, then answer), plus 2,500 replayed event-log rows. Each demonstration is split into one row per assistant
   turn: Qwen3.5's template writes the empty think block only on the last assistant turn, so a zoom request trained
   as an earlier turn never matches what the model sees at inference.
3. **Offline GRPO.** r32, lr 3e-5, no KL, 300 steps (checkpoint 200 kept, chosen on validation), on 1,940 groups
   sampled from stage 2: first replies (zoom or answer, each scored by the answer it led to) and answers after a
   zoom. Reward: the IoU of the evidence box with a true box in the frame it names, with species credit on identify
   questions, minus 0.05 per zoom.

## Results

Event log, PorchEye test set, 733 clips, 3 seeds, temperature 0.6:

| Metric | Qwen3.5-9B | PorchEye |
|---|---|---|
| Event F1 | 0.797 ± 0.004 | 0.9828 ± 0.0014 |
| Event recall | 0.809 | 0.9767 |
| False alarms on quiet clips | 24.2% | 0.4% |
| Start-time error | 1.19 s | 0.275 s |
| Questions answered correctly | 85.4% | 97.1% |
| Valid JSON | 99.1% | 100% |

Find and show, PorchEye find test set, 504 requests from 402 clips, 3 seeds:

| Metric | Qwen3.5-9B | PorchEye |
|---|---|---|
| Box hit (IoU at least 0.5, right frame) | 0.213 | 0.529 |
| Mean IoU | 0.279 | 0.515 |
| Species right | 0.539 | 0.818 |
| Correct "not visible" | 0.885 | 1.000 |
| Box hit on targets under 1% of the frame | 0.039 | 0.186 |

General check, 300 items each: MMStar 0.633 → 0.6267, MMLU-Pro 0.523 → 0.510.

## Limits

- The training images are synthetic doorsteps, camera traps and campus cameras, not real doorbell footage. Many
  synthetic clips show the same person in different clothes from frame to frame, since each frame is a separate image
  edit.
- On the find task, GRPO improved camera-trap and synthetic clips over the find SFT stage and lowered MEVA (box hit
  0.473 → 0.358), and small-target hits fell from 0.312 to 0.186.
- Ground-truth boxes of synthetic clips are the pixels each edit changed, so they can be loose around a person.
