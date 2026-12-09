---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
pipeline_tag: image-text-to-text
tags:
- halo-competition
- security-camera
- event-detection
datasets:
- Crashbandicoote2/porcheye-sft
---

# PorchEye: Qwen3.5-9B fine-tuned to log home-camera events

Made for the White Circle Halo Competition and trained with [Halo](https://github.com/whitecircle/halo).

Give it 8 to 16 keyframes from a fixed home or security camera, each preceded by its `[HH:MM:SS]` stamp. It writes
one JSON object: an event log, a one-sentence summary, and the answer to an optional question.

Event types: `person_arrives`, `person_leaves`, `package_delivered`, `package_picked_up`, `mail_delivered`,
`vehicle_arrives`, `vehicle_leaves`, `animal_passes`.

People are described by role and action only, never by identity. Use the instruction in
`porcheye/records.py` (`INSTRUCTION`) as the prompt; the model was trained on it.

## Training

- LoRA SFT (r64, all linear layers including the vision tower), 1 epoch, merged into the base.
- Data: 7,299 rows from 2,433 clips:
  - 1,400 synthetic doorstep scenes (Qwen-Image + Qwen-Image-Edit-2511)
  - 900 Caltech Camera Traps clips
  - 133 MEVA clips
- Hardware: one H100 on Modal.
- The checkpoint was chosen on validation.

## Results

PorchEye test set, 733 clips, 3 seeds, temperature 0.6:

| Metric | Qwen3.5-9B | PorchEye |
|---|---|---|
| Event F1 | 0.797 ± 0.004 | 0.952 ± 0.001 |
| False alarms on quiet clips | 24.2% | 0% |
| Start-time error | 1.19 s | 0.25 s |
| Questions answered correctly | 85.4% | 95.9% |
| Valid JSON | 99.1% | 100% |

General check, 300 items each: MMStar 0.633 → 0.663, MMLU-Pro 0.523 → 0.517.

## Limits

- **MEVA:** on MEVA test clips (real campus cameras), event F1 fell from 0.866 to 0.844.
- **Zoom:** the model does not use the zoom tool at eval time, although training rows demonstrate it.
- **Data:** the training images are synthetic doorsteps, camera traps and campus cameras, not real doorbell footage.
