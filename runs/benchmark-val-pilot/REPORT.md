# Validation pilot — 2026-12-07

3 validation photos (interior, architecture, mountain), seed 42; 9/9 image generations and metric evaluations completed. Not the held-out 50-image evaluation. No 3D reconstruction, multiview quality, FPS or gesture accuracy measured.

| Variant | CLIP style ↑ | DINO content ↑ | Depth Spearman ↑ |
|---|---:|---:|---:|
| B0 | 0.262 | 0.284 | 0.906 |
| B1 | 0.258 | 0.294 | 0.918 |
| P0 | 0.241 | 0.522 | 0.971 |

B0: base model; B1: base + trained LoRA; P0: LoRA + depth ControlNet. Scores are similarities/correlations, not accuracy percentages. CLIP is a prompt-dependent style proxy; depth uses an independent estimated-depth model, not ground-truth geometry. Timings include model loading and metric models and must not be presented as inference latency.

Conclusion: P0 improves average content/depth preservation in this small sample. B1 does not improve average CLIP style score over B0. Visual inspection shows major semantic drift: the mountain is replaced by buildings in all variants; the original castle is also substantially redesigned. Therefore training completion is verified, but quality is not accepted. A high depth correlation alone does not guarantee semantic preservation.

Next: use validation data to diagnose img2img strength/prompt and LoRA contribution; inspect the training distribution and teacher targets before further training. Fix the configuration before the untouched 50-photo final evaluation.

![Comparison](comparison.jpg)
