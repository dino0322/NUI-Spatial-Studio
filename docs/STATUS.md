# Verification status — updated 2026-12-07

## Passed
- Existing conda cvmax26 integrated; Python 3.10.20 / torch 2.2.2 / torchvision 0.17.2 / numpy 1.26.4 / MediaPipe 0.10.14 preserved.
- Legacy NUI, SHARP, Diffusers, Transformers and PEFT import together.
- API unit tests: 4 passed; gesture tests: 3 passed; frontend production build passed.
- Depth Anything V2 Small real-image CPU inference: 512×384 depth PNG.
- SD1.5 Img2Img real-image CPU inference at 512×384.
- SD1.5 LoRA: 10 real 512×512 CPU backward/optimizer steps, finite losses/gradients, changed adapter parameters, safetensors save, reload and sample generation. Diagnostic adapter only.
- Depth ControlNet plus diagnostic LoRA inference passed.
- SHARP real-photo CPU inference: 1,179,648 Gaussians; finite standard PLY fields. Bound float32 opacity endpoints before logit export; geometry is not modified.
- Actual PLY loaded in the browser and mouse camera movement visually verified.
- 350 Commons source photos downloaded with per-file provenance; split 240 train / 30 val / 30 style test / 50 evaluation. Visual suitability pending.

## In progress / not yet validated
- Style dataset review and export are complete: 2,833 approved images (2,421 train / 280 val / 132 style_test). See DATA_REVIEW.md. Anime CC0 is excluded from this workflow.
- Independent SDXL teacher loaded on CPU; generation was interrupted because CPU execution had not completed its first denoising step while other inference was running. No synthetic result is claimed.
- SHARP diagnostic stylized-image CPU inference passed: 1,179,648 finite Gaussians. This does not validate final style quality or 3D accuracy.
- 300 approved synthetic pairs and 50-photo B0/B1/P0 evaluation are NOT complete. Public-data 1,500-step training and final adapter reload/generation are complete.
- MPS is unavailable inside this execution session; the user-terminal smoke verification below succeeded. Full training completed; see the 2026-12-07 verification below.
- Live webcam gesture performance, FPS and calibration need real device validation.
- Visibility-aware multiview metrics, user study, demo video and presentation are not implemented/completed.

## Artifacts
- runs/conda-smoke/: real original-photo Gaussian result and camera metadata.
- runs/depth-smoke/depth.png
- runs/style-smoke/: B0 and ControlNet diagnostic images.
- checkpoints/diagnostic-lora/smoke-report.json: measured training evidence.
- docs/assets.json: exact checkpoint and dataset revision/download status.
- docs/environment.json: observed conda device state.

The Anime option is now enabled because the trained final adapter is available. Diagnostic LoRA weights are never installed as the final style adapter.

## User terminal verification — 2026-12-06
- cvmax26 reports MPS available and finite MPS backward.
- Official LoRA smoke reached 10/10 optimizer steps at 512px, accumulation 8; checkpoint-10 and final adapter saved. All 256 adapter tensors finite and nonzero.
- Original command exited with an offline weight_name error during final reload, after training finished. Explicit safetensors filename fix applied; patch preserved in docs/diffusers-offline-lora.patch.
- Historical prepare selected 1,000 Storybook candidates; 203 were approved and preserved. The current approved export includes these 203 plus 2,630 additional images.

## Completed full additional-data review — 2026-12-06
- All 17,075 additional candidates screened; all 5,481 survivors inspected in detail. Final 2,630 approved after reviewed duplicate and native text checks.
- 14,445 rejected additional sources and thumbnails deleted in this review; 921 mixed temporary review sheets removed. Initial 1,125 removals bring total exclusions to 15,570 of 18,200 downloads.
- Existing 203 approved rows preserved unchanged. Final export: 2,833 images.
- Actual cvmax26 ImageFolder decoding, 512px tensor conversion and 77-token CLIP inputs passed for every exported image; matching hashes, zero exact duplicates and zero source groups crossing splits.
- ./train.sh full --dry-run passed. Full training is ready to start in the user terminal with ./train.sh full. It has not been started.
- Captions are automatic with sampled corrections; this is not a claim of exhaustive caption-level human verification. See DATA_REVIEW.md and training-data-preflight.json.

## Full training verification — 2026-12-07
- MPS resumed run reached 1,500 optimizer steps; checkpoints 250/500/750/1000/1250/1500 exist.
- Final adapter: 256 tensors, 1,594,368 parameters, all finite and nonzero. SHA-256 matches checkpoint-1500.
- TensorBoard has every optimizer step 1–1500 after reconciling resumed records. All losses finite; last loss 0.082715. First/last 100-step mean: 0.148499 / 0.141591. This is not proof of generalization or best checkpoint selection.
- Resumed text log is empty; completion evidence is saved weights and TensorBoard final test image.
- Independent fresh reload of the final adapter at scale 0.8 on MPS generated a 512×512, 30-step, seed-42 sample in 21.56 seconds. Visual inspection: coherent anime-style wooden room and windows; no blank/NaN output.
- Artifacts: runs/full-training-review/report.json, fresh-reload-sample.png, training-loss.png.
- UI simplified: photo upload automatically starts preparation; core controls only, contextual cancel/retry/reset, extra actions in •••. Build and eight gesture tests passed; saved-scene interaction verified in browser. Live-camera hand accuracy remains unverified.
