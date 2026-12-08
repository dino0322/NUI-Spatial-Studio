# Generated hidden-space completion

New scenes run source reconstruction, then two novel-view masked diffusion passes at lateral offsets of ±0.22 times median depth. Known view pixels are preserved during compositing. An independent inverse-depth predictor is scale/shift aligned to observed geometry; candidate points that would replace source-visible surfaces are rejected. Original scene.ply remains untouched; scene-completed.ply is atomically published and served by the existing PLY endpoint. Invalid depth fits are recorded and skipped rather than injecting arbitrary geometry.

This provides plausible local disocclusion completion, not accurate hidden-world recovery, watertight geometry, or a 360° scene. Large rotations and areas outside both added views can still show holes. The current SD1.5 checkpoint supports masked inpainting but is not a specialized inpainting model: https://huggingface.co/docs/diffusers/v0.31.0/en/api/pipelines/stable_diffusion/inpaint . Background texture and shape consistency remain imperfect. No additional training or external image upload is used.

## Validation — 2026-12-07

Snowy-street photo: 1,179,648 original Gaussians retained byte-for-byte, 54,656 generated Gaussians added, all parameters finite. At the two generated viewpoints, the CPU point-z-buffer diagnostic reported missing pixels 25,890 → 903 and 30,662 → 691. These are diagnostic coverage counts, not photorealism or geometric-accuracy scores; this diagnostic is not the app's full Gaussian rasterizer. The source-view diagnostic changed 240 of 196,604 known pixels (0.12%); center occlusion gating is not a guarantee of identical Gaussian footprints. Visual inspection confirmed coverage improvement with visible generated seams and remaining holes at other angles.

Artifacts: runs/completion-review/completion/{report.json,validation.json,comparison.jpg}. The same completed PLY was copied to the original snowy-street job; original files preserved. Other existing jobs need regeneration to add hidden-space completion.

## Buffered transition

Before enabling pinch and showing the ready check, the app fetches/parses the full PLY, uploads textures, awaits the first sort, and renders two hidden warm-up frames. Pinch deployment only reveals this prepared viewer. Particle motion runs on a ~60 Hz budget, full splat rendering on ~30 Hz; hidden particle work is skipped. Transition is 650 ms, buffered scene reveal at 700 ms, with a 220 ms opacity fade. This moves loading waits into the preparation stage; it does not make inference instantaneous. Browser verification loaded and displayed the completed scene without console errors. Live camera frame-time benchmarks are still pending.

## Extended coverage update — 2026-12-07

Default completion now uses 15 views: near and far lateral views, wider FOV, horizontal canvas extension, and zoom-out views. Original-source CLIP selection conditions place/weather/light before generation. Initial unconditioned trials grew inappropriate green grass in the winter scene; that result was not deployed. Source conditions selected snowy winter city at night. Full generation takes longer than the earlier two-pass version; UI shows per-view progress.

Final snowy-street artifact: runs/completion-wide-context. Added 757,304 Gaussians; original 1,179,648 retained exactly; all exported values finite. Fixed 1.8-aspect CPU point-projection diagnostic at left/front/right/zoom-out reports 99.96%, 100%, 99.73%, 99.995% coverage versus 53.56%, 58.96%, 48.10%, 36.05% in the original two-pass version. These are coverage diagnostics, not full renderer alpha coverage or geometry accuracy. Earlier 11-view output was checked in the actual viewer; final 15-view browser recheck was blocked by browser availability. Generated seams, shape distortion and view inconsistency remain; this is not a complete or accurate 360° environment.

Matching existing scenes were upgraded only after byte-identical base PLY verification. Their prior completion is preserved as scene-completed-v1.ply. See completion/applied.json for affected IDs. Restart the app to load changed code; reopen a saved scene to use its new PLY. New uploads use the expanded pipeline.

## Adaptive completion and planar geometry update

The default budget is now **25 total viewpoints**: the existing 15 seed views plus at most 10 adaptive passes. After seed views, rendered coverage is remeasured; directions with the largest missing fraction and connected hole are prioritized. A direction is retried at most twice. Depth-fit failure or insufficient context selects a bridge viewpoint with half the lateral/backward displacement and reduced FOV widening. The original depth acceptance and source occlusion gate are unchanged. Filled directions stop early; direct retries without >=0.1 percentage-point coverage gain are not repeated. Coverage below0.5% missing is considered sufficient for this heuristic, not a perfect 360° reconstruction guarantee.

`complete_scene(..., max_views=25)` controls the cap (1–25). Explicit custom `view_specs` without a cap retain their original length, useful for diagnostics. Reports include `max_views`, per-pass `adaptive/parent/bridge`, coverage before the adaptive stage, and final coverage. The UI displays a progress bar instead of pass counters, with Korean stage descriptions. View generation uses completed-pass progress; unknown-duration preparation stages use an indeterminate bar. This is stage progress, not estimated remaining time.

A local inverse-depth plane fit extends confidently flat known regions a short distance into missing areas. Fits require at least80 known samples, median relative residual<=1%, p90<=2.5%, limited depth spread, extrapolation<=24pixels, and agreement within15% of the predicted depth. Accepted fits blend75% plane/25% predicted depth in generated areas only. Sharp depth boundaries are excluded from fitting. Splats at >8% neighboring depth jumps use a smaller footprint (0.3pixel rather than0.65) to reduce cross-surface streaks. This is geometric regularization, not semantic wall/floor detection or a guarantee of straight architectural lines.

The learned residual transfer now defaults to **100%** (`NUI_SPATIAL_STRENGTH=1.0`) at the user's request. Existing residual clamps remain (RGB±0.15, log-depth±0.2), and original observed pixels/vertices remain intact. `NUI_SPATIAL_REFINEMENT=0` disables the learned component. Existing completed scenes are not silently rebuilt. Restart the backend/app before generating new scenes. More adaptive passes may increase total generation time; the budget is a maximum, not a required25 iterations.

Validation: 13 geometry/refinement regression tests passed. An isolated real scene copy with two seed views and two adaptive passes reduced the far-right probe's missing fraction from8.24% after seed passes to0.72%; the original vertex prefix was byte-identical and all final vertex fields finite. Local plane fits adjusted3,976 generated pixels across the two seed views. This is one-scene coverage evidence, not a claim of architectural accuracy or a full25-view performance benchmark. Diagnostic artifacts: `runs/adaptive-geometry-review/completion/report.json`.

## Source-anchored generation review

Report version 5 uses the existing local Depth ControlNet with source-anchored RGB and inverse depth (inpaint strength 0.7, guidance 3.5, control scale 0.85). Original projected pixels take precedence over generated context; original depth anchors alignment. At least 10% original depth support is required. Missing guide depth is nearest-surface extrapolation, not recovered ground truth. The existing v1 spatial checkpoint `checkpoints/spatial-completion/best.pt` (step 100) remains in use at strength 1.0; v2 is not deployed.

A local DINO source-patch similarity gate checks up to four generated-region crops against the source and its quadrants, requiring cosine similarity >=0.55. This uncalibrated heuristic can reject useful views or miss semantic errors, and does not prove geometry or scene identity. Rejected views add no points.

Real two-view snowy-street review completed in `runs/source-guided-review`: both views were rejected and no points were added. The wide-left candidate still invented a facade and distorted the lower floor. Therefore generation quality is not considered solved. The gate accepted the source-image control and rejected old generated and unrelated contact-sheet controls; these few examples are not a general accuracy benchmark. Candidate images remain under each completion view for inspection.

## Current rollback and coverage handling

At the user's request, version 6 restores the prior SD1.5 inpaint pipeline with strength 1.0 and guidance 5.0; Depth ControlNet and nearest-source-filled generation inputs are disabled. The v1 spatial best.pt remains unchanged.

Coverage handling now scores all 3x3 tiles containing missing pixels at the same 0.55 similarity threshold. Only explicitly passing regions may produce new vertices, with a two-pixel boundary buffer. A rejected tile no longer discards every other region of that view. The second failed-view bridge moves closer again instead of repeating identical camera settings. Depth fitting and occlusion criteria remain intact.

The display uses cover framing with slight overscan (edges may be cropped), while retaining the complete original preview on the left. This reduces outer margins; it does not create unseen geometry. Nineteen regression tests pass. Rechecking three rejected recent candidates still yielded zero accepted pixels, so regional acceptance alone has not demonstrated a real coverage gain on these candidates. The restored generator requires a new generation to assess visual quality.
