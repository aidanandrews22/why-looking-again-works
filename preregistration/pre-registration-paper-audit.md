# Pre-Registration: Pixels, Scaffold, or Grounder? A Causal Audit of Training-Free Visual Tool Use

Date: 2026-10-30. Final version 2026-11-05.

Status: FINAL. Aidan approved the design, models and caps on 2026-11-05 (relayed by research-a2; decision log, 2026-11-05).
- Revised 2026-11-01: falsification rules for H8, H9 and H11, and H11's concentration test, from research-a2's rule review.
- Revised 2026-11-05, per Aidan's approval:
  - Qwen3.8-27B added as a second planner, and Qwen3-VL-8B-Instruct as a second grounder;
  - H10 redesigned as four zoomed tiles;
  - new H13 (the planner's visual budget);
  - ZoomBench's own letter instruction appended to the multiple-choice items that lack it;
  - ZoomBench item 477 excluded (invalid gold);
  - corrected budget and caps.

Benchmark facts come from `benchmark-facts.md` (2026-10-30). Nothing runs until a dry lock is built and its digest recorded, and a smoke gate passes. Lock: `output/paper_audit_lock_20261105`, digest `1ce867fd38fc738c003ba2492320478eacb96d02d25fbc2cf0ed87a6b1125aa5`.

## 1. Question

When a training-free pipeline has a planner VLM ask a separate grounding model for a crop, what carries any accuracy gain?

- (a) The returned pixels.
- (b) The tool-call text scaffold: the planner's own localization query.
- (c) Text leaked from the grounder: its label or box.
- (d) Generic extra resolution or compute.

Does the answer hold across benchmarks, planners and grounders? And does it depend on how many pixels the planner sees?

**Study 1 (done, 2026-10-26).** For one pipeline (Gemma-4-31B planner, Qwen2.5-VL-7B grounder), on 85 unseen V\* local-attribute items, the answer was (a):
- Selected-crop pixels beat duplicate-full, shifted, and black replays by 26–33 points.
- The extra turn, duplicate inspection, generic zoom, and an empty image slot added nothing.
- Relative-position items showed no effect.

Gemma sees every image at 280 visual tokens, about 0.65 MP (`model-landscape.md` §2). Study 1's crop may therefore partly restore resolution that Gemma threw away. H13 tests this.

**Why it matters.** The August–September 2026 audits of *trained* single-model tool loops found the opposite:
- TextCall (arXiv:2608.09682): returned pixels are redundant, and the call-time text scaffold carries the signal.
- Illusion of Visual Tool-Use (arXiv:2608.06270): "calling without looking".

Fixed-prefix replay itself is published:
- Illusion's step-level Visual Evidence Gain swaps the real crop for a random crop.
- CounterCredit (arXiv:2609.22910) Tab. 9 uses cached first-call histories under no-call, random-patch, and real-crop returns.

Both study single trained models.

**What is new here:**
- a heterogeneous training-free planner+grounder pipeline;
- a duplicate-full-image return;
- grounder label-only and bbox-only leakage conditions inside the agent loop;
- oracle crops inside the replay;
- "zoom everywhere" (four zoomed tiles) against "choose a region";
- the same protocol across two local planners with very different visual budgets, plus a frontier planner, and across two grounders.

Illusion argues that replay leaks. Our replay freezes only the history before the tool call, and the paper must say so.

Positive and negative outcomes are both publishable; the paper reports whichever occurs.

## 2. Hypotheses

Confidences are working weights before the run. H7–H11 are decided per planner × benchmark × grounder cell. The primary cells use the primary grounder, Qwen2.5-VL-7B. Cells under Qwen3-VL-8B are a registered robustness replication (§5).

- **H7: Pixel causality generalizes.** On ZoomBench, for each planner, selected-crop replay beats duplicate-full, shifted, and black replays by ≥ 5 points. Confidence 0.6. Falsified for a planner if selected is nonpositive against any of them with CI upper bound ≤ 0.
- **H8: The scaffold alone does not recover the gain.** Call-but-no-return keeps the planner's query in the tool-call arguments and returns `[Image output skipped]` (TextCall's wording) with no image.
  - Prediction: it stays within ±3 points of direct, and selected beats it by ≥ 5. Confidence 0.55.
  - Falsified if scaffold_only beats direct by the support rule, or is within ±3 of selected; inconclusive otherwise.
  - Risk: the planner's query often names the attribute ("the blue glove"), so the scaffold can carry the planner's first-look belief. This is reported as a limitation, not resolved.
- **H9: Grounder text leaks the answer.**
  - Label-only (`Detector label: <label>.`, no image) beats direct by ≥ 5 points on items where the label contains the gold option text or number, and is within ±3 of direct elsewhere. Confidence 0.5. Falsified if label-only is within ±3 of direct inside the leakage stratum.
  - Bbox-only (`Detector bbox: <x1,y1,x2,y2>.`, no image) is reported alongside. It is the analog of TextCall's coordinate component, carried here from grounder to planner.
- **H10: Choosing a region beats zooming everywhere.** The tool return holds the full image as a 2×2 grid of four zoomed tiles, row-major. Each tile goes through the selected crop's pad/upscale pipeline (`crop_roi`), so every tile is zoomed like the selected crop. Selected crop beats the four tiles by ≥ 5 points. Confidence 0.55. Falsified if the tiles match selected within ±3.
- **H11: Localization error is the binding constraint.** Oracle-crop replay (ground-truth box through `crop_roi`) beats selected-crop replay by ≥ 5 points. Confidence 0.5. ZoomBench reports frontier models gain about 20 points from ground-truth crops over the full image (Tab. 7), so the oracle ceiling is informative.
  - The gap must also concentrate where the selected box misses the ground-truth box (IoU < 0.1). This is tested as a difference-in-differences of (oracle − selected) between IoU < 0.1 and IoU ≥ 0.1 items, with CI lower bound > 0.
  - Support needs both clauses.
  - Falsified if oracle is within ±3 of selected.
- **H12: The effect is local.** On TreeBench, the selected − full gap is larger on single-box items than on multi-box items (difference-in-differences CI lower bound > 0). This replicates Study 1's attribute vs relative-position split.
- **H13: The planner's visual budget moderates the crop effect.** Prediction: the selected − full gap is smaller for Qwen3.8-27B than for Gemma-4-31B. Qwen3.8 sees images natively up to 4.19 MP; Gemma sees 280 tokens. Confidence 0.6. Published evidence points this way: a training-free re-look crop gains about 3 points for the largest-budget family against about 7 for Gemma-4-12B (Attention Sinks, arXiv:2610.15855 §5).
  - **Estimand:** on ZoomBench, primary grounder, over items both planners have, the paired difference-in-differences DiD = [acc(selected) − acc(full)]\_Gemma − [acc(selected) − acc(full)]\_Qwen3.8.
    - Intention-to-treat: an item whose localization failed counts as incorrect in both replays for that planner.
    - The CI is a paired percentile bootstrap over items (10,000 resamples).
  - **Supported:** DiD ≥ 5 points with CI lower bound > 0.
  - **Falsified:** DiD within ±3 points with the CI spanning 0 (no moderation), or CI upper bound < 0 (Qwen3.8 gains more).
  - **Inconclusive** otherwise.
  - H7 and H13 can both hold: the gap can be smaller for Qwen3.8 and still ≥ 5.
  - **Registered descriptive analyses:**
    - The same DiD for oracle − full. Both planners then see the same ground-truth crops, which removes the planners' different localizations from the contrast.
    - The selected − full DiD on TreeBench.
  - **Limitation:** the two planners also differ in family (Google vs Alibaba), generation and size, and Qwen3.8 shares its family with both grounders. H13 tests whether the pixel effect depends on the planner. Visual budget is the motivated explanation, not an isolated cause.

## 3. Conditions

Every frozen condition shares one localization turn per planner and item: planner query → grounder box. Every condition also shares Study 1's answer history:
- question + base image;
- one tool call;
- tool text;
- the condition's evidence.

Only the evidence (and, for scaffold conditions, the tool-call arguments and tool text) differs.

**Question text.** The parser does not map option text to letters (Study 1's rule). 488 of the 620 remaining ZoomBench MC queries end with its own line `Answer with the option's letter from the given choices.`; the other 132, and every TreeBench item (whose official layout has none), get the same line appended. ZoomBench counting queries already end with `Please answer using Arabic numerals.` and are unchanged. The same text goes to every planner and condition.

**Core conditions (every item):**

| Condition | Tool-call args | Tool text | Evidence image(s) |
|---|---|---|---|
| `selected_crop` | `{}` | `ROI image returned.` | grounder crop |
| `full_image` | `{}` | `ROI image returned.` | full image, letterboxed to crop dims |
| `shifted_crop` | `{}` | `ROI image returned.` | same-size crop, IoU ≤ 0.10 |
| `black_crop` | `{}` | `ROI image returned.` | black, crop dims |
| `zoomed_tiles` | `{}` | `ROI image returned.` | four images: the 2×2 grid tiles of the full image, row-major, each through `crop_roi` |
| `oracle_crop` | `{}` | `ROI image returned.` | ground-truth box (TreeBench: union of `target_instances`) via `crop_roi` |
| `scaffold_only` | planner's query | `[Image output skipped]` | none |
| `label_only` | `{}` | `Detector label: <label>.` | none |
| `bbox_only` | `{}` | `Detector bbox: <bbox>.` | none |
| `direct_one_turn` | n/a | n/a | n/a |
| `direct_sc3` | n/a | n/a | n/a: 3 samples at T = 0.7, majority vote, ties go to the first sample |

The tool text stays `ROI image returned.` for the four tiles, so that only the evidence differs between image conditions.

**Subset conditions (seeded 25% random subset, fixed in the lock; primary grounder only):**
- `scaffold_plus_crop`: the planner's query plus `ROI image returned.` plus the grounder crop. This is the natural, unredacted history.
- `end_to_end_single`: a natural `run_oas` single-pass crop-only run, the ecological reference.

**Second grounder (every item, every planner).** Qwen3-VL-8B grounds the planner's saved localization query, so the planner is not asked again. Only the four conditions whose evidence depends on the grounder's box are re-run: `selected_crop`, `shifted_crop`, `label_only`, `bbox_only`. The second grounder's cells reuse the planner's grounder-independent rows (`full_image`, `black_crop`, `zoomed_tiles`, `oracle_crop`, `scaffold_only`, direct, SC3). Their H9 and H11 covariates (label leakage, selected-box IoU) come from the second grounder's box.

Full, black and oracle are letterboxed to the selected crop's dimensions. `crop_roi` upscales every crop to a square of the image's shorter side unless the padded box is larger, so those dimensions almost always coincide across grounders. The rate at which they differ is reported.

**References (every item, per grounder):** `grounder_alone`, the grounder answering directly on GPU 1.

**Planners:**
- **Gemma-4-31B (primary).** Local, pinned as in Study 1 (ExLlamaV3 v0.0.29, 5.0 bpw, thinking on, 280 visual tokens per image).
- **Qwen3.8-27B.**
  - Local `turboderp/Qwen3.8-27B-exl3` 5.0 bpw, revision `a35e75a7`, the same quantizer and bpw as Gemma.
  - Served by `qwen_server.py` in a separate ExLlamaV3 v1.6.6 env (`qwen38`). Gemma's env stays pinned.
  - Thinking on at `reasoning_effort = medium`, chosen to match Luna. The calibration below measured its cost.
  - `preserve_thinking = False`.
  - Per-image pixel cap `max_pixels` = 4,194,304 (2048²), locked. ZoomBench's median image (2250 × 1500) and its crops are seen at native resolution.
  - Context 32,768 tokens, which fits five capped images plus the 8,192-token answer.
  - Thinking is split out at `</think>`, and tool calls are Qwen's XML format.
  - Greedy decoding except SC3, as for Gemma. Qwen recommends sampling in thinking mode; greedy is kept for comparability, and loops are caught by the server's loop detector and scored as truncations.
- **GPT-6 Luna (frontier).** Called through the OpenAI Responses API at `reasoning.effort = medium`: on Chat Completions, Luna calls functions only with reasoning off. It runs on Aidan's personal keys (Infisical `dev`) under a hard $60 cap enforced by the runner. Same prompts and tool schema; no native image tools.
  - **Disclosed deviations, found in the pre-lock smoke probe:**
    - Luna rejects `temperature` ("not supported with this model"). Its `direct_sc3` therefore takes 3 independent samples at the model's own default sampling, without a temperature or seed. SC3 feeds only the descriptive equal-budget comparison.
    - Luna rejects images over 30,000 patches of 32 px. Any such image is downscaled, keeping its aspect ratio, to fit, for Luna only, and counted in each outcome (`resized_images`). This applies to one item: zoombench:590 (12,500 × 5,000), including its zoomed tiles and its `end_to_end_single` run.

**Grounders:**
- **Qwen2.5-VL-7B (primary).** Pinned at `cc594898`, absolute-pixel boxes, `max_pixels` 12,845,056.
- **Qwen3-VL-8B-Instruct.** Pinned at `0c351dd0`, 0–1000 relative boxes, `max_pixels` 16,777,216 (its processor default), resized on its own 16-px patch grid. Pre-lock check on 20 spent V\* targets: mean IoU 0.69, against 0.70 for Qwen2.5-VL (decision log, 2026-11-05).

**Token cap:** 8,192, matched across conditions and planners. Study 1's 4,096 cap truncated 33 of 815 answers mid-thought, 13 of them direct.

**Template property, disclosed.** Qwen3.8's chat template drops the empty thinking block from an assistant turn only when a later user query follows it. In image conditions the evidence image is that later user turn. In text-only conditions (scaffold, label, bbox) no user turn follows, so the tool-call turn keeps an empty `<think></think>`. This follows the model's own template, and Gemma's template has no such branch.

**Infrastructure changes from Study 1** (disclosed; verified in smoke):
- The Gemma server's `MAX_SEQ_LEN` rises from 10,240 to 16,384, so an 8,192-token answer fits after the prompt; Gemma's five 280-token images fit easily.
- Both local servers sample only when a request sets `temperature` (SC3), with a fixed seed. The smoke gate checks the sampler.
- The grounders' `max_pixels` are set explicitly to their processor defaults (above). ZoomBench images up to 12,500 × 5,760 are resized to that budget.
- The smoke test runs the largest image of each benchmark (plus the largest counting item) through every planner and grounder, and checks VRAM headroom (≥ 1 GiB) with the planner server and grounder both resident.

## 4. Benchmarks

**Primary: ZoomBench** (`inclusionAI/ZoomBench`, sha `b788097e`, Apache-2.0).
- 844 of 845 items. Item 477 (id `2e030406…`) is excluded before any run: its gold label is D, but it has only options A and B.
  - 620 multiple choice, scored by leading option;
  - 224 integer counting items, scored by leading integer with exact match.
- One ground-truth `bbox` per item, clipped to the image. Oracle crops are built from `bbox`, not `crop_image`, which is inconsistently upscaled.
- Target area: median 3.9% of the image.
- The primary estimand pools both formats. MC and counting results are reported separately as descriptive.
- Powered for ≥ 10-point effects under Holm (about 330 items needed) and close to powered for 5-point effects.

**Secondary: TreeBench** (`HaochenWang/TreeBench`, sha `a4eb437a`, Apache-2.0).
- 337 items: all 405 minus the 68 `Perception/OCR` items, whose question is rendered into the image. The OCR items are excluded now, before any run.
- Prompt layout follows the official `inference_treebench.py` (`question + " Options:\n" + options`), plus the letter instruction (§3).
- Strata, fixed from metadata: single-box (`len(target_instances) == 1`) vs multi-box.
- Descriptive only for effects under 10 points.

**Not used:**
- V\*: fully spent; Study 1 is reported as-is. Spent V\* items are used only for pre-lock calibration and grounder checks, never as evidence.
- HR-Bench: no released boxes, and its images are centered on targets, which biases the shifted and tile controls.
- MME-RealWorld: no boxes.
- VisualNeedle: data unreleased.

**Data terms.** SA-1B images in both benchmarks are under research-only upstream terms. This is fine for a research paper; we redistribute no images.

## 5. Analysis

**Primary estimand.** Paired item-level accuracy differences per planner × benchmark × grounder.

**Tests.**
- Exact McNemar.
- Paired percentile bootstrap, 10,000 resamples.
- Study 1's parser: leading option letter (restricted to the item's letters) or leading integer; thought-channel text rejected; a tool call emitted instead of an answer counts as unparseable.
- Intention-to-treat: localization and answer failures are scored incorrect. Infrastructure outages are re-run and disclosed, with a sensitivity analysis as in Study 1. If the planner issued no query, the second grounder has nothing to ground, and its conditions score incorrect.

**Holm families**, each corrected within planner × benchmark × grounder:
- H7: selected vs full, shifted, black.
- H8: scaffold_only vs direct and vs selected.
- H9: label_only vs direct within the leakage stratum; bbox_only vs direct.
- H10: selected vs zoomed_tiles.
- H11: oracle vs selected. The IoU difference-in-differences is a CI criterion, like H12.
- H12 (TreeBench): the single- vs multi-box difference-in-differences.
- H13 is one cross-planner CI criterion (§2), outside the Holm families.

**Primary vs robustness cells.** Conclusions about H7–H12 come from the primary-grounder cells. The Qwen3-VL-8B cells apply the same rules and are reported as a robustness replication. A verdict "holds across grounders" only if both cells agree.

**Decision thresholds** (as in Study 1):
- Support: ≥ 5 points, CI lower bound > 0, adjusted p < 0.05.
- Equivalence: within ±3 points, with the CI spanning 0.

**Registered descriptive analyses:**
- accuracy conditional on parse;
- the rate of re-requesting a crop when the evidence is uninformative;
- grounder pass-through (pipeline vs `grounder_alone`), per grounder;
- selected-vs-oracle box IoU distribution, per grounder;
- label leakage rate, per grounder;
- end-to-end vs frozen drift (subset);
- cost and latency per condition;
- equal-budget comparison of `selected_crop` (2 planner calls + 1 grounder call) vs `direct_sc3` (3 planner calls);
- H13's descriptive DiDs (§2);
- Qwen3.8's per-image native-vs-resized rate (from the server's audit of original and processed sizes);
- the rate at which the second grounder's crop dimensions differ from the primary's.

## 6. Budget (approved 2026-11-05)

Items: 1,181 (844 + 337); subset 295 (211 + 84); smoke 2 (the largest ZoomBench image, which is also its largest counting item, and the largest TreeBench image).

**Planner calls, identical for each of the three planners:**
- Primary grounder: 1,181 × 14 + (295 + 2) × 3 + 2 × 14 = 17,453.
  - Per item, 14 calls: 1 localization + 9 replays + 1 direct + 3 self-consistency.
  - Subset and smoke items add `scaffold_plus_crop` and a 2-turn end-to-end run.
- Second grounder: (1,181 + 2) × 4 = 4,732.
- Total 22,185 calls per planner. The cap is 22,407 (+1% slack for disclosed outage re-runs).

**Grounder calls:**
- Per planner: 1,181 + 295 + 4 + 1,183 = 2,663, capped at 2,690.
- `grounder_alone`: 1,183 per grounder, capped at 1,195.
- Total about 10,400 grounder calls on the RTX 4090, a few GPU-hours. This corrects the draft's 2,364, which counted one planner and one grounder.

**GPU time:**
- **Gemma** (RTX 5090; ~10.3 s per call in Study 1, plus about 15% for the higher token cap): 22,185 × 11.8 s ≈ 73 GPU-hours. Cap 90 GPU-hours.
- **Qwen3.8** (RTX 5090, after Gemma).
  - Pre-lock calibration on 20 spent V\* items at medium effort (decision log, 2026-11-05) measured:
    - about 3 s per localization, direct and selected-crop call;
    - about 6 s per four-tile call;
    - 60–140 thinking-plus-answer tokens.
  - That gives ≈ 25 GPU-hours, but the pre-lock smoke probe's TreeBench item (the largest image) ran 15–100 s per call with 1–3k thinking tokens. With ~25 s per TreeBench call, the estimate is ≈ 70 GPU-hours. Cap 90 GPU-hours.
- **Grounders** (RTX 4090): about 5–8 GPU-hours.
- Total about 150 GPU-hours. The local-planner caps sum to 180, within the approved 120–200.

**GPT-6 Luna:**
- 22,185 calls at roughly 4–15k input tokens (2–5 images plus text) and 1–2k output tokens including reasoning.
- About $20–40.
- Hard cap $60, enforced by the runner. Before each call it reserves 50k input + 8,192 output tokens. `run_oas` end-to-end calls are charged at that reserve, about $5.4 in total.
- If the smoke run projects more than $60, the run stops and Aidan is told.

**Hard caps** fixed in the dry lock: planner calls per planner, grounder calls per planner, `grounder_alone` calls per grounder, GPU-hours per local planner, and dollars for Luna. The run stops at any cap.

**Scheduling:**
- Gemma on GPU 0 first, with the grounders on GPU 1.
- Then Qwen3.8 on GPU 0.
- Luna and `grounder_alone` whenever GPU 1 is free of a localization stage.
- Each stage runs in its own tmux window and is resumable.

## 7. Risks

- **Synthetic histories may not reflect natural behavior.** The `end_to_end_single` subset measures drift.
- **A frontier planner may treat synthetic tool histories differently.** Disclosed per planner. No planner or grounder is dropped after its results are seen.
- **The scaffold is confounded with the planner's first-look belief** (H8). Partly separated; stated as a limitation.
- **H13 is not a pure resolution manipulation.** The planners differ in family, generation and size as well as visual budget (§2). The oracle − full DiD removes localization differences, not model differences.
- **Qwen3.8 shares a family with both grounders.** This is a possible affinity between planner queries and grounder. It is disclosed, and the Gemma and Luna cells are unaffected.
- **Letter instruction.** It is the same for every planner and condition, but it is added to 132 ZoomBench items and to every TreeBench item. Results are not directly comparable to published leaderboard numbers.
- **ZoomBench questions were written by Gemini-2.5-Pro from the crops**, so phrasing may favor crop-level detail. This affects every condition equally; it limits how far the results transfer to natural questions, not the paired contrasts.
- **TreeBench is small and results vary by harness.** It stays secondary.
