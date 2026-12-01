# Study 3 Part B (white box): implementation amendments before the Part B lock

Date: 2026-11-11. This file is a companion to `pre-registration-mechanism.md`. That file is frozen: Study 3 Part A's lock records its sha256, so it is not edited. The Part B lock records the sha256 of both files.

The rules below were fixed while writing `aidan_vision/benchmarks/mechanism_whitebox.py`.
- They were fixed before any Part B forward pass. Study 2's results were known by then: its `analyze` ran on 2026-11-11.
- No Part A accuracy had been computed or viewed. Part A is still running.
- No Qwen2.5-VL-7B accuracy on ZoomBench had been computed in this format. Study 2's `grounder_alone` used the grounder's free-text answer, and its counts are disclosed in the frozen prereg.

Each amendment resolves an ambiguity in §5, or something that cannot be implemented as written. Nothing else in §4–§6 changes.

## B1. Budgets and input

- **Budgets.** `max_pixels` is 645,120 at the low budget and 4,194,304 at the high one. The low budget is 280 × 48², Gemma@280's cap; §5's "0.65 MP" is this number rounded. The high budget is 2,048², Qwen3.8's lock. `min_pixels` stays at 3,136.
- **Resizing.** The processor's own `smart_resize` decides the encoded size. The smoke gate checks that the image grid equals `smart_resize` at both budgets.
- **Prompt.** One user turn, built with Qwen's chat template: the image, then the row's question, which ends with ZoomBench's letter instruction. The generation prompt is appended, with the template's default system turn.
- **Answer readout.** The answer is the argmax, over the item's option letters, of the next-token logits at the last position. One forward pass gives the answer, so every row parses.

## B2. Images

Single-image versions of Part A's images, built from the native image and not letterboxed:
- `full_image`: the native image.
- `oracle_crop`: `crop_roi` of the ground-truth box. This is a D × D image, the same one Part A uses.
- `masked_full` and `boxed_full`: Part A's definitions, at native size.
- `crop_lowres`: the oracle crop, resized down by *f* and back up to D × D with Lanczos both ways.
  - *f* = min(1, r_full / r_crop), at the low budget.
  - r_full is the linear scale from native pixels to the encoded full image: the square root of the encoded area over the native area.
  - r_crop is the target's scale in the encoded oracle crop: (D / padded side) × the encoded scale of the D × D image.
  - The same image is used at both budgets, as in Part A.
- `masked_shifted`: the image masked outside the shifted box. It exists only for M4's control.

## B3. Regions and the shifted control

- **Target tokens.** A visual token is a merged 28 × 28 cell of the encoded image. It is a target token when its centre lies inside the padded box, scaled to the encoded image. If no centre lies inside, the cell that contains the box's centre is used.
- **Shifted box.** Study 2's `shifted_bbox` rule applied to the padded box, with seed `20261111:<sample_id>`.
  - One shifted box serves M2, M3, M4 and M5.
  - Items without a valid shifted box (IoU > 0.10 everywhere) keep their condition passes but have no control. They are counted.

## B4. Sinks

§5 says sinks are "identified per item" and "on the calibration split", which conflict.
- **Rule.** Per item and budget, the sinks are the 8 visual tokens with the highest attention from the last prompt position, averaged over heads and layers, in that item's unmodified `full_image` pass.
- **The calibration split** is where we check that this protects what it should: the sinks' attention share is reported there.
- **Use.** In M2 and M3, sinks are neither blocked nor steered, for the target and the control alike.

## B5. Interventions

All three act on the language model only. "Text positions" means every position after the last image token.
- **M2, target isolation.** At every layer, an additive mask blocks text positions from image tokens outside the box, sinks excepted. The control does the same with the shifted box.
- **M3, steering.** +β is added to the attention logits from text positions to the target tokens, minus any sinks, in a layer window.
  - Qwen2.5-VL-7B has 28 layers, so the windows are: middle third = layers 9–17; last third = 18–27; all = 0–27.
  - The grid is 3 windows × β ∈ {0.5, 1, 2, 4}.
  - **Selection** happens per budget on the calibration split: the setting with the highest target-steered accuracy. Ties go to the earlier setting in the order middle, last, all, and then increasing β. The shifted control is not used in selection.
- **M4, encoder patching.** In the full pass, the image embeddings (merger outputs) at the target tokens are replaced with those from the `masked_full` pass, which has the same token grid. The control patches the shifted box's tokens from `masked_shifted`.
  - The registered exploratory LLM-residual sweep is not run in this lock. If it is run later, it will be labelled post hoc.

## B6. M1, attention enrichment

- **Definition.** Per layer, from the last prompt position, averaged over heads: the attention mass on target tokens over the mass on all visual tokens, divided by the target tokens' share of visual tokens. Computed for `full_image`, `masked_full` and `boxed_full`.
- **Calibration-chosen layers.** On calibration, the window (from B5's three) whose mean `full_image` enrichment best predicts correctness, by AUC.
- **Evaluation split.** AUC with a bootstrap CI.

## B7. M5, rank readout

§5's "rank of the gold option's first token" cannot work on ZoomBench: options often share their first tokens, such as text or digit strings that differ only at the end. The readout uses VELens's local evidence score (Encoded but Unused, arXiv:2610.29241, eq. 1), with distinguishing tokens.

- **Token sets.** An option's tokens are those of its text, tokenized with and without a leading space. Its distinguishing tokens are the ones that appear in no other option.
  - T+ = the gold option's distinguishing tokens.
  - T− = the union of the other options' distinguishing tokens.
  - Items with an empty T+ or T− are excluded from M5 and counted.
- **Local score.** For visual token k at layer l, the logit lens is the final norm, then the LM head restricted to T+ ∪ T−. Then s_l(k) is the fraction of T− tokens whose logit is below the best T+ logit, which equals VELens's rank comparison.
- **Region score.** S_l(region) = the maximum over the region's tokens ("best over tokens in the box"). For `oracle_crop` the region is the whole crop.
- **Item evidence score.** E = the mean of S_l(target) over a layer window. The window is chosen on calibration as the B5 window that maximizes the mean of E(target) − E(shifted) on `full_image`.
- **Evidence-positive.** E ≥ τ, where τ is the 95th percentile of E(shifted) on the calibration split, per budget. This is the empirical chance level that §5 calls "the chance rank".
- **Reported.** Per-layer mean S for target and shifted regions, for full, oracle and masked; evidence-positive rates; and §5's stratification of M3 among `full_image` errors.

## B8. Splits, gate and decisions

- **Splits.** The 620 ZoomBench MC items from Study 2's lock, sorted by sample id. `random.Random(20261110)` samples 124 (20%) for calibration; the other 496 are the evaluation split. Every hypothesis is tested on evaluation only.
- **Statistics.** As in Study 2: exact McNemar and a paired bootstrap with 10,000 resamples, using a new seed, 20261117.
- **Gate G**, per budget: `oracle_crop` − `full_image` ≥ 5 points with CI lower bound > 0. If it fails, H19–H21 at that budget are descriptive.
- **H19.** Recovery R = (iso − full) / (oracle − full), with a bootstrap CI over items.
  - Supported: R ≥ 0.5 and the CI of iso − full has lower bound > 0.
  - E1 reading: R ≤ 0.10 and R_masked = (masked − full) / (oracle − full) ≤ 0.10.
  - Inconclusive otherwise.
- **H20.** Steer(target) − steer(shifted) ≥ 5 with CI lower bound > 0 is supported. Within ±3 with the CI spanning 0 is equivalence (falsified). Inconclusive otherwise. The gap fraction recovered, (steer − full) / (oracle − full), is reported.
- **H21.** Descriptive:
  - encoder clutter = patch(target) − patch(shifted);
  - LLM clutter = iso − full;
  - each with a CI.

## B9. Smoke and gate

The smoke run uses 10 spent V\* items: the first 10 `direct_attributes` rows of Study 1's primary stratum. Their boxes come from V\*'s per-image JSON, converted from xywh. Both budgets are run.

The gate requires:
- every pass to complete;
- the grid to equal `smart_resize`;
- ≥ 1 target token per item;
- patching the full image's own embeddings to reproduce the unpatched logits (max absolute difference ≤ 1e-2);
- isolation to change the logits on every item, and steering on at least one item per budget;
  - Amended on 2026-11-11 after the first smoke run. On `vstar:34` at the low budget, the single target token at β = 1 moved the letter logits by less than bf16 resolution, so they came back identical.
  - That run was superseded: lock `20e99ece…` and its smoke run are kept under `superseded_20e99ece/`.
  - No calibration or evaluation pass had run.
- at least 1 GiB of free VRAM at the high budget's peak.

No accuracy is used.

## B10. Budget

There are 12 passes per evaluation item per budget: 5 conditions, 2 for M2, 2 for M3, 2 for M4, and 1 encoder-only pass. Calibration items add the 12-setting M3 grid. That is about 18,000 forward passes in total, projected at 3–6 GPU-h against §7's 25 GPU-h cap. It runs on GPU 1 (the RTX 4090) in research-a2's queue.
