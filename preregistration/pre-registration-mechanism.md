# Pre-Registration (DRAFT): Why Do the Crop Pixels Matter? Resolution, Clutter, Attention, or Pointer

Date: 2026-11-08; frozen 2026-11-11. Status: FROZEN for the Part A lock, which records this file's sha256. Reviewed by research-a2 2026-11-08 (sequential-decomposition and transfer-limitation additions incorporated). Implementation amendments made before the lock are in §10. Nothing runs until a dry lock is built and its digest recorded and a smoke gate passes.

**Start-timing deviation (2026-11-11, disclosed).** This draft said Part A would start only after Study 2's main run was terminal. It starts earlier: Study 2's last stage (Luna's Qwen3-VL re-grounding pass) is API-only, and GPU 0 is free. That gate existed for GPU contention, not blindness. Study 2's `analyze` has still not been run, and Part A is locked before it runs. research-a2 suggested the change; Aidan's standing approval (2026-11-08) covers it.

**Blindness statement.** This design was fixed before any Study 2 accuracy outcome was computed or viewed. `analyze` has not been run, and no condition's accuracy has been tabulated for any planner. While monitoring Study 2, I saw only operational outcomes:
- parse and length-truncation rates;
- the per-condition count of unparseable re-request tool calls for Qwen3.8;
- for Gemma (seen 2026-11-10, after this design was drafted): per-condition counts of length-truncated answers and re-request tool calls, and total unparseable counts;
- planner-hours and spend;
- `grounder_alone` correct counts (515 and 506 of 1,181). These are the grounders answering directly, not a planner condition.

Disclosed in full here. Study 1's V\* results (selected crop +26–33 points over the replay controls, Gemma-4-31B) are known and motivate the study.

## 1. Question

Study 1 showed, and Study 2 tests across planners, that the selected crop's pixels cause the accuracy gain. Study 3 asks why. There are four competing explanations for the oracle/selected-crop gain over the full image:

| # | Explanation | Mechanism |
|---|---|---|
| E1 | **Resolution / information** | The detail is not encoded in the full image at the planner's visual budget. Gemma-4-31B encodes every image at 280 soft tokens, about 0.65 MP (`model-landscape.md` §2). |
| E2 | **Clutter / interference** | The detail is encoded, but surrounding content competes with it, in the vision encoder or in the language model. |
| E3 | **Attention allocation** | The detail is encoded and survives context, but answer generation does not attend to it. |
| E4 | **Reference / pointer** | The crop disambiguates which object the question means. |

These are not exclusive. The estimands are the size of each component and how each depends on the planner's visual budget.

**Working claim, to be tested rather than assumed:** the reason the pixels matter depends on the visual budget. For low-budget planners it is information loss (E1). For high-budget planners it is interference, attention or reference (E2–E4).

**Two parts:**
- **A (black box):** new replay conditions on Study 2's frozen localization turns, for every planner. Gemma also runs at two budgets (280 and 1,120 tokens), so budget is manipulated within one model.
- **B (white box):** mechanism measurements and interventions on one open model in HF transformers (Qwen2.5-VL-7B), also at two budgets.

## 2. Design choices (key decisions)

1. **Evidence is built from the ground-truth box, not the grounder's box.** The history (the planner's own Study 2 localization turn: question + base image + its tool call) is frozen as in Study 2; only the evidence image changes.
   - **Reason:** every decomposition condition built on a missed box would remove or point away from the target. That would mix localization error (Study 2's H11) into every contrast. The ground-truth box also makes the evidence identical across planners, so budget contrasts compare like with like.
   - **Anchor:** Study 2's `oracle_crop` is the full-gain reference, and Study 2's `full_image` the no-gain reference. Both are reused, not re-run, for the planners and budgets Study 2 already covers.
   - The selected crop's gain is connected to the oracle's descriptively: on items where the selected padded box has IoU ≥ 0.5 with the oracle padded box, Study 2's selected and oracle crops show nearly the same pixels.
2. **"Target region" means the padded box** that `crop_roi` actually shows: 20% expansion, squared (`roi.py:get_padded_roi_bbox`). Every condition shows, masks or points to exactly that region, so the oracle crop and its controls cover the same pixels. The oracle crop therefore keeps some local context; the study measures the removal of *surrounding* clutter, not all context.
3. **Within-model budget manipulation (Gemma at 280 vs 1,120 tokens).** H13 compares Gemma and Qwen3.8, which differ in family, size and generation as well as budget. Gemma 4 supports 70/140/280/560/1,120 tokens per image, and ExLlamaV3 v0.0.29 reads `max_soft_tokens` from `processor_config.json` (`model-landscape.md` §2). A Gemma@1120 arm isolates budget.
   - The 1,120-token config lives in a copied model directory; the pinned snapshot is not edited.
   - It needs a VRAM smoke on the largest image.
   - Cross-planner contrasts (Qwen3.8, Luna) are replications that carry the model confound.
4. **Protocol identical to Study 2** in everything except the evidence image: prompts, tool text `ROI image returned.`, tool-call arguments `{}`, greedy decoding, the 8,192-token cap, the parser and ITT.
   - Gemma keeps no loop stop. Its greedy repetition loops (3–9% of rows reach the token cap) count as incorrect, as in Study 2, so that Study 2's anchors stay comparable.
   - The rate of length-truncated rows is reported per condition. If it differs by condition, accuracy conditional on parse is reported alongside.
5. **ZoomBench only** (843–844 items, Study 2's lock).
   - **Excluded:** TreeBench. Its multi-box targets make masking and pointing ambiguous (a union box covers unrelated content), and it is small.
   - Counting items (224) stay in the black-box study: they are local-detail tasks too, and the pooled estimand follows Study 2. MC and counting are reported separately.
   - The white-box study uses the 620 MC items only, because it reads an answer from letter logits.
6. **No grounder is needed in Study 3.** Everything is built from ground-truth boxes. GPU plan (agreed with Aidan 2026-11-10): the planner replays (Gemma@280, Gemma@1120, Qwen3.8) run on GPU 0 exclusively. The white-box study runs on GPU 1 in a slot from the shared GPU 1 queue that research-a2 manages.

## 3. Part A: black-box conditions

All conditions share Study 2's answer history. Each condition's evidence is one or four images, at the oracle crop's dimensions (D × D, D = the image's shorter side when the padded box is smaller, as in `crop_roi`). Amended before the lock: an arm uses its Study 2 planner's evidence dimensions, so the new images match the reused anchors (§10.1).

**Anchors reused from Study 2 (Gemma@280, Qwen3.8, Luna):**
- `full_image`: full image letterboxed to D × D.
- `oracle_crop`: the padded ground-truth box through `crop_roi`.
- `direct_one_turn`.

**New conditions:**

| Condition | Evidence | Resolution of target | Surrounding clutter | Pointer |
|---|---|---|---|---|
| `crop_lowres` | `oracle_crop` resized down by factor *f* and back up to D × D (Lanczos both ways) | as in full image (Gemma@280) | removed | yes (implicit) |
| `masked_full` | `full_image` geometry; every pixel outside the padded box set to mid-gray (128,128,128) | as in full image | removed | yes (implicit) |
| `masked_full_blur` | as `masked_full`, but outside is Gaussian-blurred (σ = 2% of the image's longer side) | as in full image | removed, gist kept | yes (implicit) |
| `boxed_full` | `full_image` with the padded box outlined in red (255,0,0), stroke 0.5% of the longer side, min 3 px | as in full image | present | **explicit** |
| `distractor_set` | four images, each D × D: the oracle crop plus three same-size padded boxes from the same image (IoU ≤ 0.10 with the target and with each other) through `crop_roi`; target position seeded uniformly over the four slots | crop resolution | present (same-image distractors, across images) | none |
| `distractor_set_boxed` | as `distractor_set`, with a red frame on the target image's border | crop resolution | present | **explicit** |

**The degradation factor *f*.** It equalizes the target's pixel information with Gemma@280's encoding of `full_image`. Let *r*\_full and *r*\_crop be the linear scale from native pixels to Gemma@280's encoder input for the target in the two images. These are computed from Gemma's processor resize rule, evaluated on CPU in the `gemma` env at lock time. Then *f* = min(1, *r*\_full / *r*\_crop).
- The same `crop_lowres` image goes to every planner and budget. For Gemma@280 it is the planner-matched information control. For Gemma@1120, Qwen3.8 and Luna it is "Gemma@280's information, without clutter": a fixed stimulus across budgets.
- *f* is recorded per item. Items with *f* = 1 (the crop adds no resolution) are counted and reported.

**Distractor boxes** use Study 2's shift rule (same size, IoU ≤ 0.10, seeded) with seed 20261108 and the additional constraint that the boxes do not overlap each other. If no valid set exists, the item gets fewer distractors; the count is reported. Distractors are random same-size regions, not matched objects. Semantically matched distractors would need a detector, and the detector choice would itself become a confound. Disclosed.

**Considered and dropped:**
- HiDe's upscaled full image (the whole image enlarged until the target is crop-sized). Every arm here has a fixed pixel or token budget (Gemma 280/1,120 tokens; Qwen3.8's 4.19 MP cap; the white-box `max_pixels`), so the processor would undo the upscale. The condition would be a no-op by construction.
- Masked full with a semantic distractor (the outside replaced by another image's content). `distractor_set` already reintroduces same-image clutter at full resolution, and a foreign background adds a domain shift.
- Selected-box versions of every condition. Study 2 already measures selected vs oracle.

**Planner × budget arms:**

| Arm | Conditions run | Calls |
|---|---|---|
| Gemma@280 (Study 2 server) | 6 new | 844 × 6 = 5,064 |
| Gemma@1120 | 6 new + `full_image`, `oracle_crop`, `direct_one_turn` | 844 × 9 = 7,596 |
| Qwen3.8 (Study 2 server, 4.19 MP cap) | 6 new | 5,064 |
| Luna | 6 new | 5,064 |

Gemma@1120 reuses Gemma@280's frozen localization turn (the query text and tool call). Its base image is re-encoded at 1,120 tokens, which is part of the budget manipulation. Condition order is seeded per item (seed 20261109).

## 4. Hypotheses

Confidences are working weights. Thresholds are Study 2's:
- **Support:** ≥ 5 points, paired-bootstrap CI lower bound > 0, Holm-adjusted exact McNemar p < 0.05.
- **Equivalence:** within ±3 points with the CI spanning 0.
- **Inconclusive:** otherwise.

All contrasts are paired over items, within planner × budget, on ZoomBench.

**Black box (decided per planner × budget; Gemma@280 is primary):**
- **H14, information (E1).** `oracle_crop` − `crop_lowres` ≥ 5.
  - Prediction: supported for Gemma@280 (0.65), and smaller at Gemma@1120.
  - `crop_lowres` and the oracle crop differ only in pixel information: same layout, same context removal, same implicit pointer.
- **H15, clutter (E2).** `masked_full` − `boxed_full` ≥ 5. Both point to the target, at the full image's resolution; masking also removes the surround. Confidence 0.45.
  - High-resolution companion: `oracle_crop` − `distractor_set_boxed` ≥ 5. Both point and both keep crop resolution; the distractor set adds same-image clutter.
- **H16, pointer (E4).** `boxed_full` − `full_image` ≥ 5. Confidence 0.35.
  - High-resolution companion: `distractor_set_boxed` − `distractor_set`.
- **H17, compaction / token dilution.** `crop_lowres` − `masked_full`: the same pixel information and the same context removal, but the target fills the frame and so receives more visual tokens.
  - This is registered as a two-sided test. A positive value means that spreading the same information over more tokens helps, which is a token-allocation (E3-like) effect at the encoder input.
  - HiDe (arXiv:2510.00054, Tab. 3) finds compaction worth about 7 points beyond masking for Qwen2.5-VL-7B on V\*. There it is confounded with resolution; here the pixel information is held fixed.
- **H18, the budget moderates the mechanism (headline).** Within Gemma, budget DiDs: [contrast]\_280 − [contrast]\_1120.
  - **H18a:** the full gap (`oracle_crop` − `full_image`) shrinks with budget. DiD ≥ 5, CI lower bound > 0. Confidence 0.6.
  - **H18b:** the clutter and pointer contrasts (H15, H16) do *not* shrink: their DiDs are ≤ 0 or within ±3. Confidence 0.4.
  - **H18c, which component dominates at each budget.** At Gemma@280, H14 ≥ the larger of H15 and H16; at Gemma@1120, the reverse. Each comparison is a paired CI on the difference of contrasts.
  - **Cross-planner replication (descriptive, model-confounded):** the same component contrasts for Qwen3.8 and Luna, and the Gemma@280 − Qwen3.8 DiDs (as H13).

**Decomposition (added 2026-11-08 at research-a2's review).** The black-box contrasts form a **sequential decomposition with an order fixed in advance**. It is not order-invariant: when factors interact, each share depends on the order in which the factors are added.

- **Primary ordering A** (at the full image's resolution until the last step): `full_image` → `boxed_full` (pointer) → `masked_full` (clutter, given pointer) → `crop_lowres` (compaction) → `oracle_crop` (information). The shares telescope to `oracle_crop` − `full_image`.
  - Pointer_A = H16.
  - Clutter_A = H15.
  - Resolution_A = compaction + information = `oracle_crop` − `masked_full`.
- **Second ordering B** (resolution first, using the crop-resolution conditions): `full_image` → `distractor_set` (resolution and compaction, clutter kept, no pointer) → `distractor_set_boxed` (pointer) → `oracle_crop` (clutter).
  - Pointer_B = the H16 companion.
  - Clutter_B = the H15 companion.
  - Resolution_B = `distractor_set` − `full_image`.
- **Agreement criterion** (per planner × budget, for the pointer and clutter shares):
  - The two orderings **agree** if Pointer_A and Pointer_B have the same sign, and the paired-bootstrap 95% CI of Pointer_A − Pointer_B includes 0. Likewise for clutter.
  - Where they agree, the share is reported as order-robust.
  - Where they disagree, ordering A's share is still the registered estimate, but it is reported as order-dependent (evidence of interaction), with both values.
  - Resolution_A vs Resolution_B is reported descriptively under the same criterion.
- **Shapley-style summary (descriptive):** the average of each factor's share over the two available orderings, with paired-bootstrap CIs. Two of the six possible orderings of three factors are available, so this is a partial Shapley average and is labelled as such.
- **Caveat:** ordering B's clutter is cross-image (three distractor images), while ordering A's is within-image surround. Disagreement can reflect that difference as well as interaction (§9).

**White box (Part B; Qwen2.5-VL-7B, at a low and a high budget):**
- **H19, information present at low budget.** Separates E1 from E2/E3 in one model. With the full image at the low budget, isolating the target's visual tokens in the LLM (attention-masking every other image token; §5 M2) recovers ≥ 50% of the `oracle_crop` − `full_image` gap.
  - Recovery ≥ 50% means the information is there and the surround interferes in the LLM (E2/E3).
  - Recovery ≤ 10% with `masked_full` input also ≤ 10% means the information is missing (E1).
  - Confidence 0.35 at the low budget, 0.55 at the high budget.
- **H20, attention is causal (E3).** On the unchanged full image, steering attention toward the target's visual tokens beats the same steering toward a shifted same-size region by ≥ 5 points. Confidence 0.35.
- **H21, interference is in the encoder or in the LLM (E2 localization).** Two quantities:
  - Encoder clutter: the gain from patching context-free target tokens (encoder outputs from the `masked_full` pass) into the full pass, minus the matched shifted-region patch.
  - LLM clutter: the gain from target-token isolation (M2) over full.
  - Descriptive, with CIs; no directional prediction.

## 5. Part B: white-box study

**Model.** `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898` (Study 2's primary grounder), in HF transformers, bf16, single image, single turn: question + image + the letter instruction. The answer is read as the argmax over the item's option letters at the first generated position.
- **Why this model:** visual tokens enter the LLM only at the input, which makes token-level isolation, patching and steering well defined. Qwen3-VL-8B's DeepStack injects visual features into several LLM layers, so every intervention would have to be repeated at each injection site.
- **Qwen3-VL-8B:** a registered exploratory replication of M1–M3 if time allows.
- **Qwen3.8-27B in 4-bit:** an exploratory extension only, if it fits the 5090 with eager attention at the high budget.
- **Why single-turn:** the mechanism question is how the model processes one image. The replay's base image and tool turn are constant across conditions, and the behavioral gate below checks that the crop effect exists in this format.

**Budgets** (`max_pixels`): low 0.65 MP, matching the pixel count of Gemma@280's encoder input; high 4.19 MP, matching Qwen3.8's lock. The token count differs from Gemma's at the same pixel count; information (pixels) is what is matched.

**Splits.** ZoomBench MC (620): a seeded 20% calibration split (seed 20261110) for layer, β and probe hyperparameters, and 80% for evaluation. All hypotheses are tested on the evaluation split.

**Gate G.** On the evaluation split at the low budget, `oracle_crop` − `full_image` ≥ 5 points with CI lower bound > 0 in this model. If G fails, H19–H21 at that budget are reported as descriptive only. G is checked at each budget separately.

**Conditions** (same images as Part A, single-image versions): `full_image` (native aspect, not letterboxed: single-turn has no crop-dims constraint), `oracle_crop`, `crop_lowres` (with *f* recomputed for this model's low budget), `masked_full`, `boxed_full`.

**Measurements and interventions (eval split, each budget):**
- **M1, attention enrichment (descriptive; ties to H3).** At the last prompt position (pre-answer), with layers swept rather than fixed (no universal layer exists: arXiv:2610.29241; prior work uses L15 for this model), per layer and head-averaged: the attention mass on target-region visual tokens divided by their share of all visual tokens. Reported for full, masked and boxed. In `full_image`, the per-item enrichment (mean over the calibration-chosen layers) is regressed on correctness, with AUC and CI.
- **Attention sinks are never removed.** The k = 8 visual tokens with the highest mean attention on the calibration split are identified per item and left unmasked and unsteered in M2–M4, and in their controls. Suppressing sinks alone costs 0.9–3.1 points (Thinking Once, arXiv:2607.27830, Fig. 4).
- **M2, target-token isolation (H19).** In the full pass, an attention mask blocks every text position from the image tokens outside the padded box, except the sinks. The encoding is unchanged, so the LLM sees the target tokens without the surround.
  - Control: the same isolation of a shifted same-size box (should fall toward chance).
- **M3, attention steering (H20).** Add +β to the pre-softmax attention logits from all text positions to the target's image tokens, in a contiguous layer window. The window and β are chosen on calibration from {middle third, last third, all} × {0.5, 1, 2, 4}.
  - Control: identical steering toward a shifted same-size box (IoU ≤ 0.10, seed 20261111).
  - Also reported: the fraction of the `oracle_crop` − `full_image` gap recovered.
- **M4, encoder patching (H21).** Replace the vision encoder's output tokens inside the padded box in the full pass with those from the `masked_full` pass (identical token grid).
  - Control: the shifted box, patched from a pass masked around the shifted box.
  - Exploratory: an LLM-residual layer sweep of the same patch, to locate where interference acts.
- **M5, rank readout of the target tokens (information presence).**
  - Method: VELens-style rank readout (Encoded but Unused, arXiv:2610.29241). Their rank probe beats trained classifiers (their Tab. 2), and it needs no fixed label set. Their released code is used if available; otherwise a logit lens through the final norm and LM head.
  - Measure: for each MC item and LLM layer, the rank of the gold option's first token among the item's option first tokens, read from the target-region visual tokens (best over tokens in the box).
  - Reported for full, oracle crop and masked, at both budgets, as the item-level "evidence-positive" rate against the chance rank.
  - Visual tokens cannot attend to the question, so this measures question-agnostic attribute evidence. That is the right quantity for E1.
  - **Stratification:** M3's steering effect is reported separately for evidence-positive and evidence-negative full-image errors. The information account (E1) predicts steering helps only evidence-positive items; Encoded but Unused §6.3 corrects 25.2% vs 12%.

## 6. Analysis

- **Tests:** exact McNemar and paired percentile bootstrap (10,000 resamples) over items, as in Study 2. Study 2's parser; ITT.
- **Holm families** (within planner × budget): {H14, H15, H15-companion, H16, H16-companion, H17}.
- **Outside the Holm families:** the H18 DiDs and H19–H21 are CI criteria, like H13.
- **Primary cells:** Gemma@280 and Gemma@1120. Qwen3.8 and Luna are replications.

**Registered descriptive analyses:**
- A component table per planner × budget: each contrast as a share of `oracle_crop` − `full_image`. Not forced to sum to 1; the remainder is reported.
- **Crop-rescued items:** items with Study 2's `oracle_crop` correct and `full_image` incorrect for that planner. Within them, the fraction rescued by each new condition. This conditions on anchor outcomes, so only new-vs-new contrasts are interpreted there.
- `masked_full` vs `masked_full_blur` (gist sensitivity).
- The distribution of *f*, and every H-contrast restricted to the items with the most degradation (*f* ≤ median).
- Per-condition length-truncation rate (Gemma's loops).
- Gemma@1120 vs Gemma@280 `direct_one_turn`: the effect of budget on the no-tool baseline.
- **Every contrast against the per-item information gap ρ** = native image pixels / the pixels the planner's encoder receives (The Answer Knows Where to Look, arXiv:2610.32664: the zoom gain rises with ρ). This is reported in ρ bins (< 2, 2–8, > 8) per planner × budget. It is the continuous version of the budget moderator, and it varies within as well as across planners.

## 7. Budget and schedule (after Study 2 is terminal)

| Arm | Calls | Estimate | Cap |
|---|---|---|---|
| Gemma@280 | 5,064 | ~20 s per call (Study 2 ZoomBench replays, loops included) ≈ 28 GPU-h | 40 GPU-h |
| Gemma@1120 | 7,596 | ~30 s per call, more prefill ≈ 63 GPU-h | 85 GPU-h |
| Qwen3.8 | 5,064 | ~8 s per call ≈ 11 GPU-h | 20 GPU-h |
| Luna | 5,064 | ~$1.3 per 1k calls in Study 2 ≈ $7 | $20 |
| White box (Qwen2.5-VL-7B, 4090) | ~620 × 9 passes × 2 budgets, plus calibration sweeps | ≈ 8–15 GPU-h | 25 GPU-h |
| **Total** | | **≈ 110–117 GPU-h and ≈ $7** | **170 GPU-h, $20** |

Standing approval from Aidan (2026-11-08, via research-a2) covers this. The estimates are recorded here and spend is reported at each stage. Smoke first: the Gemma@1120 VRAM check on the largest image, and the white-box gate pipeline on 10 spent V\* items.

## 8. Novelty (checked 2026-11-08)

Every paper below was opened in full text by a sub-agent; the PDFs are in `papers/`. I re-checked three load-bearing numbers in the PDF text: HiDe Tab. 11, Answer Knows §1, and Encoded but Unused's 70.0% and 25.2%.

| Paper | What it already does | Relation to this design |
|---|---|---|
| HiDe, arXiv:2510.00054 (Qwen2.5-VL-7B, InternVL3-8B; V\*) | Upscaling the whole image does not reproduce the zoom gain (§3.1, Fig. 3). Masking non-target regions at fixed resolution raises accuracy monotonically (Fig. 4L). Blank-token compaction is worth ~7 points (Tab. 3). **But** capping at 512 tokens drops V\* to 59.7 (Tab. 11). | "Clutter, not size" holds at native resolution only. `masked_full` replicates them. The budget × factor interaction is what reconciles HiDe with ViCrop. |
| Thinking Once, arXiv:2607.27830 | Oracle keep/remove of GT tokens by layer (Fig. 2). Masking is non-monotonic: masking down to the box alone hurts (Fig. 3). Sink suppression costs points (Fig. 4). GT-box enrichment by layer (App. F). It does **not** measure that evidence is encoded. | M1 replicates their enrichment. Sinks are protected. The padded box keeps a context ring. M5 supplies the missing "encoded" test. |
| ViCrop, arXiv:2502.17422 | GT crop *appended* to the image, on TextVQA only; accuracy rises with smaller boxes (Tab. 1). GT attention ratio > 1 whether right or wrong (Fig. 3). Low-resolution models. | Their "size is causal" conclusion has no clutter control. Every decomposition condition here is new relative to it. |
| VisLens, arXiv:2608.30705 | A lens readout of early visual tokens localizes the target. Crops that are too tight hurt (Tab. 7). | No overlap. It supports reading identity from visual tokens. |
| Beyond Visual Memory, arXiv:2606.01287 | Latent reasoning tokens, not crops. Image-free state injection; donor-adoption scoring for swaps. | Methodology only (patching controls). |
| Encoded but Unused, arXiv:2610.29241 | VELens rank probe on VAW attributes (not small-detail). 70.0% of Qwen2.5-VL errors are utilization failures (lower bound 61.0%). Raising attention to the GT box corrects 25.2% of evidence-positive vs 12% of evidence-negative errors. | The closest white-box precedent. M5 adopts their probe. H20 is a small-detail, shifted-box-controlled replication, not a new claim. |
| The Answer Knows Where to Look, arXiv:2610.32664 (Qwen3-VL, 98–784 tokens, text-rich) | The zoom gain rises with the information gap ρ: −1.3 to −3.6 points at ρ < 1.6, +10.3 to +15.1 at ρ > 18. Supervising attention to point degrades reading. | The budget moderation of the *total* gain is known. What is new is decomposing the gain by budget. ρ is now a registered descriptive moderator. |
| Seeing but Not Believing, arXiv:2510.17771 | Deep layers attend to evidence even when wrong. Softly darkening non-evidence (model-attention mask) helps 8 VLMs, including Gemma3. | A model-chosen version of `masked_full`. |
| Pay More Attention to Text, arXiv:2609.23495 | Rewriting questions into evidence specifications improves localization. | A language-side pointer; relates to E4 and Study 2's scaffold. |

**Novel here:**
- `crop_lowres` (pixels-per-object matched), `boxed_full`, and the distractor sets;
- patching of context-free target tokens into the cluttered pass;
- rank readout compared across full, crop and masked on high-resolution benchmarks;
- above all, the factorial decomposition crossed with a within-model budget manipulation, and replicated across three planners in a training-free tool pipeline.

**Replications, to be cited as such:** masking, GT attention enrichment, GT attention steering, and "encoded but unused" as a framing.

**Corrections to `benchmark-facts.md`:** ViCrop's oracle is TextVQA-only and appended, not swapped in. Thinking Once reports ZoomBench and TreeBench (ZwZ-7B only). The SEER Oracle-Marker as a `boxed_full` precedent is unverified.

## 9. Risks and limitations

- **Masking changes image statistics** (out-of-distribution gray fields). The blur variant tests gist sensitivity. `boxed_full` adds a drawn object.
- **Every context-removal condition also points.** E2 cannot be separated from E4 without a pointer-matched comparison, which is why H15 compares against `boxed_full`. The drawn box and the masked region are different kinds of pointer; disclosed.
- **`distractor_set` spreads clutter across images, not within one image.** Its clutter is cross-image competition; disclosed.
- **Budget is manipulated by Gemma's own token-budget setting.** This is the model's supported mechanism, but the 1,120-token arm may differ in other ways (longer prefill, more context for thinking loops). Truncation rates are reported.
- **Loops:** Gemma's greedy loops add ITT noise uniformly across conditions; they could interact with image token count. Per-condition truncation rates are reported.
- **White-box transfer is an assumption.** Qwen2.5-VL-7B is not one of the Study 2 planners (Gemma-4-31B, Qwen3.8-27B, Luna), and it runs single-turn. Gate G shows only that the same behavioral crop effect exists in this model. It does not show that the planners produce the effect by the same mechanism. Part A's black-box contrasts are the evidence about the planners; Part B is mechanism in one model, and the paper says so.
- **The decomposition is sequential, not order-invariant** (§4). Shares are reported with their ordering, the A/B agreement result and the two-ordering Shapley average.
- **The rank readout is question-agnostic.** It detects attribute evidence, not question-relevant use; that is intended for E1. A probe-negative result could also mean the lens fails to read the evidence.

## 10. Implementation amendments before the Part A lock (2026-11-11)

These were fixed while writing `aidan_vision/benchmarks/mechanism_audit.py`, before any Study 3 call and before Study 2's `analyze`. None used an accuracy.

1. **Evidence dimensions follow the reused anchors.** Study 2 sized every evidence image to the planner's own selected crop. On 92–102 of 844 items per planner, that size differs from the oracle crop's D × D. So that each new condition matches its planner's Study 2 `full_image` and `oracle_crop` anchors pixel for pixel, an arm uses its Study 2 planner's evidence size, not D × D. The images are therefore identical across planners in content but not always in size. The lock rebuilds both anchors and checks their hashes against Study 2's.
2. **History and intention-to-treat.** An arm takes its history from a Study 2 planner: Gemma@280 and Gemma@1120 from Gemma, Qwen3.8 from Qwen3.8, Luna from Luna. Where that planner's Study 2 localization failed, its anchors were scored incorrect without a call. Study 3's conditions are scored the same way, so the paired contrasts with the anchors stay intention-to-treat on both sides.
3. **f.** Every image of an item has the same dimensions, so the encoder's rescale cancels in f = r\_full / r\_crop. That leaves f = min(1, side of the padded box / longer side of the image). Gemma@280 encodes a square image at 768 × 768 and Gemma@1120 at 1,584 × 1,584 (ExLlamaV3 `get_aspect_ratio_preserving_size`, checked in the `gemma` env).
4. **Distractor rule.** Study 2's shift rule, applied in turn on its 33 × 33 placement grid. Each box minimizes its largest IoU with the ground-truth box and the boxes already chosen, picked at random (seed 20261108) among ties. The rule stops when that IoU would exceed 0.10. The target's slot is drawn from the same generator.
5. **Drawing.** `boxed_full`'s outline is drawn just outside the padded box, so the target's pixels are unchanged. `distractor_set_boxed`'s frame is drawn inward on the target image's border, with stroke max(3, 0.5% of D). The mask, blur and outline are applied to the native image, which is then letterboxed like `full_image`.
6. **Gemma@1120.** Served by the unchanged `gemma_server.py` on port 1236, from a separate Hugging Face cache (`output/models/gemma1120_hub`) whose snapshot links the pinned weights. Only `processor_config.json` (`max_soft_tokens` and `image_seq_length` set to 1120) and `config.json` (`vision_soft_tokens_per_image`) differ. Before each server start, a preflight in the `gemma` env records the budget the server will load, and the smoke gate requires it to be 1,120.
7. **Smoke rows.** Study 2's two ZoomBench smoke rows: the largest image and the largest counting image.
