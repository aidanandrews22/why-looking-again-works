# Pre-Registration: Frozen-Replay Test of ROI Visual Evidence

Date: 2026-08-09

Status: approved by Aidan on 2026-10-25, together with the black-crop amendment in §8. The amendment was recorded before any frozen-replay model call.

## 1. Problem Framing

Question: Did the V* local-attribute signal arise from relevant pixels in the selected crop, or from an extra answer turn, duplicate visual inspection, generic zoom, prompt/interface differences, or favorable sampling?

Scope: a causal mechanism probe on the 161 V*Bench items not used in the completed cheap probe. It is not a paper-scale benchmark and cannot establish general visual-reasoning improvement or benefit from repeated crop refinement.

Primary population: the 85 previously unrun V* `direct_attributes` items at dataset rows 30-114. The 76 previously unrun `relative_position` items at rows 115-190 are a locked secondary/negative-control stratum. Rows 0-29 are excluded from all estimands because their outcomes were inspected.

Explore/exploit mode: exploration. The local-attribute signal is promising, but its causal mechanism is unresolved and the current adaptive condition almost never used multiple crops. A frozen-replay test is cheaper and more discriminating than a paper-scale benchmark or agriculture extension.

Success: relevant selected-crop pixels must beat both a duplicate full-image replay and a shifted same-size crop by at least 5 percentage points on the 85-item primary stratum, with bootstrap lower bounds above zero and Holm-adjusted exact McNemar p-values below 0.05.

## 2. Literature and Novelty

The retrieved nearest neighbors remain:

- ARGUS (`arXiv:2505.23766`; S2 `454284913b81f23cd86739b5e0896b0c325e2696`) for trained object-centric ROI re-encoding and visual chain of thought.
- V* (`arXiv:2312.14135`; S2 `c672ec79f55cef8f7a32cd8dddfa981b893f1567`) for inference-time guided visual search and the benchmark used here.
- Visual CoT (`arXiv:2403.16999`; S2 `ee8c1a46c90f1261c23479e15c6bed7f67ad8943`) for box-grounded intermediate reasoning.
- Look on Demand / CSMR (`arXiv:2605.28160`; S2 `7cafa7ef68fa42a6a3b4612758a5c684445aa689`) for language-model-scheduled visual evidence acquisition through a textualizing perception module.
- Beyond Visual Memory (`arXiv:2606.01287`; S2 `f52eaa224adf44654729537f09003ef8e964cc4d`) for the warning that formatting or boundary effects can masquerade as visual evidence.

Novelty differential: frozen image replay is an attribution test, not a new ROI method. It differs from the project's current end-to-end comparison by holding the answer history, tool marker, number of turns, and replay-image dimensions fixed while changing only the pixels returned as tool evidence. A positive result would validate the visual-evidence premise needed by the broader inference-time crop-only method. It would not establish novelty over ARGUS, V*, or CSMR and would not establish an iterative-refinement contribution.

Agriculture decision: no crop-disease data enters this gate. The agriculture case study is approved for design work only after selected crop pixels pass this general mechanism test. Application relevance does not repair an unproven mechanism.

## 3. Competing Hypotheses

Confidence values are working weights before this run and sum to one across the three explanations.

### H6a: Relevant Crop Pixels Cause the Signal

- Confidence: 0.50.
- Prediction: selected crop replay beats duplicate-full replay and shifted-crop replay by at least 5 points on unseen `direct_attributes`.
- Falsification observation: selected crop is nonpositive against either control and that contrast's 95% CI upper bound is at or below zero.

### H6b: A Nonspecific Intervention Causes the Signal

- Confidence: 0.30.
- Prediction: selected crop matches at least one replay control within 3 points, and that matched control outperforms the one-turn direct reference by at least 5 points. This covers duplicate inspection, extra reconsideration, generic zoom, or merely adding another image.
- Falsification observation: selected crop beats both replay controls by at least 5 points with bootstrap lower bounds above zero and Holm-adjusted McNemar p-values < 0.05.

### H6c: The Pilot Signal Does Not Reproduce

- Confidence: 0.20.
- Prediction: selected, duplicate-full, and shifted replay each remain within 3 points of direct, and selected crop does not beat either replay control.
- Falsification observation: any replay condition beats direct by at least 5 points with bootstrap lower bound above zero and its Holm-adjusted exact McNemar p < 0.05.

## 4. Experiment Design

### Dataset Lock

- Dataset: `craigwu/vstar_bench`, test split, exactly rows 30-190 in source order.
- Primary stratum: rows 30-114, `direct_attributes`, n = 85.
- Secondary stratum: rows 115-190, `relative_position`, n = 76.
- Before model access, persist questions, options, labels, source image paths, image SHA-256 values, row IDs, category counts, model revisions, condition matrix, and all randomization seeds in an immutable dry directory.
- Do not inspect any holdout answer outputs until all 161 sample-condition attempts are terminal and the intention-to-treat analysis rule is executable.

### Frozen Localization Stage

For each item, run one deterministic localization-policy turn using the pinned Gemma model and one deterministic Qwen detector call. The policy must issue exactly one common `extract_roi` tool call. Persist the private localization query, detector bbox, crop geometry, and selected crop, but expose none of the query, label, bbox, or detector text to the answer model.

The answer-stage history is synthesized identically for all replay conditions:

1. Original user question and base image.
2. One assistant function-call marker with arguments redacted to `{}` and no retained assistant reasoning text.
3. Generic tool text exactly `ROI image returned.` plus the condition-specific replay image.
4. One deterministic answer-model continuation.

If localization or crop construction fails, all three replay conditions for that item are recorded incorrect/unparseable with the same failure marker. The one-turn direct reference still runs. There is no conditional retry.

### Conditions

1. `selected_crop_replay`: the actual padded/upscaled Qwen-selected crop.
2. `full_image_replay`: the full base image aspect-preserved and letterboxed to exactly the selected replay image dimensions.
3. `shifted_crop_replay`: a same-image crop with the selected pre-padding width/height, deterministically shifted to minimize overlap with the selected box and constrained to IoU <= 0.10; then passed through the identical padding/upscale pipeline. If no same-image placement satisfies the bound, use the selected crop from the next item in a category-specific fixed cyclic derangement, letterboxed to the target dimensions. Lock and report the fallback indicator before answer calls.
4. `direct_one_turn`: the original base image and answer prompt with no synthetic tool history. This is a descriptive reference, not an equal-history primary comparator.

All replay answer requests use the same system prompt, message roles, answer model, token cap, image dimensions, and number of answer continuations. Condition order is balanced with a locked permutation seed `20260811`. Shifted-crop placement uses seed `20260810` and is locked before answer calls.

### Models and Seeds

- Answer/localization policy: `turboderp/gemma-4-31b-it-exl3`, revision `9a00242fde07fcfd67247c70db923640c83fcd86`, greedy/argmax, local only.
- Detector: `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, `do_sample=False`, local only.
- No API inference, training, fine-tuning, prompt tuning, or stochastic answer seeds.
- Bootstrap seed: `20260812`; 10,000 resamples.

### Scoring and Metrics

Primary accuracy parser: first reject any response containing a thought-channel marker; otherwise read a single option A-F only if it begins the response, optionally parenthesized or followed by `.` or `)`, and allow trailing choice text. Do not map free-form choice text to labels. Reject any response without a leading option. This rule is fixed because the completed pilot showed that bare-label-only scoring was a protocol failure on otherwise explicit selections.

Primary metrics:

- Paired item-level accuracy differences `selected_crop_replay - full_image_replay` and `selected_crop_replay - shifted_crop_replay` on the 85-item primary stratum.
- Exact two-sided McNemar tests for both contrasts with Holm correction.
- Paired percentile-bootstrap 95% CIs with 10,000 resamples.

Registered null-replication family:

- Replay-minus-direct contrasts for selected, duplicate-full, and shifted replay on the 85-item primary stratum.
- Exact two-sided McNemar tests with a separate three-test Holm correction and paired-bootstrap 95% CIs.

Secondary metrics:

- The same contrasts on `relative_position`, clearly labeled secondary.
- Difference-in-differences between category strata via category-stratified bootstrap.
- Parse rate, localization failure rate, answer failure rate, latency, answer turns, detector calls, selected/shifted box area, and selected-shifted IoU.
- Direct-reference contrasts cannot satisfy H6a; they are interpreted only in the registered H6b/H6c family.

No attention map, post hoc ambiguity split, answer-text rescue, or outcome-conditioned sample exclusion is allowed.

Number of seeds: one deterministic inference pass. The two fixed construction/order seeds and one bootstrap seed are listed above; they do not create repeated model runs.

### Compute Budget

- Holdout: 161 localization-policy calls, 161 detector calls, 483 replay answer continuations, and 161 direct answers = 805 answer-model calls and 161 detector calls.
- Operational smoke: two already-observed rows from 0-29 across the complete pipeline = at most 10 answer-model calls and two detector calls. Correctness is not a smoke criterion and smoke results never enter an estimand.
- Hard cap including smoke: 815 answer-model calls, 163 detector calls, and 10 aggregate GPU-hours. No retry can exceed these caps.

## 5. Decision Rules

H6a supported only if both primary selected-crop contrasts are >= +5 points, both bootstrap lower bounds are > 0, and both Holm-adjusted exact McNemar p-values are < 0.05.

H6a falsified if selected crop is nonpositive against either replay control with that contrast's CI upper bound <= 0. Otherwise H6a is inconclusive.

H6b supported if selected is within +/-3 points of at least one replay control with a CI spanning zero, while that matched control exceeds direct by >=5 points with bootstrap lower bound > 0 and its adjusted p < 0.05. H6b is falsified if H6a is supported. Otherwise H6b is inconclusive.

H6c supported if all three replay conditions are within +/-3 points of direct with CIs spanning zero and neither selected-crop primary contrast meets support. H6c is falsified if any replay condition exceeds direct by >=5 points with bootstrap lower bound > 0 and its separately Holm-adjusted p < 0.05. Otherwise H6c is inconclusive.

Project gate:

- If H6a is supported, proceed to a separately preregistered identical-interface one-crop versus multi-crop experiment and implement multi-region context preservation for spatial tasks.
- If H6b or H6c is supported, do not make a crop-evidence claim; redesign or stop before common-dataset and agriculture expansion.
- If all three are inconclusive, do not scale. Diagnose localization quality on a blinded fixed audit subset and power the next run from observed discordance without changing the estimand.

## 6. Feasibility and Risk

- Frozen replay is intentionally less natural than an end-to-end agent. It trades ecological validity for causal attribution; a later end-to-end test remains necessary if H6a passes.
- V* has no target boxes in the cached test table. Localization quality cannot be claimed from accuracy alone; bboxes are retained for later blinded audit only.
- A failed localization stage affects all replay variants. Intention-to-treat symmetric failure handling prevents favorable complete-case deletion.
- The answer model may treat synthetic tool history differently from self-generated history. Because every primary replay condition shares the exact history, this cannot explain selected-versus-control differences, but it limits external validity.
- Full-image replay and selected crop may contain different visual information despite matched dimensions; that difference is the intended intervention.
- Relative-position questions may require multiple operands and are expected to be a negative/control stratum for a one-region crop. They cannot be used to tune the method after results.
- The server must persist serial-tool truncation counts and reject thought-channel leakage before smoke can pass.
- With n = 85, Holm-corrected exact paired tests may be inconclusive for a real effect near 5 points. This gate is powered to challenge the pilot's large 30-point signal, not to certify small effects; an inconclusive result cannot be promoted as support.

Cheapest de-risking probe: the two-row operational smoke validates frozen history, exact replay dimensions, shifted-box geometry, parser behavior, request serialization, and compute accounting. It does not test accuracy.

## 7. Critic Findings and Design Changes

The adversarial review of the completed cheap probe caught these issues and changed this plan:

- Favorable V* sampling: rows 0-29 were all `direct_attributes`. The new primary uses only unobserved rows 30-114 and reports rows 115-190 separately.
- CV answer-format collapse: the next parser accepts an explicit leading option but never semantic answer-text mapping.
- No evidence of iteration: 29/30 V* adaptive runs used one crop, and no single-versus-adaptive win required a second crop. This gate makes no iteration claim.
- Prompt/tool confounding: direct, single, and adaptive conditions used different instructions and produced different localization queries/crops. Frozen replay holds answer history fixed.
- Missing causal controls: duplicate-full and shifted same-size replay now distinguish relevant pixels from reconsideration and generic zoom.
- Weak paired evidence for iterative versus single: four favorable discordant V* pairs gave exact McNemar p = 0.125 despite a percentile-bootstrap interval above zero. Exact paired testing and multiplicity correction are now mandatory.
- Multi-object mismatch: the one-region detector is structurally poorly matched to relation/depth/distance. Those tasks are secondary here and require a later multi-region design.
- Attention overclaim: no heatmap is part of this gate. Attention remains diagnostic unless prospectively tied to correctness or localization.
- Missing null: the first replay draft compared only three positive mechanisms. The final hypothesis set explicitly allows the pilot signal to fail replication.

Nothing in this document authorizes execution. Human approval of the dry lock, implementation diff, tests, smoke budget, and exact command is required first.

## 8. Amendment (2026-10-25, before any frozen-replay model call)

Approved by Aidan together with execution.

**Added condition: `black_crop_replay`.** An all-black RGB image at the selected replay dimensions, sent through the identical history. It tests whether any returned pixels matter at all. Motivation: the crop-black control in VisualNeedle (arXiv:2605.26380) and the "calling without looking" failure mode in the Illusion of Visual Tool-Use audit (arXiv:2608.06270); both abstracts were checked on 2026-10-25.

**New secondary family `black_crop`.** It contains two tests, Holm-adjusted within the family:
- `selected_crop_replay - black_crop_replay`
- `black_crop_replay - direct_one_turn`

The family is reported on both strata and does not enter the H6a/H6b/H6c decision rules. Interpretation, fixed now:
- If black is within ±3 points of selected with a CI spanning zero, the returned pixels add nothing beyond the extra synthetic turn.
- If selected beats black by ≥5 points with bootstrap lower bound > 0 and adjusted p < 0.05, the pixel content of the tool slot matters. Whether it is the *relevant* pixels remains a question for the primary family.

**Compute.**
- Holdout: 161 localization calls + 644 replay answers + 161 direct answers = 966 answer-model calls, plus 161 detector calls.
- Smoke: fixed rows 0 and 1, each running the complete pipeline: 12 answer-model calls and 2 detector calls.
- Hard cap: 978 answer-model calls, 163 detector calls, 12 aggregate GPU-hours.

**Implementation details fixed before execution.** The code is `aidan_vision/benchmarks/frozen_replay.py` and `frozen_replay_analysis.py`.

- **Direct reference.** `direct_one_turn` reproduces the pilot's `direct` request: the baseline system prompt, no tools, and `parallel_tool_calls: false`.
- **Localization and replay requests.** Both reproduce the pilot's `single_roi_crop_only` request shape:
  - single-pass system prompt;
  - `extract_roi_single_pass` schema;
  - `reasoning_effort: medium`, `max_tokens: 4096`;
  - the base image as the original file bytes in an `image/png` data URL, as `run_oas` sent it.
  The synthetic tool-call id is `call_replay`.
- **Shifted placement.**
  - Candidates: a 33 × 33 grid of same-size positions.
  - Pick the minimum-IoU position, which must be ≤ 0.10. Break ties with `random.Random("20260810:<sample_id>")`.
  - The shifted box goes through `crop_roi`. If its size differs from the selected crop, it is letterboxed to the selected size, and that is flagged.
  - Fallback donor: the next row of the same category, in manifest order, that has a successful localization.
- **Condition order.** A seeded shuffle (20260811) of all 120 permutations of the five conditions, cycled across rows in manifest order. Every localization and replay image is locked before the first answer call.
- **Bootstrap seeds.**
  - Contrasts: 20260812 + 100 × family + 10 × pair + stratum. Families: primary 0, null_replication 1, black_crop 2. Strata: primary 0, secondary 1.
  - Difference-in-differences: 20260812 + 1000 + i.
- **Parser.**
  - Uses the locked 2026-08-09 leading-label regex, case-insensitive.
  - First rejects responses containing the Gemma thought-channel markers `<|channel>`, `<channel|>`, or `<|think|>`.
  - A replay answer that emits a tool call instead of text is unparseable.
- **Server audit.** The server now writes a response record for every request: parsed vs returned tool-call counts, finish and eos reason, and a thought-marker flag. Smoke requires these records to exist and requires no thought marker in content.
- **Environment.** Rebuilt on the new host (`/home/aidansa/Research`) on 2026-10-25. Model revisions are unchanged; package versions are recorded in the run header.
