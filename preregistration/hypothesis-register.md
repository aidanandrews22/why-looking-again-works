# Hypothesis Register

## H1: Iterative ROI Helps When the Needed Evidence Is Small, Local, or Spatially Ambiguous

- Status: open; the 2026-08-09 cheap probe was inconclusive under the registered broad decision rule.
- Current confidence: 0.35 (updated from 0.40 after the cheap probe).
- Primary estimand: paired item-level accuracy difference between iterative crop-only ROI and the strongest equal-budget non-iterative baseline on locked primary datasets.
- Prediction: Iterative crop-only ROI will improve primary accuracy by at least 5 percentage points absolute, with a bootstrap 95% confidence interval lower bound above 0.
- Falsification condition: If the improvement is below 5 percentage points or the confidence interval includes 0 on the primary estimand, H1 is not supported. If the point estimate is negative, H1 is falsified.
- Inconclusive condition: Positive point estimate below 5 percentage points with confidence interval excluding 0.
- Main confounds to control: stronger reasoning budget, extra images, tool labels, and detector semantic leakage.
- Cheap-probe update: on the 30 V* `direct_attributes` items, iterative crop-only scored 1.00 versus 0.70 direct, a paired difference of +0.30 with percentile-bootstrap 95% CI [0.133, 0.467]. On CV-Bench, a post hoc leading-label diagnostic gave 0.733 versus 0.767 direct, difference -0.033 with CI [-0.133, 0.067]. The aggregate result is therefore dataset-specific and cannot support broad H1.
- Mechanism limitation: 29/30 V* iterative crop-only runs used exactly one crop and one used three. All four wins over forced single-crop occurred on one-crop runs. This probe provides no evidence that repeated refinement, rather than active one-crop selection or prompt/interface differences, caused the V* gain.

## H2: Apparent ROI Gains Are Explained by Leakage or Extra Compute, Not Visual Evidence

- Status: open, weakened further. With identical crop-only histories (no detector text), the extra turn, duplicate image, generic zoom, and black image all equal direct (2026-10-26 frozen replay). Label-only, bbox-only, and scaffold-only controls are still untested.
- Current confidence: 0.10.
- Prediction: The full current tool output will outperform crop-only ROI because it includes prompt echo, bounding box coordinates, and detector label text; label-only or bbox-only controls will recover a material fraction of the measured gain.
- Falsification condition: If crop-only ROI preserves at least 80% of the full-tool gain while label-only, bbox-only, and prompt-echo-only controls do not improve over direct-image baseline, leakage/extra-text is not the main explanation.
- Main confound to control: the ROI detector may solve part of the task in its label field.
- Cheap-probe update: full-tool did not beat crop-only overall or on V*; the registered full-minus-crop contrast was -0.033 overall and -0.10 on V*. This weakens semantic tool-text leakage as the explanation for the observed V* signal, but does not test extra-turn/reconsideration effects because label-only, bbox-only, prompt-only, full-image replay, and equal-budget direct controls were absent.

## H3: Attention Heatmaps Are Weak Evidence Unless They Predict Accuracy or ROI Localization

- Status: open.
- Current confidence: 0.65.
- Prediction: Qualitative attention shifts between raw image and ROI can be shown, but they will not by themselves establish usefulness. Heatmap-based evidence is only supportive if attention concentration on ground-truth/ROI-relevant regions predicts correctness across examples.
- Falsification condition: If heatmap concentration does not correlate with correctness or ROI quality, or if attention is only available for the ROI detector rather than the answer model, heatmaps are not valid primary evidence for the paper claim.
- Main confound to control: the current OpenAI-compatible agent path does not expose LLM attention.

## H4: Iterative ROI Is Too Brittle to Beat Cheaper Crop Policies

- Status: open.
- Current confidence: 0.50 (updated from 0.30 after the cheap probe).
- Prediction: Grid/tiling, high-resolution full-image, object-proposal, or oracle/perfect crop baselines will match or beat agent-selected iterative ROI once token/latency budgets are equalized.
- Falsification condition: If iterative crop-only ROI beats all cheaper equal-budget crop policies on the primary estimand and maintains lower or comparable failure rate, H4 is falsified.
- Main confound to control: detector failures, badly localized crops, and over-refinement loops.
- Cheap-probe update: adaptive crop-only rarely iterated, the detector returns only one region per call, and CV relation/depth/distance questions often require preserving multiple operands. Equal-budget self-consistency, tiling, full-image replay, and object-proposal controls remain unrun, so H4 is not yet directly tested.

## H5: ROI Benefit Is Concentrated in Ambiguous First-Glance Items

- Status: open.
- Current confidence: 0.45.
- Prediction: Iterative crop-only ROI will produce larger gains on items with preregistered ambiguity proxies: direct self-consistency disagreement, small/local evidence, high visual similarity among labels, clutter/occlusion, differential-diagnosis question type, or low direct-baseline accuracy strata.
- Falsification condition: If ROI gains are uniform across ambiguity strata, or if the largest gains occur on easy/non-ambiguous items, ambiguity is not the right moderator.
- Agriculture implication: PlantDoc field images and PlantExpertVQA differential/severity/visual-attribute questions are plausible high-ambiguity strata, but they should be treated as a domain-extension test unless approved as part of the main benchmark.
- Main confound to control: post-hoc cherry-picking of hard items. Ambiguity proxies must be fixed before outputs are inspected.
- Cheap-probe update: not tested. The V* lock contained only the first 30 `direct_attributes` rows, and no ambiguity proxy was registered for them.

## H6: Competing Explanations for the V* Local-Attribute Signal

These are working confidence weights for the next frozen-replay probe, not formal Bayesian posteriors.

### H6a: Relevant Crop Pixels Are the Main Cause

- Status: **supported** (frozen replay, 2026-10-26: selected − full +0.259, selected − shifted +0.329, both Holm p ≤ 1e-4, n = 85 unseen local-attribute rows). Scope: this pipeline (Gemma-4-31B planner + Qwen2.5-VL-7B grounder), V\* `direct_attributes`, one crop.
- Current confidence: 0.90 for this pipeline and slice; generality across benchmarks and planners is untested.
- Prediction: under an identical frozen tool transcript and answer turn, the selected crop will beat both a duplicate full-image replay and a shifted same-size crop by at least 5 percentage points on the 85 unseen V* `direct_attributes` items.
- Falsification condition: selected crop is nonpositive against either replay control with that contrast's 95% CI upper bound at or below zero. Failure to meet the support threshold without that evidence is inconclusive, not falsification.

### H6b: Nonspecific Reconsideration, Duplicate Inspection, or Zoom Is the Main Cause

- Status: **falsified** (2026-10-26): full, shifted, and black replays all land within ±3.5 points of direct.
- Current confidence: 0.05.
- Prediction: selected crop will match at least one replay control within 3 points, and that matched control will beat the one-turn direct reference by at least 5 points.
- Falsification condition: selected crop beats both replay controls by at least 5 points with bootstrap lower bounds above 0 and Holm-adjusted exact McNemar p < 0.05.

### H6c: The Pilot Signal Does Not Reproduce

- Status: **falsified** (2026-10-26): selected replay beats direct by +0.294 on unseen rows.
- Current confidence: 0.02.
- Prediction: selected crop, duplicate-full replay, and shifted-crop replay will each remain within 3 points of the one-turn direct reference, and selected crop will not beat either replay control.
- Falsification condition: any replay condition beats direct by at least 5 points with bootstrap lower bound above 0 and Holm-adjusted exact McNemar p < 0.05.

## H7–H13: Study 2 (paper audit)

Registered in `pre-registration-paper-audit.md` §2 (final 2026-11-05), which holds the exact rules.
- H7: pixel causality generalizes.
- H8: the scaffold alone does not recover the gain.
- H9: grounder text leaks the answer.
- H10: choosing a region beats zooming everywhere (four zoomed tiles).
- H11: localization error is the binding constraint.
- H12: the effect is local.
- H13: the planner's visual budget moderates the crop effect (Gemma at 280 tokens vs Qwen3.8 at native resolution up to 4.19 MP).

No results yet.
