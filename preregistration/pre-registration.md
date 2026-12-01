# Pre-Registration: Agentic ROI Utility for Visual Reasoning

Date: 2026-07-07

Status: historical pre-registration. The bounded cheap probe in Section 6 was approved and executed on 2026-08-09; the paper-scale Phase 1 design has not run. Sections 1-7 preserve the prospective framing, and Section 8 is an explicitly post-execution outcome appendix.

## 1. Problem Framing

Question: Does inference-time, agent-selected ROI cropping/refinement improve visual reasoning accuracy beyond direct-image and cheaper crop baselines, and can any improvement be attributed to visual evidence access rather than detector-label leakage, extra turns, or extra compute?

Scope: This pre-registration covers a Phase 1 discriminating benchmark, not the final paper-scale benchmark suite. The purpose is to decide whether the agentic ROI direction is worth full execution. Existing implementation supports direct no-tool, forced single-ROI, and iterative ROI modes. A clean Phase 1 requires a crop-only ROI treatment because current full tool output includes label text and bounding boxes.

Success criterion: Iterative crop-only ROI must beat the strongest equal-budget non-iterative baseline by at least 5 percentage points absolute accuracy on the primary estimand, with paired bootstrap 95% CI lower bound above 0. Smaller positive gains are inconclusive, not success.

Explore/exploit mode: exploration. The local DocVQA pilot is not decisive and the novelty differential is narrow. This phase should discriminate hypotheses cheaply before full commitment.

## 2. Literature and Novelty

Resolved citations are local PDFs under `TEMP-context-visual-reasoning-prereg/papers/`.

- ARGUS (`arXiv:2505.23766`) is the closest trained ROI-grounded neighbor: object-centric grounding as visual CoT, explicit ROI re-encoding/re-sampling, and multi-ROI analysis.
- Visual CoT (`arXiv:2403.16999`) is the closest dataset/benchmark neighbor: QA pairs with intermediate bounding boxes and reasoning traces.
- V* (`arXiv:2312.14135`) is the closest inference-time visual-search neighbor and motivates high-resolution visual search evaluation.
- Cambrian-1/CV-Bench (`arXiv:2406.16860`) provides vision-centric 2D/3D spatial, counting, depth, and distance tasks.
- GPT4RoI (`arXiv:2307.03601`), ViperGPT (`arXiv:2303.08128`), MM-REACT (`arXiv:2303.11381`), and Set-of-Mark (`arXiv:2310.11441`) cover region-token, tool-use, and visual-prompting adjacency.
- Attentive-CoT (`arXiv:2606.01558`) is cautionary: multimodal CoT can degrade performance when visual-token access is weak or answer commitment is premature.
- Look on Demand / CSMR (`arXiv:2605.28160`; S2 `7cafa7ef68fa42a6a3b4612758a5c684445aa689`) is the closest newly surfaced scheduling neighbor: it uses an LLM reasoning core to decide when to query a VLM perception module that returns textualized visual evidence. Local PDF text extraction found no `crop` or `ROI` occurrences.
- ROVER (`arXiv:2605.27959`), GazeVLM (`arXiv:2605.07817`), Thinking with Visual Grounding (`arXiv:2606.16122`), and VG-CoT (`arXiv:2604.21396`) are adjacent 2026 trained, plugin, internal-attention, or grounded-CoT alternatives.

Novelty differential: "ROI helps" is already published. The defensible claim is narrower: an inference-time, auditable, agent-selected crop-only ROI loop can improve vision-centric reasoning without training, and can beat equal-budget direct, single-crop, tiled-crop, and leakage-control baselines using the same answer model and detector. After S2 traversal, this claim must be distinguished most carefully from Look on Demand / CSMR as the nearest scheduling/textual-evidence neighbor.

Limitation: ARGUS depth-1 S2 traversal and targeted paperId resolution now work through `research-agent/tools/s2_graph.py`. Look on Demand had preliminary local PDF inspection; the other newly downloaded 2026 neighbors have only had metadata/abstract-level inspection in this pass. Do not treat the novelty differential as final until full-paper review, preferably with PaperQA over the expanded corpus.

## 3. Hypotheses

H1: Iterative crop-only ROI genuinely helps local/spatial visual reasoning.

- Confidence: 0.40.
- Prediction: Iterative crop-only ROI beats the strongest equal-budget non-iterative baseline by at least 5 pp absolute accuracy on the primary estimand.
- Falsification: Point estimate is negative or fails to reach the registered support threshold.
- Inconclusive: Positive gain below 5 pp, even if statistically nonzero.

H2: Apparent ROI gains are explained by leakage or extra compute.

- Confidence: 0.35.
- Prediction: Full current tool text, label-only, bbox-only, or prompt-echo controls recover a material fraction of the measured gain.
- Falsification: Crop-only ROI preserves at least 80% of full-tool gain while label/bbox/prompt-only controls do not beat direct-image baseline.

H3: Iterative ROI is too brittle to beat cheaper crop policies.

- Confidence: 0.30.
- Prediction: Direct high-resolution, same-cost direct self-consistency, tiled crops, or single ROI match or beat iterative ROI.
- Falsification: Iterative crop-only ROI beats all cheaper equal-budget crop policies on the primary estimand and has comparable failure/timeout rate.

H4: Attention heatmaps are diagnostic, not primary proof.

- Confidence: 0.65.
- Prediction: Qualitative heatmap shifts can be produced, but they will not establish usefulness unless preregistered attention concentration predicts correctness or localization.
- Falsification: If answer-model attention can be captured and attention concentration over relevant regions predicts item correctness after controls, heatmaps can become secondary evidence. Otherwise they remain appendix diagnostics.

## 4. Experiment Design

### Datasets

Primary Phase 1:

- V*Bench full standard set: 191 examples. Metric: accuracy. Rationale: high-resolution visual search, attribute recognition, spatial relation.
- CV-Bench locked stratified sample: 400 examples, sampled before any model outputs with a fixed seed from the official dataset: 100 each from 2D spatial, 2D counting, 3D depth order, and 3D relative distance if those labels are available; otherwise equal-size strata from the closest official task fields. Metric: accuracy.

Secondary:

- MMVP full 300 questions / 150 paired images. Metric: paired accuracy and individual-question accuracy. Rationale: visual-pattern failures not identical to ROI search.

Candidate domain extension, not Phase 1 unless explicitly approved:

- PlantExpertVQA (`arXiv:2508.17117`) for crop-disease VQA, emphasizing differential diagnosis, severity, visual-attribute grounding, causal, and counterfactual question categories.
- PlantDoc object-detection split (`S2:fbda74155435ccd8d8cfb4b7400243b791583740`) for field-image disease localization and ambiguous symptom clusters.

Negative/sanity control:

- DocVQA validation rows 200-399 from `lmms-lab/DocVQA`, excluding the prior first-50 pilot. Metric: ANLS and exact normalized match. Rationale: document OCR is common, but local pilot suggests saturation and low ROI-use rate.

ChartQA is not in Phase 1. It is relevant but excluded to keep the first test cheap and because V*, CV-Bench, MMVP, and DocVQA already separate search/spatial/perception/OCR regimes.

### Conditions

Primary conditions, all using the same answer model, same ROI detector, same answer-only prompt, same answer normalization, and a maximum of 3 ROI/tool calls where tools exist:

1. Direct no-tool baseline.
2. Same-cost direct self-consistency baseline: 3 independent no-tool answers; majority vote for multiple choice, normalized plurality for open answers.
3. Single ROI crop-only baseline: one detector-selected crop, no detector label, no bbox text, no prompt echo.
4. Fixed tiling baseline: deterministic grid crops supplied without detector labels. Use the smallest grid that fits provider image limits; register the grid before running.
5. Iterative ROI crop-only treatment: agent may call ROI up to 3 times using `base`, `roi`, or `both`, but receives only crop images.

Ablations on a 100-example stratified subset from the primary datasets:

- Full current tool output: crop plus prompt echo, bbox, and detector label.
- Label-only, bbox-only, and prompt-echo-only controls without crop image.
- Random same-size crop and shifted-crop controls.
- Oracle/perfect crop upper bound where dataset boxes exist or where a blinded human audit can provide boxes before answers are inspected.

### Metrics

Primary metric: paired item-level accuracy difference between iterative crop-only ROI and the strongest equal-budget non-iterative baseline on the pooled primary set, with V* and CV-Bench also reported separately.

Secondary metrics:

- ROI call count, ROI-use rate, source distribution (`base`, `roi`, `both`), timeout/error rate.
- Token count, image count, latency, estimated dollar cost per correct answer.
- Answer-change rate after first ROI and after final ROI.
- ROI localization quality: IoU >= 0.5 where boxes exist; otherwise blinded human audit on the ablation subset with two raters or one rater plus adjudication.
- Leakage fraction: proportion of full-tool gain recovered by label-only/bbox-only/prompt-only controls.
- Attention diagnostics only if answer-model attention or clearly scoped local-VLM attention is available; report Spearman correlation between preregistered attention concentration and correctness/localization.
- Ambiguity moderator analysis: preregister ambiguity strata before any outputs are inspected. Candidate proxies are direct self-consistency disagreement, small/local evidence, clutter/occlusion, high visual similarity among classes, low direct-baseline accuracy strata from prior public baselines, and question categories that require differential diagnosis, severity, or visual-attribute grounding.

### Seeds and Repeats

- Phase 1 main run: one locked pass per condition over all selected examples.
- Reliability subset: three independent repeats on 100 stratified examples from the primary set to estimate nondeterminism.
- Dataset sampling seed for CV-Bench and ablation subset: fixed before execution and stored in the run header.

### Statistical Tests

- Paired bootstrap over items for accuracy differences, 10,000 resamples.
- McNemar's test for paired binary correctness on primary pairwise comparison.
- Holm-Bonferroni correction across V*, CV-Bench, and pooled primary tests.
- Paired bootstrap over question pairs for MMVP paired accuracy.
- Paired bootstrap for DocVQA mean ANLS difference.
- Report all locked datasets and all primary conditions, including null or negative results.

### Compute Budget

- No training.
- No full paper-scale run before Phase 1 approval and completion.
- Hard cap for Phase 1: 8,000 answer-model calls and 6,000 ROI-detector calls, including ablations and reliability repeats.
- GPU budget if local detector/model is used: <= 24 GPU-hours total, either GPU, no multi-day jobs.
- API budget must be estimated from a dry manifest before execution; if projected spend exceeds the user-approved cap, stop before model calls.

## 5. Decision Rules

H1 supported if iterative crop-only ROI beats the strongest equal-budget non-iterative baseline by >=5 pp on the pooled primary estimand, bootstrap 95% CI lower bound > 0, and the result is not reversed on either V* or CV-Bench separately.

H1 falsified if iterative crop-only ROI is worse than the strongest equal-budget baseline on the pooled primary estimand. H1 inconclusive if gain is positive but below 5 pp or if pooled support is driven entirely by one primary dataset.

H2 supported if full tool output beats crop-only by >2 pp or if label/bbox/prompt-only controls recover >=50% of the full-tool gain. H2 falsified if crop-only preserves >=80% of full-tool gain and text-only controls do not improve over direct baseline.

H3 supported if any cheaper equal-budget crop policy matches iterative ROI within 1 pp while using lower cost/latency, or beats it outright. H3 falsified if iterative crop-only ROI beats all cheaper policies by >=3 pp with comparable failure rate.

H4 supported only as diagnostic if attention concentration correlates with correctness/localization after controls. If attention is unavailable for the answer model, heatmaps cannot support the main claim.

## 6. Feasibility and Risk

Main failure points:

- Current tool text leaks detector labels and prompt echoes.
- Current `single_pass` and iterative paths do not naturally equalize turn/tool budgets.
- Semantic Scholar traversal is no longer blocked, but the expanded graph surfaced closer 2026 neighbors that require full-paper inspection before execution.
- Active Python 3.13 user environment now has `paper-qa`; pip reported dependency conflicts with `exllamav3`, so local model environment must be verified before GPU runs.
- ROI detector may solve the localization task but not return useful crops, or may return useful labels without useful visual evidence.
- Attention capture is not available for GPT-5.4/OpenAI-compatible answer-model calls.
- The agriculture angle adds application relevance but not automatic novelty. Crop-disease VQA and attention/fusion methods already exist; any ag claim must beat static VLM and trained/domain-specific baselines on locked ambiguous categories.

Cheapest de-risking probe after approval:

Run 30 V* examples and 30 CV-Bench examples across direct, single crop-only, iterative crop-only, and full-tool-output conditions only. Stop if crop-only iterative ROI does not beat direct and single ROI on at least one dataset or if tool label leakage dominates.

## 7. Critic Findings and Revisions

The internal critic changed the design in these ways:

- Removed the H1 gray zone by registering >=5 pp as support and positive smaller gains as inconclusive.
- Added equal-budget constraints and a 3-tool-call cap.
- Promoted crop-only ROI to the primary treatment; demoted full tool text to leakage ablation.
- Added same-cost direct, tiling, random/shifted crop, label-only, bbox-only, and prompt-only controls.
- Required locked item taxonomy/sampling before outputs are seen.
- Added paired bootstrap, McNemar, multiplicity correction, repeat policy, failure handling, and explicit compute caps.
- Downgraded heatmaps to diagnostics unless they quantitatively predict correctness/localization.
- Narrowed novelty to inference-time auditable ROI refinement that beats equal-budget alternatives.

## 8. Cheap-Probe Outcome Appendix (Post-Execution)

This section was written after the run and is not preregistered text. The primary auditable analysis is `output/probe_vstar30_cv30_local_20260808/analysis_intention_to_treat.json`; the post hoc format diagnostic is `output/probe_vstar30_cv30_local_20260808/diagnostic_leading_label.json`.

- Execution: 240/240 locked attempts were made; 238 succeeded and two terminal failures were scored incorrect/unparseable without retry. Observed compute was 382 answer turns and 142 detector calls. All request serialization and crop-only leakage audits passed.
- Strict registered contrast: iterative crop-only minus direct was +15.0 points overall, 95% percentile-bootstrap CI [5.0, 26.7]; +30.0 on V*, CI [13.3, 46.7]; and 0.0 on CV-Bench, CI [-13.3, 13.3].
- CV protocol failure: only 6.7-10.0% of CV outputs satisfied the strict bare-option parser because most responses contained a leading option followed by choice text. A non-primary leading-label diagnostic raised parse rates to 93.3-96.7% but gave iterative crop-only minus direct = -3.3 points, CI [-13.3, 6.7]. CV therefore supplies no ROI-benefit signal in this probe.
- V* scope failure: the lock used the first 30 V* rows, all `direct_attributes`, rather than a random/category-stratified sample. The V* result is not representative of the 191-item benchmark, which contains 115 `direct_attributes` and 76 `relative_position` items.
- Iteration failure: iterative crop-only used one crop on 29/30 V* items and three on one; all four wins over forced single-crop occurred on one-crop items. The probe does not establish benefit from repeated refinement.
- Causal attribution failure: condition-specific instructions and tool schemas generated different localization prompts and different crops. Equal-history full-image, shifted-crop, self-consistency, and tiling controls were absent. The result cannot isolate crop pixels from policy prompting, query selection, or extra reconsideration.
- Decision: broad H1 is inconclusive and the paper-scale Phase 1 suite remains gated. The next approved experiment must first discriminate relevant crop pixels from duplicate-full-image and shifted-crop explanations on unseen data.
