# Pre-Registration: Study 2b, two pre-emption controls added after Study 2's results

Status: FROZEN 2026-11-11, before any Study 2b model call. Its sha256 is recorded in the Study 2b lock plan.

**Added after Study 2's results, and labelled as such everywhere.** Study 2's `analyze` ran on 2026-11-11, and an independent pre-arXiv review (`paper/REVIEW-2026-11-11.md`) then raised two objections that Study 2 cannot answer:
- Study 2's scaffold strips the planner's reasoning, whereas TextCall's scaffold is mostly reasoning text.
- Both grounders are Qwen models, and so is one planner.

research-a2 requested these controls under Aidan's standing approval of 2026-11-08. The designs below were written after the Study 2 accuracies were seen, so they test pre-emption questions, not new hypotheses chosen blind. They cannot change any Study 2 decision.

## Part (a): Does the planner's own pre-call reasoning carry the gain? (Luna, ZoomBench, API only)

**Why Luna, and why a fresh localization.**
- Study 2 saved no planner's pre-call reasoning.
- Luna's reasoning is hidden: its Study 2 localization turns emit only the tool call, about 43 visible tokens.
- The Responses API can return Luna's reasoning as encrypted items, which can be fed back to the model, and as short summaries (probe, 2026-11-11).
- So Part (a) re-runs Luna's localization turn on every ZoomBench item with `reasoning.summary = "auto"` and `include = ["reasoning.encrypted_content"]`, and replays from that new history.

**Items.** All 844 ZoomBench items from Study 2's lock `19a510b3…`. The run reuses Study 2's frozen images and the same smoke row, `zoombench:590`.

**Localization.** Study 2's localization request, unchanged except for the reasoning fields: the same system prompt and tool schema, at medium effort. A response without exactly one registered tool call with a non-empty prompt is a localization failure. Every condition of that item then scores incorrect (ITT), and its direct answer still runs.

**History.** As Study 2:
- the question and base image;
- one function call;
- the tool output;
- then, for image conditions, a user turn with the evidence.

The `*_reasoning` conditions insert Luna's own reasoning items from the localization response, with their encrypted content, immediately before the function call. That is exactly where Luna produced them.

**Conditions** (six answer calls per item):

| Condition | Call args | Tool text | Reasoning | Evidence |
|---|---|---|---|---|
| `direct_one_turn` | (no tools) | — | — | — |
| `scaffold_only` | Luna's query | `[Image output skipped]` | none | none |
| `scaffold_reasoning` | Luna's query | `[Image output skipped]` | encrypted items | none |
| `scaffold_summary_text` | Luna's query | `[Image output skipped]` | summary as a visible assistant message | none |
| `oracle_crop` | `{}` | `ROI image returned.` | none | oracle crop |
| `oracle_crop_reasoning` | `{}` | `ROI image returned.` | encrypted items | oracle crop |

- **Oracle crop:** `crop_roi` on Study 2's ground-truth box (the union, as in Study 2), at its own size. No grounder is involved, so Part (a) isolates the reasoning question from localization quality. Study 2 found oracle ≈ selected on ZoomBench for Luna (+0.019).
- **Condition order:** seeded per item (seed 20261114).
- **Decoding and caps:** Luna's API default (it rejects temperature), with the same 8,192 output-token cap as Study 2.

**Hypotheses** (Holm family {H22, H23}; Study 2's thresholds: support is ≥ 5 points with CI lower bound > 0 and Holm p < 0.05; equivalence is within ±3 with the CI spanning 0):
- **H22, reasoning scaffold.** `scaffold_reasoning` − `direct_one_turn` ≥ 5 would mean the reasoning-bearing scaffold carries signal, as TextCall reports for trained agents.
  - Prediction: equivalence (within ±3). Confidence 0.55.
  - Falsified if supported.
- **H23, pixels beyond reasoning.** `oracle_crop_reasoning` − `scaffold_reasoning` ≥ 5.
  - Prediction: supported. Confidence 0.75.
  - Falsified if equivalent.

**Descriptive:**
- `scaffold_summary_text` − direct (visible reasoning text, the closest analogue of TextCall's scaffold);
- `scaffold_reasoning` − `scaffold_only`;
- `oracle_crop_reasoning` − `oracle_crop`;
- `scaffold_only` − direct (a replication of Study 2's H8 contrast on a new sample);
- the localization failure rate;
- summary length;
- reasoning tokens.

**Budget.** 844 × 7 calls ≈ 5,900 calls, projected at about $6–8 (Study 2: about $1.2 per 1,000 Luna calls; reasoning inputs add tokens). Cap $20.

## Part (b): A non-Qwen grounder (Florence-2-large; Luna planner; both benchmarks)

**Grounder.** `florence-community/Florence-2-large`, revision `4271c66b88cdbc05735372ec13b2360108de5317` (native transformers 5.5.4), in bf16 on GPU 1, greedy with 3 beams and at most 256 new tokens.

**Rule, fixed after a five-item CPU check of the two Florence modes.** The check covered `zoombench_5`, `_590`, `_100`, `_300` and `treebench_10`. Its outputs are recorded in the decision log; no accuracy was involved.
- Remove a leading "zoom in on / zoom into / zoom on / zoom" (case-insensitive) from Luna's saved Study 2 query.
- Run `<CAPTION_TO_PHRASE_GROUNDING>` on the result.
- Take the first returned box, clipped to the image.
- Its phrase is the detector label.
- No box, or an empty query after stripping, is a localization failure.

In the check, open-vocabulary detection returned no box or the wrong object on 3 of 5 items; phrase grounding's first box was on target in all 5.

**Design.** Luna's Study 2 queries are re-grounded, so the planner is not asked again, exactly as in Study 2's Qwen3-VL pass.
- Only the four box-dependent conditions are re-run: `selected_crop`, `shifted_crop`, `label_only` and `bbox_only`.
- They are built and answered by Study 2's own `PlannerRunner`, with the same shift rule and seed, crop pipeline, prompts and condition order as Luna's Qwen3-VL pass.
- They pair with Luna's Study 2 grounder-independent rows (`full_image`, `black_crop`, `zoomed_tiles`, `oracle_crop`, `scaffold_only`, direct), read from the Study 2 run after its outage re-runs.

**Hypotheses** (per benchmark; Holm within each family, as in Study 2; ZoomBench is primary):
- **H24, H7 with a non-Qwen grounder.** Selected beats full, shifted and black. Same decision rule as H7. Prediction: supported on ZoomBench. Confidence 0.6.
- **H25 (descriptive).** Florence vs Qwen2.5-VL as Luna's grounder:
  - paired `selected_crop` (Florence) − `selected_crop` (Qwen2.5-VL);
  - the selected-box IoU distribution;
  - label = query rate;
  - `bbox_only` − direct;
  - oracle − selected by IoU stratum.

**Budget.** 1,181 groundings, about 10 minutes of GPU on the 4090 (slot granted by research-a2 on 2026-11-11), plus 4 × 1,181 Luna calls, about $5.

## Analysis and reporting

- Tests: exact McNemar and paired percentile bootstrap (10,000 resamples) over items; Study 2's parser; ITT.
- Bootstrap seed: 20261115.
- Infrastructure outages are re-run and disclosed, with a sensitivity analysis.
- The paper reports Study 2b in its own subsection, as added after Study 2's results.

## Amendment (a′), 2026-11-11, before any Part (a) main-phase call: Qwen3.8 replaces Luna

This amendment is appended after the frozen text above. The base lock `446133ae…` holds that text's sha256 (`98889a14…`); the amendment lock holds this file's new sha256.

**Why.** Part (a)'s smoke (`zoombench:590`) showed that Luna does not reason before its tool call:
- The API reported `reasoning_tokens = 0` and returned no reasoning item.
- Across all 1,181 Study 2 Luna localization turns, output tokens have a median of 44, p90 58 and p99 178. The tool call alone is about 30–40 tokens.

So, for Luna, Study 2's `scaffold_only` already contains everything Luna produced before the call, and a Luna reasoning-preserving scaffold would be the same condition. That is reported as a descriptive finding. Part (a)'s Luna main phase is not run.

Qwen3.8 does think before its call: Study 2's localization turns have a median of 115 completion tokens and p90 287, including the call. research-a2 chose Qwen3.8 under Aidan's standing approval.

**Planner and placement.** Qwen3.8-27B, the same snapshot as Study 2 (`turboderp/Qwen3.8-27B-exl3`, 5.00bpw, revision `a35e75a7`). It is served by the unchanged `qwen_server.py`:
- greedy;
- 4,194,304 max pixels;
- `preserve_thinking=False`;
- medium effort;
- the same 8,192-token answer cap.

It runs on GPU 1 (RTX 4090) if a feasibility gate passes, and otherwise on GPU 0 after Study 3's Qwen3.8 arm. The gate requires all three of:
- the same snapshot;
- ExLlamaV3 kernels for sm_89;
- the largest ZoomBench item at the 4.19 MP cap with thinking on, with at least 1 GB of VRAM headroom at Study 2's 32,768-token context.

The placement and the GPU model are recorded. Greedy outputs can differ across GPU architectures, so every Part (a′) condition, `direct_one_turn` included, is re-run on the same GPU. None is reused from Study 2.

**Localization.** Study 2's localization request, unchanged. The server returns Qwen3.8's thinking as `reasoning_content`, which is recorded. The localization failure rule is Part (a)'s.

**Conditions** (five answers per item, seeded order 20261116). They use Part (a)'s items, histories and oracle crops (`crop_roi` of the ground-truth box at its own size).

| Condition | Call args | Tool text | Reasoning | Evidence |
|---|---|---|---|---|
| `direct_one_turn` | (no tools) | — | — | — |
| `scaffold_only` | Qwen3.8's query | `[Image output skipped]` | none | none |
| `scaffold_reasoning_text` | Qwen3.8's query | `[Image output skipped]` | its thinking, verbatim, as the assistant turn's visible content before the call | none |
| `oracle_crop` | `{}` | `ROI image returned.` | none | oracle crop |
| `oracle_crop_reasoning_text` | `{}` | `ROI image returned.` | as above | oracle crop |

Replaying the thinking as visible text is the TextCall-style scaffold: reasoning text in the context. If the thinking is empty, the `*_reasoning_text` conditions score incorrect (ITT), and the count is reported.

**Hypotheses.** H22 and H23 as registered, with `scaffold_reasoning_text` and `oracle_crop_reasoning_text` in place of the encrypted-reasoning conditions:
- H22: `scaffold_reasoning_text` − direct ≥ 5 means the reasoning scaffold carries signal. Prediction: equivalence. Confidence 0.55.
- H23: `oracle_crop_reasoning_text` − `scaffold_reasoning_text` ≥ 5. Prediction: supported. Confidence 0.75.
- Holm family {H22, H23}, with the same thresholds.

**Descriptive:**
- `scaffold_reasoning_text` − `scaffold_only`;
- `oracle_crop_reasoning_text` − `oracle_crop`;
- `scaffold_only` − direct;
- `oracle_crop` − direct;
- median thinking length and the number of empty thinking texts;
- the share of re-localized queries identical to Study 2's (greedy, possibly on a different GPU).

**Budget.** 844 × 6 = 5,064 Qwen3.8 calls. Study 2's ZoomBench rate on the 5090 was 3–8 s per call. On the 4090 the estimate is about 8–12 GPU-hours, with a cap of 20 GPU-h. The gate measures the real rate on the smoke item.
