<!-- Curated public copy of the project decision log. Internal tooling, session names, local paths and credential details are removed. Nothing else is edited. -->
# Decision Log

## 2026-07-07

- Mode: exploration. The project has existing ROI tooling and a small DocVQA pilot, but no decisive benchmark evidence. The right next step is a pre-registration, not another run.
- Context directories created: `TEMP-context-visual-reasoning-prereg/` for this task and `TEMP-context-vlm-project-knowledge/` for hardened paper-facing project knowledge.
- Literature grounding: initial direct Semantic Scholar calls returned HTTP 429, but the repo helper `tools/s2_graph.py` now succeeds with `/usr/bin/curl` transport. Core paperIds were verified for ARGUS, Visual CoT, V*, CV-Bench/Cambrian, GPT4RoI, ViperGPT, MM-REACT, Set-of-Mark, MMVP, ChartQA, DocVQA, and Attentive-CoT.
- PaperQA: installed `paper-qa` into the user Python environment earlier in this pass. The default PaperQA path failed during the earlier Semantic Scholar 429 period; use the isolated `tools` uv project for future PaperQA work.
- Existing implementation state: `aidan_vision` supports no-tool baseline, forced single-pass ROI, and iterative ROI. The iterative ROI tool accepts `source` values `base`, `roi`, and `both`.
- Attention decision: heatmaps are not the primary planned proof. Current attention capture is for local VLM ROI-detection forwards, while OpenAI-compatible agent attention is explicitly unavailable without additional instrumentation.
- Benchmark decision: DocVQA is demoted to sanity/negative-control status for this phase because the saved 50-sample pilot used no ROI in 45/50 samples and achieved saturated mean ANLS.
- Primary benchmark decision: prioritize V*Bench and CV-Bench because retrieved prior work frames them as vision-centric tests of high-resolution detail, spatial relations, counting, depth order, and relative distance.
- Measurement decision: answer accuracy alone is insufficient. The pre-registration must include ROI-use rate, ROI localization quality where ground truth exists or can be proxied, post-tool answer-change rate, token/cost/latency, and label-leakage ablations.
- Internal critic decision: single-pass and iterative conditions must use equalized turn/tool budgets; otherwise gains are confounded by the current `single_pass` max-turn cap versus iterative max turns.
- Internal critic decision: crop-only/no-label ROI is the primary condition. Current full tool text is a leakage-prone ablation, not the clean main treatment.
- Internal critic decision: V*Bench and CV-Bench alone are favorable-neighbor benchmarks. The first approved benchmark suite must also include a secondary benchmark and a negative/control benchmark, with all locked splits reported.
- Internal critic decision: primary support threshold for H1 is fixed at at least 5 percentage points absolute paired accuracy gain with bootstrap 95% CI lower bound above 0. Positive smaller gains are inconclusive, not support.
- Tooling hardening: added `tools/env_health.py` and `tools/pyproject.toml`. PaperQA should run through the isolated uv project, not active Python. The `gemma` conda env passed `pip check` and ExLlamaV3 import with `TORCH_EXTENSIONS_DIR=/tmp/torch_extensions_gemma` and `TORCH_CUDA_ARCH_LIST=8.9`; GPU visibility was unresolved on 2026-07-07 and was later verified by the 2026-08-09 local run.
- Semantic Scholar graph update: depth-1 ARGUS traversal and targeted S2 lookups surfaced close 2026 neighbors. `arXiv:2605.28160` (Look on Demand / CSMR) is now the strongest novelty threat because its abstract describes language-model-controlled invocation of an independent visual perception module. `arXiv:2605.27959`, `arXiv:2605.07817`, `arXiv:2606.16122`, and `arXiv:2604.21396` are adjacent trained/plugin/internal-grounding alternatives.
- Corpus update: downloaded the newly surfaced 2026 PDFs into `TEMP-context-visual-reasoning-prereg/papers/`. Full-paper/PaperQA review of these neighbors remains required before treating the novelty differential as final.
- Look on Demand inspection: local `pypdf` extraction of `arXiv:2605.28160` indicates CSMR uses an LLM Cognitive Reasoning Core and a VLM Primary Visual Perception Module that returns textualized visual evidence. The extracted text contains no `crop` or `ROI` occurrences; evaluated benchmarks found in the text are M3CoT, ScienceQA, and LLaVA-Bench In-the-Wild, not V* or CV-Bench.
- Test status: `python -m pytest tools/tests` could not run because the active Python interpreter lacks `pytest`. Later, `uv sync --extra test` initialized the isolated `tools` environment and `env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest tests` passed 10/10 tests. External pytest plugin autoload must be disabled because the host ROS plugin imports `lark`, which is not present in the uv env.

## 2026-07-08

- Agriculture angle status: promising as a Phase 2/domain-extension case study, not as a replacement for the general Phase 1 benchmark. The likely high-margin regime is ambiguous first-glance diagnosis: small/local symptoms, clutter, occlusion, visually similar diseases, differential diagnosis, and severity/attribute questions.
- Agriculture literature grounding: S2 searches found crop-disease VQA and field-detection prior work. PlantExpertVQA (`arXiv:2508.17117`) is a strong candidate because it reports 765,186 QA pairs over 150,841 images, 38 crop species, 89 disease conditions, and low zero-shot VLM exact-match scores. PlantDoc is a strong localization candidate because its field images include clutter/overlap/symptom variation and a YOLO26n paper reports 0.573 mAP@0.50 and 0.417 mAP@0.50:0.95.
- Agriculture anti-novelty decision: do not claim crop-disease VQA is new. Fruit-tree disease VQA, ILCD/CDwPK-VQA, PlantExpertVQA, PlantVillageVQA, and Swin-T5/CDDM-style frameworks already exist. The only plausible project-specific ag claim is training-free, crop-only, iterative visual-evidence acquisition with leakage/equal-budget controls on ambiguous crop-disease VQA or field-localization strata.
- Moderator decision: add an explicit ambiguity hypothesis. ROI should help most when direct viewing is underdetermined or unstable; if gains are not concentrated in ambiguity strata, the "ambiguous at first glance" explanation is wrong.
- PaperQA status: `uv sync --extra test` succeeded, but `pqa ask` from inside `tools/` was misconfigured for this task: it attempted to index the tool directory and `.venv`, then failed on Semantic Scholar HTTP 429. Future PaperQA runs should use a clean papers-only working directory or explicit manifest, not the `tools` directory.
- Implementation setup: added explicit ROI output modes so crop-only, full-tool, label-only, bbox-only, and prompt-only conditions can be registered without changing prompts ad hoc. Historical behavior remains `full`.
- Probe setup: added dry run-matrix/compute-estimate helpers so approval can happen from exact sample/condition counts before model or GPU calls.
- Critic correction: `crop_only`, `label_only`, and `bbox_only` now redact ROI tool-call arguments before subsequent model calls, closing the prompt-echo path found by the critic. Paper-facing runs should still inspect a saved model-input trace before claiming complete prompt-echo removal.
- Critic correction: dry estimates now count answer-model turn caps, not just independent sample runs. Direct + single + iterative over 10 samples is estimated as 70 answer-model turns, not 30.
- Critic correction: `single_pass` now fails if the answer model skips the ROI tool call, and prompt-only controls no longer initialize or call the detector.

## 2026-07-31

- Probe manifest setup: added V*Bench/CV-Bench dry-manifest tooling in `aidan_vision.benchmarks.vision_probe_manifest`. The corrected cheap-probe manifest is `output/probe_vstar30_cv30_dry_20260731_v2/`.
- Corrected cheap-probe sample lock: 60 total samples: 30 V*Bench test examples and 30 CV-Bench test examples. CV-Bench strata are 2D Count 8, 2D Relation 8, 3D Depth 7, and 3D Distance 7 with seed `20260708`.
- Dry compute cap for the corrected cheap probe across `direct`, `single_roi_crop_only`, `iterative_roi_crop_only`, and `iterative_roi_full_tool`: 660 answer-model turns, 240 answer runs, 420 ROI tool calls, and 420 ROI detector calls. No model calls were started.
- Superseded dry manifest: `output/probe_vstar30_cv30_dry_20260731/` contains 90 samples because the first CLI used `--cvbench-per-task 15`, which produced 60 CV-Bench examples rather than the preregistered 30-example CV-Bench cheap probe.

## 2026-08-09

- Cheap-probe failure rule deviation: the approved runner preserved terminal errors and registered timeout/error rate, but the cheap-probe analysis specification did not explicitly say how a terminal condition failure enters accuracy. After the first terminal failure was observed, but before any full-run condition accuracy or contrast was inspected, the primary analysis rule was fixed conservatively: do not conditionally retry; score every terminal inference failure as incorrect and unparseable in intention-to-treat accuracy, and report failure rate separately. This post-start choice must be disclosed as a methodological deviation; complete-case deletion is not the primary analysis because it would favor the more failure-prone condition.
- Execution integrity: the valid run root is `output/probe_vstar30_cv30_local_20260808/`. It completed all 240 locked sample-condition attempts with 238 successes and two terminal failures, 382 answer turns, and 142 detector calls, below the registered caps of 660 and 420. Every one of 382 request audits used explicit serial tool policy, had a unique request ID, and redacted image payloads; every successful crop-only history passed the no-label/no-bbox/no-prompt-echo gate.
- Invalid-run exclusion: an earlier partial run allowed one answer response to emit concurrent ROI calls. It was stopped before analysis and quarantined at `output/probe_vstar30_cv30_local_20260808_invalid_parallel_roi_20260809T0139Z/` with `INVALIDATED.md`. No artifact from it enters results.
- Terminal failures: `vstar:24::iterative_roi_full_tool` exceeded four turns after three detector calls; `cvbench:2D:649::single_roi_crop_only` skipped its required tool call. Both are incorrect/unparseable in the primary intention-to-treat analysis; no conditional retry was made.
- Registered strict result: iterative crop-only minus direct was +0.150 overall, percentile-bootstrap 95% CI [0.050, 0.267]; +0.300 on V*, CI [0.133, 0.467]; and 0.000 on CV-Bench, CI [-0.133, 0.133]. Iterative crop-only minus single crop-only was +0.067 overall, CI [0.000, 0.150]; +0.133 on V*, CI [0.033, 0.267]; and 0.000 on CV-Bench, CI [-0.100, 0.100]. Full-tool minus crop-only was -0.033 overall, CI [-0.117, 0.050].
- Answer-format diagnosis: strict CV parse rates were only 0.067-0.100 because most answers began with an explicit option and then choice text. A locked post hoc leading-label diagnostic, which does not map answer text or recover thought-channel leakage, raised CV parse rates to 0.933-0.967. Under it, iterative crop-only scored 0.733 versus 0.767 direct, difference -0.033, CI [-0.133, 0.067]. The strict CV score is a protocol artifact; the normalized diagnostic is still null for ROI benefit and remains non-primary.
- V* sampling limitation: the cheap lock selected rows 0-29, not a randomized or category-stratified V* sample. All 30 are `direct_attributes`; the full 191-item set contains 115 `direct_attributes` and 76 `relative_position` items. The V* gain is evidence only for this favorable local-attribute slice and cannot support a general V* or visual-reasoning claim.
- Iteration limitation: V* iterative crop-only used one detector call on 29/30 items and three calls on one. Its four paired wins over forced single-crop all occurred on one-call items. The current result supports, at most, active ROI/query selection on local attributes; it does not show that repeated crop refinement helps.
- Interface confound: direct, single-pass, and adaptive conditions use different system prompts and tool schemas. The paired winning single/adaptive cases also received different crops because their generated localization prompts differed. Accuracy differences therefore combine visual crop content, policy prompting, query choice, and extra-turn effects.
- Statistical sensitivity: V* iterative-versus-direct had nine favorable and zero unfavorable discordant pairs (exact two-sided McNemar p = 0.0039). Iterative-versus-single had only four favorable and zero unfavorable pairs (p = 0.125), despite the percentile-bootstrap interval excluding zero. The single/adaptive contrast is not hardened evidence.
- Hypothesis disposition: broad H1 is inconclusive, H2 is weakened but open, H3/attention is unchanged, H4 becomes more plausible, and H5 was not tested. Exploration remains the correct mode.
- Next gate: do not launch the paper-scale suite or agriculture extension yet. First run a prospectively locked frozen-replay experiment on the 161 unobserved V* rows to distinguish relevant crop pixels from duplicate-full-image reconsideration and shifted-crop/zoom effects under identical answer histories.

## 2026-10-25

- **Paper framing.** The paper is a controlled audit of whether returned pixels matter in training-free planner+grounder visual tool use. It is not a new ROI method: training-free planner+detector+crop loops already exist (Visual Sketchpad 2024, DyFo, DeepScan, CVSearch).
- **Nearest 2026 audits.** These were checked at abstract level on 2026-10-25. All of them study trained single-model tool loops; none studies heterogeneous pipelines with a separate grounder:
  - Illusion of Visual Tool-Use (arXiv:2608.06270, EMNLP'26 Findings)
  - TextCall (arXiv:2608.09682): returned pixels are redundant; the call-time text scaffold carries the signal
  - VisualNeedle (arXiv:2605.26380), with its crop-black control
  The pilot's crop-only condition (no text scaffold) is the converse of TextCall's call-but-no-return.
- **V\* demoted to legacy.** V\* is near-saturated: frontier models with tools reach about 96–97% on V\*. The paper-scale suite will use HR-Bench 4K/8K as primary and needs its own preregistration after this gate.
- **Approval.** Aidan approved the frozen replay with an added black-crop control (amendment §8 in `pre-registration-frozen-replay.md`), before any frozen-replay model call.
- **Host migration.** The project moved from `<previous workspace>` to `<workspace>`. The conda envs (`gemma`, `argus`) and the pinned model snapshots were rebuilt and re-downloaded on 2026-10-25. Earlier output roots still record the old paths.
- **Implementation.** Added `frozen_replay.py`, `frozen_replay_analysis.py`, the leading-option scorer with thought-marker rejection, and server response audits. The aidan_vision suite passed 94/94 on 2026-10-25.
- Environment rebuilt 2026-10-25: the argus and gemma envs match the recorded versions (torch 2.11.0+cu130, transformers 5.5.4, openai 2.32.0, openai-agents 0.14.4). ExLlamaV3 is pinned to v0.0.29 because v0.0.30+ runs out of memory on the 5090 with this server's cache config; Gemma's VRAM matches the August run within 20 MiB. The Gemma snapshot is the `5.00bpw` branch at `9a00242f…`. The V\* dataset is at commit `d9ae62c903da0c98336e85c5ee89cd863b04b4da`. Prebuilt sm_120 wheels are in `__extras__/wheels/`.
- Frozen-replay lock created 2026-10-25 at `output/frozen_replay_dry_20261025/`, with no model access: 163 rows (smoke 2, primary 85 `direct_attributes`, secondary 76 `relative_position`). **Lock digest `a560757ef916e9254b10ae7dff261ab5f2efd6ed305626c52dd4a62221561907`.**
- **Execution deviation (2026-10-25 ~23:00, recorded before any holdout outcome was inspected).** At 22:59 a 2-hour time limit on background jobs stopped the Gemma server. By then all 163 localizations and 488 of the holdout answer requests had finished. The next three requests (vstar:127 black, selected, full) failed with `APIConnectionError`, and the runner stopped on its three-consecutive-errors guard.
  - These are execution outages, not inference failures. The pilot's terminal-failure rule targets model and protocol failures; it does not cover a harness that kills the server.
  - The three records are quarantined in `output/frozen_replay_local_20261025/quarantine/` and will be re-run with no other change.
  - A sensitivity analysis will also report them scored incorrect/unparseable.
  - This retry does not depend on any outcome: the cause is the server's termination, and no answer had been viewed.
  - Compute: 163 localization calls + 10 smoke answers + 801 holdout answer calls (vstar:189's four replays need no call because its localization failed) + 3 re-runs = 977 answer-model calls, within the 978 cap.
- The vstar:189 localization failure ("policy issued 0 registered tool calls") is a registered intention-to-treat failure: its four replay conditions score incorrect and its direct reference still runs.

## 2026-10-26: frozen-replay results

**Run.** Valid root: `output/frozen_replay_local_20261025/`, lock digest `a560757e…`, analysis in `analysis.json`.
- 805/805 holdout attempts terminal.
- 977/978 answer-model calls (including the 3 quarantined outage calls); 162/163 detector calls.
- About 2.8 GPU-hours, against a 12-hour cap.

**Registered decisions (primary stratum, 85 unseen `direct_attributes` rows):**
- **H6a supported, H6b falsified, H6c falsified.**
- Accuracy: selected crop 0.788, full image replay 0.529, shifted crop 0.459, black crop 0.494, direct 0.494.
- Selected − full: +0.259, 95% CI [0.141, 0.376], discordant 27/5, Holm p = 1e-4.
- Selected − shifted: +0.329, CI [0.212, 0.447], discordant 31/3, Holm p < 1e-4.
- Null-replication family: full − direct +0.035 and shifted − direct −0.035, both non-significant.
- Black-crop family: selected − black +0.294, CI [0.188, 0.400], discordant 27/2; black − direct 0.000, discordant 9/9.

**Interpretation.**
- The relevant crop pixels cause the local-attribute gain.
- The extra synthetic turn adds nothing: full, shifted and black replays all land at the direct reference.
- Duplicate inspection and generic zoom add nothing either.

**Secondary stratum (76 `relative_position` rows), as predicted for a one-region crop:**
- No effect: selected − full −0.026, selected − shifted +0.013.
- Difference-in-differences vs primary: +0.285 [0.118, 0.457] and +0.316 [0.149, 0.482].

**Sensitivity analysis.** Scoring the three vstar:127 outage records incorrect leaves every decision unchanged; vstar:127 is in the secondary stratum (`analysis_sensitivity_outage.json`).

**Disclosures:**
- **vstar:127 re-run.** The re-run of `selected_crop_replay` failed the one-audit-per-tag check. The first attempt's request had reached the server just before shutdown, so two audit records shared the tag. It stays an intention-to-treat failure, with no second retry (secondary stratum only).
- **vstar:189 localization failure** (the policy answered without calling the tool). Registered intention-to-treat failure for its 4 replays.

**Post hoc descriptive diagnostics (not registered, primary stratum).**

Parse failures by kind:

| Condition | Tool calls | Other |
|---|---|---|
| selected | 0 | 2 prose |
| full | 3 | 3 prose |
| shifted | 14 | 6 prose |
| black | 14 | 0 |
| direct | — | 9 prose |

Accuracy among parsed answers: selected 0.807, full 0.570, shifted 0.600, black 0.592, direct 0.553. The effect survives this decomposition.

- **Tool calls under uninformative images.** When the returned image is useless, Gemma often requests another crop. It does look at the returned pixels, which contrasts with the "calling without looking" result for trained models (arXiv:2608.06270).
- **"Prose" failures.** All of these are unclosed thought text from hitting the locked 4096-token cap (`finish_reason=length`). By condition: direct 13, full 7, shifted 6, selected 5, black 2. This slightly penalizes the direct reference.

**Next step per the project gate.** Write a separate preregistration for the paper-scale audit, which this result now justifies:
- HR-Bench 4K/8K as the primary endpoint.
- Frozen replay conditions plus TextCall-style call-but-no-return (scaffold-only).
- Label-only and bbox-only text conditions.
- Equal-budget tiling and self-consistency.
- Grounder-alone and grounder pass-through baselines.
- A second planner.
- A raised or matched token cap.

## 2026-10-30

- Study 1 code snapshot: `output/frozen_replay_local_20261025/code_snapshot_study1.tar.gz` (sha256 `8cba4761…`). Its file hashes match the smoke-gated implementation exactly. `vlm-reasoning/.git` is empty, so this tarball is the only versioned record of the Study 1 code.
- Benchmark facts are verified against primary sources in `benchmark-facts.md`.
  - HR-Bench has no released ground-truth boxes. Its images are cropped around the target objects, which biases the shifted and montage controls. It is dropped as a primary benchmark.
  - Primary: ZoomBench, 845 items, one ground-truth box per item.
  - Secondary: TreeBench, 337 items after excluding the 68 OCR items whose question is rendered into the image; single-box vs multi-box strata.
- Replay novelty is narrowed. Fixed-prefix replay already exists for trained single models: Illusion's Visual Evidence Gain (arXiv:2608.06270) and CounterCredit Tab. 9 (arXiv:2609.22910). The remaining novelty is the heterogeneous training-free pipeline, the duplicate-full-image return, the grounder label-only and bbox-only conditions, oracle crops inside the replay, and testing two planners.
- The paper-scale preregistration is drafted in `pre-registration-paper-audit.md` and awaits Aidan's approval: about 55 Gemma GPU-hours, a GPT-6 Luna second planner capped at $60, and server `MAX_SEQ_LEN` raised to 16,384 for an 8,192-token cap.

## 2026-11-01: Study 2 runner implemented (no model calls, no spend, GPUs untouched)

**Scope change from Aidan, relayed by the project coordinator.** Aidan gave the project free use of both GPUs for Study 2, but final approval of `pre-registration-paper-audit.md` waits on two things:
- He is reconsidering the models (Qwen3-VL family, a recent ~27B Qwen, gpt-oss-20b, …). the project coordinator is surveying them in `model-landscape.md`.
- He has not yet OKed the $60 Luna cap.

So the runner was built model-agnostic. No lock, smoke run, or GPU job happens until the model choice is settled.

**Code** (all under `aidan_vision/`). Suite: 122/122 pass (94 existing + 28 new) in the `argus` env.
- `benchmarks/paper_audit.py`: the runner (`lock` → `run --smoke` → `run --planner NAME` / `run --grounder-alone` → `analyze`).
  - It reuses Study 1's geometry, tool schema, tool text, lock and digest scheme, ITT rules, and atomic records.
  - Models and caps come from a JSON models file that the lock freezes: `paper_audit_models.example.json` (the drafted prereg models).
  - Planners: any OpenAI-compatible Chat Completions endpoint, or the OpenAI Responses API.
  - Grounder: a local HF model or an OpenAI-compatible server. Its bbox convention is declared:
    - `qwen25_absolute`: Qwen2.5-VL, pixels of its resized input, mapped back through the processor grid;
    - `relative_1000`: Qwen3-VL;
    - `absolute`.
- `benchmarks/paper_audit_analysis.py`: the H7–H12 families (Holm within planner × benchmark) and every §5 descriptive analysis.
- `vlm/__init__.py`: shared grounding prompts and `box_to_pixels`.
- `vlm/local.py`:
  - explicit `max_pixels`, passed per image to qwen_vl_utils;
  - an init guard that it equals the processor's value, since boxes map back through that grid;
  - `bbox_convention`;
  - `answer()` for `grounder_alone`.
- `vlm/openai_compatible.py`: the remote grounder.
- `gemma_server.py`:
  - `GEMMA_MAX_SEQ_LEN` env var (default stays 10,240);
  - sampled decoding when a request sets `temperature` (with `seed`);
  - the response audit records `sampler` and `max_seq_len`, so the smoke gate can verify both.
  - Study 1 never sent `temperature`, so its behavior is unchanged. Study 1's exact code is the 2026-10-30 tarball.

**Verified facts behind implementation choices:**
- Qwen `max_pixels`: the pinned snapshot's `preprocessor_config.json` and qwen_vl_utils 0.0.14 (16,384 × 28²) both give 12,845,056, matching the prereg. transformers' class default (1,003,520) is not used.
- The Gemma server was greedy-only (`ArgmaxSampler`; it ignored `temperature`). Without the server change, `direct_sc3` would have produced three identical greedy samples.
- `run_oas` in crop-only mode redacts the tool arguments (`_roi_context_filter`). The natural single-pass history is therefore Study 1's replay layout. `end_to_end_single` calls `run_oas` itself, capped at 2 turns.
- **GPT-6 Luna** (`gpt-6-luna` appears in `GET /v1/models`; free listing, not a model call):
  - It is a reasoning model.
  - Its model page says "Chat Completions supports function calling only with `reasoning_effort` set to `none`" and "Use the Responses API for … function calling."
  - The runner therefore sends Luna through the Responses API at `reasoning.effort = medium`.
  - Price: $0.10/M input, $0.50/M output (developers.openai.com/api/docs/pricing, 2026-11-01). Cached input is billed at the full rate here, which overstates cost.
- TreeBench prompt layout follows the official `inference_treebench.py`: `question + " Options:\n" + options`.
- Field formats checked via datasets-server on 2026-11-01:
  - TreeBench images are base64 JPEG strings; `target_instances` is a JSON string; options run up to K.
  - ZoomBench `response` is a bare letter, or an integer string for `blank` items.

**Implementation decisions (each disclosed; confirm at lock review):**
- **Scoring:**
  - Leading option letter, restricted to the item's own letters (TreeBench has up to 11 options, so "I think…" must not parse as option I).
  - Leading integer for counting items.
  - Thought markers rejected (Gemma's plus `<think>`).
- **`direct_sc3` vote:** majority over parsed samples; ties go to the earliest sample; an errored sample is an unparsed vote.
- **Failed localization:** every frozen condition scores incorrect, oracle included (Study 1's ITT rule).
- **Smoke rows:**
  - The 3 items are the largest image per benchmark plus the largest ZoomBench counting image.
  - They come from the evaluated set, since no spare holdout exists.
  - Smoke outputs live under `smoke/`, are never analyzed, and the main run redoes those items.
- **Oracle crop:** `crop_roi` on the clipped ground-truth box (TreeBench: the union), letterboxed to the selected crop's dims if they differ.
- **Subset:** 25% per benchmark (211 ZoomBench, 84 TreeBench), seeded, fixed in the lock.
- **Caps:**
  - Per planner: the exact planned calls + 1% slack, a dollar cap (API planners), and a GPU-hour cap (local planners). Every planner needs one or the other.
  - Grounder calls are capped per planner; `grounder_alone` has its own cap.
  - Dollar cap: before each call the runner reserves 50k input + 8,192 output tokens.
  - `run_oas` exposes no usage, so API `end_to_end_single` calls are charged at that reserve. That is about $5.4 of the $60.
- **Media types:** each image is sent with its true media type (Study 1 labelled every original as PNG). `run_oas` keeps its own PNG label.
- **Verdict rules.** The analysis code encodes my reading of §2:
  - H8, H9 and H11 are support / not-supported.
  - H10 is falsified when montage and selected are equivalent.
  - H7's falsification rule is Study 1's: a tie with CI [0, 0] counts as falsified.

**Problems found in the draft prereg** (listed for Aidan in STATUS):
1. **`tile_montage` as written duplicates `full_image`.**
   - Four quadrants letterboxed into a 2×2 grid at the crop dims have exactly the full image's scale (S/W).
   - The two differ only by black gutters, so H10 adds almost nothing beyond H7's selected − full contrast.
2. **Luna needs the Responses API** (see above).
   - Also unknown: whether Luna accepts `temperature = 0.7` at medium effort. If the smoke run rejects it, `direct_sc3` for Luna needs a disclosed deviation.
3. **The grounder budget is undercounted.**
   - Each planner localizes separately: per planner, 1,182 localizations + 295 end-to-end + 6 smoke = 1,483. Both planners: 2,966.
   - `grounder_alone` adds 1,185 (1,182 items + 3 smoke).
   - Total about 4,150 grounder calls, against 2,364 in §6. Still a few GPU-hours on the 4090.
4. **Self-consistency needed a server change** that §3 does not mention (above).
5. **The proposed Gemma GPU-hour cap of 70 h** (1.25 × the 55 h estimate) needs Aidan's OK.

**2026-11-01, later: decision rules revised after the project coordinator's review of `decide()` against §2.**
- H7, H10 and H12 already matched §2.
- H8: added the §2 falsification rule. H8 is falsified if scaffold_only beats direct by the support rule, or is within ±3 of selected; otherwise inconclusive. Previously it collapsed to `not_supported`.
- H9, new falsification condition: label_only within ±3 of direct inside the leakage stratum.
- H11, new falsification condition: oracle within ±3 of selected.
- H11's concentration clause is now implemented: a DiD of (oracle − selected) between IoU < 0.1 and IoU ≥ 0.1 items, with CI lower bound > 0. Support requires both clauses.
- The prereg §2 draft is revised to match. Suite: 127/127 pass.
- **Model survey** (the project coordinator, `model-landscape.md`):
  - Gemma-4-31B sees each image at 280 soft tokens (~0.65 MP), so Study 1's crop gain is relevant pixels restored at higher effective resolution.
  - Its proposed additions await Aidan, and none are implemented: Qwen3.8-27B as a planner, Qwen3-VL-8B as a grounder, an H13 on visual budget, and H10 as four zoomed tiles.

## 2026-11-05: Aidan approved the Study 2 model choice and design changes (relayed by the project coordinator)

**Aidan's approval, 2026-11-05**, of all five items, as relayed by the project coordinator:
1. **Models.**
   - Gemma-4-31B + Qwen2.5-VL-7B stay the primary pair.
   - Qwen3.8-27B is added as a second planner: a new ExLlamaV3 v1.6.6 env, a server fork for Qwen's tool and thinking formats, a locked `max_pixels` cap, and `preserve_thinking=False`. Gemma's env stays pinned.
   - Qwen3-VL-8B-Instruct is added as a second grounder (`relative_1000`).
2. **New H13:** the planner's visual budget moderates the crop effect. Predicted: a smaller selected − full gap for full-resolution Qwen3.8 than for 280-token Gemma, tested as a cross-planner difference-in-differences. We write the exact estimand and thresholds in the prereg.
3. **H10 redesigned as four zoomed tiles:** a 2×2 grid of the full image, returned as four tile images in one tool return, each tile through the same pad/upscale pipeline ("zoom everywhere vs choose a region").
4. **GPT-6 Luna stays** as the frontier planner,, with a hard $60 cap enforced in code.
5. **GPU budget:** about 120–200 GPU-hours, with free rein over both GPUs; entitlement-gating defers to Study 2.

Next, per the same message: finalize the prereg (these changes, the corrected grounder count, the caps), implement the Qwen3.8, Qwen3-VL and four-tile changes with tests, then lock, smoke and run in resumable terminal stages. Come back to Aidan and the project coordinator only if something deviates materially (a model fails to load, a cap would be exceeded, the design has to change).

Pinned revisions (HF API, 2026-11-05): `turboderp/Qwen3.8-27B-exl3` branch `5.00bpw` = `a35e75a7…` (same bpw as the Gemma quant); `Qwen/Qwen3-VL-8B-Instruct` = `0c351dd0…`; base `Qwen/Qwen3.8-27B` = `1d4bf0f2…`. ExLlamaV3 wheel: `exllamav3-1.6.6+cu128.torch2.11.0` (release 2026-10-31). Setup log: `output/setup_20261105/`.

**2026-11-05: implementation of the approved changes.** Suite: 133/133 pass in the `argus` env.
- **Second grounder** (`paper_audit.py`):
  - The models file now takes `grounders` (a list; the first is primary) and `visual_budget_contrast` (H13's planners, low budget first).
  - Planner P under a further grounder G runs in `P@G`. It re-grounds P's saved primary query, with no planner call, and answers only `selected_crop`, `shifted_crop`, `label_only` and `bbox_only`.
  - The primary localization record now keeps the query even when grounding fails, so G can still answer it. If P issued no query, G's localization is an ITT failure.
  - Its cells reuse P's grounder-independent rows; H9/H11 covariates come from G's box.
  - Caps count P's calls under every grounder; `grounder_alone` is capped per grounder.
- **H10 as four zoomed tiles:**
  - `zoomed_tiles` = the 2×2 grid boxes of the full image, row-major, each through `crop_roi`.
  - All four go in one user message after the tool text. Each image condition's replay record is now a list of images, and the request check compares the ordered list of evidence hashes.
  - The tool text stays `ROI image returned.`, so that only the evidence differs.
- **H13** (`paper_audit_analysis.py`): `cross_planner_did` (item-paired bootstrap, 10,000 resamples) and `decide_h13`. Descriptive: oracle − full on ZoomBench, selected − full on TreeBench. Cells are now keyed planner/benchmark/grounder.
- **CLI:**
  - Smoke runs per planner (`run --smoke --planner P`), because Gemma and Qwen3.8 cannot share the 5090.
  - `run --smoke --grounder-alone`, then a new `gate` command, checks everything.
  - `--grounder` restricts a run to one grounder.
  - Each smoke planner run records VRAM while both its server and its grounder are resident; the gate requires ≥ 1 GiB headroom on every GPU.
- **`qwen_server.py`:** a fork of `gemma_server.py` for ExLlamaV3 1.6.6.
  - Thinking is split at `</think>`.
  - Qwen XML tool calls are parsed by `server_protocol.parse_qwen_output`, which is unit-tested.
  - `preserve_thinking=False` is locked.
  - `config.vision_pp.max_pixels` = 4,194,304, locked via `QWEN_MAX_PIXELS`.
  - Context 32,768.
  - Real token usage is returned.
  - Every response audit records the max_pixels, seq len, sampler, and original/processed size per image.
- **`vlm/local.py`:** qwen_vl_utils now resizes on the processor's own patch size (14 px for Qwen2.5-VL, as before; 16 px for Qwen3-VL). Before this, Qwen3-VL images would have been resized on the wrong grid.

**Implementation decision (disclosed): letter instruction on multiple-choice items.**
- Neither ZoomBench's `query` nor TreeBench's official layout asks for an option letter (checked on rows via datasets-server, 2026-11-05).
- The registered parser maps no option text to letters (Study 1's rule).
- Qwen3.8 answered "dove" instead of a letter on 2 of 3 early calibration items that lacked an instruction (`output/qwen38_calibration_20261105/medium_no_instruction_partial.json`).
- Every MC item now ends with Study 1's V\* line: `Answer with the option's letter from the given choices directly.` Counting items already ask for Arabic numerals.
- This is the same for every planner and condition.

**Pre-lock calibration of Qwen3.8 (spent V\* `direct_attributes` items, not study data).**
- Setup: medium effort, greedy, server as locked.
- Raw outputs: `output/qwen38_calibration_20261105/medium.json` and `medium.log`; server audits in `output/qwen38_loadtest_20261105/request_audit`.
- Per call type (mean seconds, mean output tokens):

| Call | Seconds | Output tokens |
|---|---|---|
| Localization | 2.9 | 101 |
| Direct | 2.5 | 73 |
| Selected crop | 3.0 | 58 |
| Four tiles | 6.1 | 86 |

- Every localization returned exactly one parseable tool call. Every answer parsed. No truncations.
- Accuracy was at ceiling (V\* is saturated, as expected).
- About 3.6 s per call, so ≈ 22 GPU-hours for 22,224 calls. Cap set to 45 GPU-hours.
- Medium effort is kept to match Luna. The template default is `xhigh`.

**Pre-lock grounder check** (`output/qwen3vl_grounding_check_20261105/results.json`): the 20 first V\* `direct_attributes` targets, grounded by name.

| Grounder | Mean IoU with the V\* box | IoU ≥ 0.5 |
|---|---|---|
| Qwen3-VL-8B (`relative_1000`) | 0.69 | 14/20 |
| Qwen2.5-VL-7B | 0.70 | 17/20 |

The 0–1000 mapping is correct.

**VRAM:** the Qwen3.8 server holds 21.9 GiB on the 5090 at a 32k context (nvidia-smi, idle after load).

**Prereg finalized** (`pre-registration-paper-audit.md`, 2026-11-05):
- H10 redesigned;
- H13 estimand and thresholds:
  - supported: DiD ≥ 5 points with CI lower bound > 0;
  - falsified: within ±3 with the CI spanning 0, or CI upper bound < 0;
  - inconclusive otherwise;
- second grounder as a registered robustness replication;
- the Qwen template's empty-think asymmetry for text-only conditions, verified by rendering;
- corrected budget: per planner 22,224 planner calls (cap 22,447) and 2,668 grounder calls (cap 2,695); `grounder_alone` 1,185 per grounder (cap 1,197);
- caps: Gemma 90 GPU-hours, Qwen3.8 45 GPU-hours, Luna $60.

**2026-11-05, first lock attempt failed; two corrections before any study call.**
- The lock stopped on ZoomBench item 477 (id `2e0304061d079575c689b86916217248`), "Is there a person visible on the sailboat?". Its options are A. no and B. yes, but its gold label is "D". A full scan of the 845 items found no other gold outside its options. **Item 477 is excluded** (`ZOOMBENCH_INVALID_IDS`), leaving 844 ZoomBench items and 1,181 in total.
- **The instruction entry above is corrected.** The earlier claim that ZoomBench queries lack a letter instruction rested on 3 rows and was wrong. 489 of the 621 MC queries end with ZoomBench's own line, "Answer with the option's letter from the given choices." (488 of the 620 kept).
  - The runner now appends that same ZoomBench line, never twice, to the 132 MC items without it and to every TreeBench item.
  - It replaces Study 1's V\* wording, which ended in "…directly."
- The prereg counts, calls and caps are recomputed for 1,181 items: 22,206 planner calls per planner (cap 22,429); 2,666 grounder calls per planner (cap 2,693); `grounder_alone` 1,184 per grounder (cap 1,196).
- Final calibration (all 20 items, 80 calls): 3.68 s per call; 60/60 answers parsed; 20/20 localizations returned a tool call; 0 truncations.
- **TreeBench option letters** (second lock attempt stopped on item 330). TreeBench's per-letter fields disagree with the displayed `multi-choice options` string on 6 non-OCR items:
  - 330 and 252: a mid-line "B." shifts the fields by one letter (330's gold, D, was missing from the fields).
  - 107 and 124: the displayed "D. None" option is missing from the fields.
  - 223: letter prefixes are repeated inside the field text.
  - 286: the displayed string has no "X." markers.

  The model is shown the displayed string, so option letters and texts are now parsed from it (`treebench_options`), with mid-line letters allowed. The fields are used only when the string has no markers (286). All 337 golds are now among the parsed options. With the fields, a correct "D" on 107 or 124 would have been unparseable. Item text sent to models is unchanged.

**2026-11-05: dry lock built.** `output/paper_audit_lock_20261105`, digest **`3c323e28b20a39400b0a5a999a885f8a4fbcf0b36c61ee18be0543340401b797`**.
- Models file: `output/paper_audit_models_20261105.json`, a copy of the example.
- Data revisions: ZoomBench `b788097e57d3…`, TreeBench `a4eb437ab71d…`.
- 1,181 items (844 + 337); 295 subset items.
- 2 smoke rows: zoombench:590 (12,500 × 5,000, counting) and treebench:83 (4,577 × 1,500). The largest ZoomBench image is also its largest counting item, so the draft's "3" is 2.
- Every one of the 957 MC items carries the letter instruction exactly once.
- Caps:
  - 22,407 planner calls and 2,690 grounder calls per planner;
  - `grounder_alone` 1,195 per grounder;
  - Gemma 90 GPU-hours, Qwen3.8 45 GPU-hours, Luna $60.
- The prereg §6 arithmetic now matches the lock.

**2026-11-05: smoke probe on lock `3c323e28`; Qwen3.8 cap raised; re-locked.**
- Qwen3.8 smoke on lock `3c323e28` ran under both grounders. Raw outputs: `output/paper_audit_probe_20261105_lock3c323e28/`. The lock itself is kept as `output/paper_audit_lock_20261105_superseded_3c323e28`.
  - Every call succeeded; no failures, no thought leakage.
  - VRAM headroom on GPU 1, with Qwen3.8 on GPU 0 and the grounder on GPU 1: 1,538 MiB (Qwen2.5-VL) and 1,288 MiB (Qwen3-VL). Both are above the 1,024 MiB gate.
  - ZoomBench item 590: 3–13 s per call, about 75 output tokens.
  - TreeBench item 83 (the largest image, a relational question): 1–3k output tokens and 15–100 s per call.
  - On TreeBench item 83, `label_only`, `bbox_only` and (under Qwen3-VL) `shifted_crop` re-called the tool instead of answering. These are unparseable under the registered rule and counted in the §5 re-request rate.
- The V\* calibration (≈ 25 GPU-hours) therefore underestimated TreeBench. The projection is ≈ 70 GPU-hours, above the 45 h cap.
- **Cap raised to 90 GPU-hours** before any main-phase call. The local caps sum to 180 h, inside Aidan's approved 120–200, so the project coordinator and Aidan are informed rather than asked.
- **Re-locked:** `output/paper_audit_lock_20261105`, digest **`2c5ed05e563281b0d144f2f254284bebf9ec9d4c54d40d7aad3b0981faf2d8b2`**. Identical to `3c323e28` except qwen38 `gpu_hours_cap` 90. Smoke is redone on this lock.

**2026-11-05: Luna smoke probe on lock `2c5ed05e`; two forced Luna deviations; re-locked.**
- Raw outputs: `output/paper_audit_probe2_20261105_lock2c5ed05e/` (Gemma, Qwen3.8 and Luna smoke). Gemma and Qwen3.8 were clean.
  - Gemma's ZoomBench calls took 2–5 s, much faster than Study 1's 10.3 s average. Its TreeBench calls took 11–92 s.
- **Luna rejects `temperature`.** Exact error: "Unsupported parameter: 'temperature' is not supported with this model." This was flagged as unknown on 2026-11-01.
  - `PlannerSpec.supports_temperature = false` for Luna: its SC3 sends 3 independent requests with no temperature or seed, at Luna's default sampling.
  - Only the descriptive equal-budget comparison uses SC3, so no hypothesis changes.
- **Luna rejects images over 30,000 patches.** Exact error: "The image you provided requires 61387 patches after processing, exceeding the limit of 30000."
  - The arithmetic shows 32-px patches: 12,500 × 5,000 px = 391 × 157 = 61,387.
  - Only zoombench:590 exceeds the limit. At 62.5 MP it is about 3× the next-largest image (22.1 MP), and it is a smoke row and in the subset.
  - `max_image_patches = 30000`: any image over the limit is downscaled, aspect kept, for Luna only. This covers its base image, its zoomed tiles and its `end_to_end_single` input, as a fitted copy. The count is recorded per outcome.
- Smoke cost so far (Luna, 2 rows, partial): $0.06 for 28 calls.
  - About 8.4k input / 0.8k output tokens per single-image TreeBench call, and 44k input tokens per four-tile call.
  - Projected full Luna spend ≈ $40–50 including the e2e reserve, under the $60 cap. It is re-estimated from the real smoke.
- These are forced by the API and change no hypothesis, so they are treated as disclosed deviations rather than design changes. the project coordinator and Aidan are told. **Luna's main run waits for their acknowledgement**; Gemma and Qwen3.8 proceed.
- **Re-locked:** `output/paper_audit_lock_20261105`, digest **`1ce867fd38fc738c003ba2492320478eacb96d02d25fbc2cf0ed87a6b1125aa5`**. It adds only the two Luna fields to `2c5ed05e`. Every smoke stage is redone on it. Suite: 136/136.

**2026-11-05: smoke gate passed on lock `1ce867fd`; main run started.**
- Smoke gate: `output/paper_audit_run_20261105/smoke_gate.json`, `passed: true`, 0 errors. It covers all 6 planner × grounder runs plus `grounder_alone` for both grounders.
- Minimum VRAM headroom: 1,288 MiB on GPU 1 (Qwen3-VL resident).
- Luna smoke spend: $0.17, including the e2e reserve. 23 images were downscaled, all from zoombench:590.
- Luna spend projected from every locked image's dimensions at 1 input token per 32-px patch: ≈ $25 (input $12, output $7.5, e2e reserve $5.4).
- Main stages started in a terminal session (`output/paper_audit_stages.sh`): Qwen3.8 → `grounder_alone` → Gemma. Luna is held for acknowledgement of its two deviations.
- the project coordinator (2026-11-05) has no objection to Luna deviations (a) and (b): both are API-forced and disclosed, and neither touches a registered hypothesis. the project coordinator is asking Aidan to acknowledge them and will relay his answer. **Luna stays held until Aidan acknowledges.**

**2026-11-06: Qwen3.8 main stage finished (exit 0).**
- The stage ran 2026-11-05 05:53 to 2026-11-06 22:26 UTC: 40.5 h wall-clock on GPU 0, against a 90 GPU-h cap. Logs: `output/paper_audit_run_20261105/logs/main_qwen38.log`, `stages.log`.
- Primary run `main/qwen38` (grounder qwen25):
  - 1,181/1,181 items localized, 1,170 replays locked.
  - 11 items (7 ZoomBench, 4 TreeBench) failed localization ("policy issued 0 registered tool calls"). They are scored ITT as unparseable in every replay condition.
  - 13,581 result rows; 16,135 planner calls; 28.2 planner-hours.
- Second-grounder run `main/qwen38@qwen3vl`: 1,181/1,181 grounded; 4,724 rows over 4 grounded conditions; 4,680 planner calls; 7.3 planner-hours.
- No unhandled errors and no truncation problem: 3 rows hit `length`.
  - The log has 2 tracebacks, both handled. In `end_to_end_single`, the one-ROI cap refused a second ROI request (4 refusals).
- **Unparseable rows are mostly the planner issuing another tool call instead of answering.** Under Study 1's parser, carried into this prereg, these count as unparseable and score as wrong under ITT. The re-request rate is a registered secondary outcome. Rows, primary run, ZoomBench / TreeBench:

  | Condition | ZoomBench | TreeBench |
  |---|---|---|
  | bbox_only | 136 | 62 |
  | full_image | 75 | 19 |
  | shifted_crop | 84 | 33 |
  | black_crop | 68 | 40 |
  | label_only | 29 | 43 |
  | zoomed_tiles | 28 | 5 |
  | oracle_crop | 8 | 4 |
  | selected_crop | 3 | 4 |
  | scaffold_only | 3 | 7 |

  - Each condition also has 7 + 4 empty rows from the 11 localization failures.
  - The tool-call count is far higher for full_image (75) than for selected_crop (3). So part of Qwen3.8's ITT sel−full gap on ZoomBench will be re-requesting rather than wrong answers. The registered conditional-on-parse accuracy separates the two. No analysis change.
- `grounder_alone` started at 22:26 on GPU 1. Gemma follows on GPU 0.

**2026-11-06: `grounder_alone` finished (exit 0), 22:26–23:08 UTC on GPU 1.** Each grounder produced 1,181/1,181 rows, all parsed, with no errors (`main/grounder_alone/{qwen25,qwen3vl}/`). Gemma main started at 23:08:46 on GPU 0.

**2026-11-07: Aidan approved the Luna stage, relayed by the project coordinator.** The approval covers both API-forced deviations:
- (a) `direct_sc3` takes 3 samples at Luna's default sampling, with no temperature or seed.
- (b) zoombench:590 is downscaled for Luna only (30,000-patch limit), and every resize is counted.

Luna runs under the hard $60 cap in code. Its planner is the API. Only grounding is local (GPU 1), and the Gemma stage also grounds on GPU 1, so the work is split by grounder in `output/paper_audit_luna.sh`, with no GPU contention:
- **qwen25 pass:** starts once Gemma's primary localization is complete and GPU 1 is free (< 1,000 MiB used).
- **qwen3vl pass:** starts only after the Gemma stage exits, so it cannot overlap Gemma's own qwen3vl grounding.

**2026-11-07: Luna localization done; Gemma is projected to approach or exceed its 90 GPU-h cap (flagged, not yet hit).**
- **Luna qwen25 pass.** 09:11–~12:50 UTC: 1,181/1,181 localized with 0 errors, and 1,181 replays locked. GPU 1 was freed afterwards. Spend at 12:57 was $5.96. API answering continues.
- **Gemma replay answering is slow because of greedy repetition loops in the thinking channel.**
  - Of the first 990 replay rows (ZoomBench), 34 (3.4%) ran to `max_tokens` 8192, with `finish_reason` `length` (about 230 s each). They account for 1.94 of 4.42 planner-hours.
  - Example: `main/gemma/results/zoombench_78/black_crop.json` repeats "Let me look at the blue sign again… maybe it's 6/15" until the limit.
  - These rows are unparseable and score as wrong under ITT, as registered. The protocol is unchanged.
  - The Gemma server has no loop stop. Qwen3.8's does (`stop_on_loop`). Adding one now would change the locked protocol mid-run.
- **Cap accounting.** The cap counts summed `planner_seconds`. Gemma so far: localization 6.14 h, results 7.49 h, smoke 0.16 h, total ≈ 13.8 h.
- **Projection.**
  - On the same 89 items, Gemma's replay planner-time is 2.97× Qwen3.8's.
  - Qwen3.8's replay hours were ZoomBench 15.1, TreeBench 11.9 and the qwen3vl pass 7.3.
  - Gemma total ≈ 85–110 h. The range is set by whether TreeBench runs 1.5× or 3× Qwen3.8; at 3× it is ≈ 109 h.
  - The code stops Gemma at 90 h (`CapReached`). At the high end that is partway through TreeBench or the qwen3vl pass.
- **Action.** Gemma keeps running within the approved cap; nothing spent is wasted under any decision. Raised with the project coordinator and Aidan for a decision before the cap is reached. Recommended: raise Gemma's cap to 130 h as a disclosed deviation. Total GPU use would then be ≈ 37 h (Qwen3.8) + ≤ 130 h (Gemma), inside the approved 120–200 GPU-h.

**2026-11-08: Aidan approved raising Gemma's planner cap from 90 to 150 GPU-h (disclosed deviation), relayed by the project coordinator. Re-locked.**
- **Reason:** greedy repetition loops in Gemma's thinking channel run to `max_tokens` 8192 (entries of 2026-11-07); the projection, revised to ≈ 110–135 planner-h, exceeds the locked 90 h.
- **Old lock:** `output/paper_audit_lock_20261105`, digest `1ce867fd38fc738c003ba2492320478eacb96d02d25fbc2cf0ed87a6b1125aa5`.
- **New lock:** `output/paper_audit_lock_20261108`, digest `19a510b3516fde5e7f3971f8ca2dab84570ce36d9e6208d735a8a1dccc0115f0`.
  - `manifest.json` is byte-identical (images still resolve to the old lock's `images/`, so the image inventory hash is unchanged).
  - `plan.json` differs in exactly two values: `models.planners[gemma].gpu_hours_cap` and `caps.planners.gemma.gpu_hours`, 90 → 150. Condition orders, seeds, prompts and every other cap are unchanged (checked with `diff`).
  - `lock.json` differs only in `plan_sha256`. A dry run validated the new lock.
- **Switch-over, 03:15 UTC.** Gemma stood at 26.0 planner-h and 4,061 result files when its runner was stopped (the in-flight request was lost; records are written atomically, so the run resumes at the next unwritten row). Gemma resumed on the new lock in a terminal session (`output/paper_audit_gemma_resume.sh`) and wrote new results within minutes. `output/paper_audit_pa.sh` now points to the new lock; `paper_audit_stages.sh` is superseded.
- **Not changed, as instructed:** no loop stop is added to the Gemma server mid-run; Gemma's qwen3vl pass still runs. Qwen3.8 (37.1 planner-h) and Luna ran or run under plan entries that are identical in both locks.
- **Budget:** Qwen3.8 37.1 h + Gemma ≤ 150 h + grounders ≈ 187–190 GPU-h, inside the approved 200. If the projection points past 200 total, stop and come back to Aidan and the project coordinator before reaching it.

**2026-11-08: Standing approval for VLM work, and Study 3 direction (relayed by the project coordinator).** Aidan: "I approve everything related to VLM. We can do whatever we want." Caps, deviations and design no longer need advance approval. Every decision and deviation is still logged here, milestones still go to the project coordinator, and spend is a judgment call.
- New direction: Study 3 explains *why* the crop pixels matter. Four candidate explanations: resolution/information, clutter, attention, reference/pointer. Two parts: black-box replay decomposition and white-box mechanism.
- The draft is `pre-registration-mechanism.md`, written before any Study 2 accuracy was computed or viewed. Its blindness statement lists what was seen: operational rates and `grounder_alone` counts.
- No GPU until Study 2 is terminal.
- Key choices, with reasons, are in the draft's §2:
  - evidence built from the ground-truth padded box;
  - a within-model budget arm, Gemma@280 vs Gemma@1120;
  - ZoomBench only;
  - white box on Qwen2.5-VL-7B (no DeepStack), single-turn.

**2026-11-08: Study 3 draft revised after the project coordinator's review.**
- The black-box chain is registered as a sequential decomposition with a fixed order: A = full → boxed → masked → crop_lowres → oracle.
- A second ordering B (full → distractor_set → distractor_set_boxed → oracle) checks the pointer and clutter shares. They agree if the signs match and the CI of the A − B difference includes 0.
- A two-ordering (partial) Shapley average is reported descriptively.
- New limitation: the white-box model's mechanism is assumed, not shown, to transfer to the Study 2 planners.
- No other changes.

**2026-11-08: Luna main, qwen25 pass, finished at 06:44 UTC (exit 0).**
- 13,581 result rows plus 1,181/1,181 localizations; $18.14 spent so far, against the $60 cap.
- Operational outcomes only; no accuracy viewed:
  - 15,575 planner outcomes finished `completed` and 70 with `tool_calls` (re-requests, scored ITT as registered);
  - 0 length truncations, 0 errors;
  - resizes only on zoombench:590, as registered.
- The qwen3vl pass starts after the Gemma stage exits (`paper_audit_luna.sh`).

## 2026-11-10 — Luna qwen3vl launcher guarded on credential availability

- Gemma status at 04:10 UTC: the primary-grounder pass is complete (13,581 results, 73.9 planner-h), and the qwen3vl pass is under way. Projected ~95 Gemma planner-h, ~140 GPU-h total.

## 2026-11-10 — GPU plan after Study 2 (Aidan, via the project coordinator)

- Once Study 2 is terminal, GPU 0 (RTX 5090) is reserved for Study 3's planner replays (Gemma@280, Gemma@1120, Qwen3.8).
- GPU 1 (RTX 4090) becomes a shared queue that the project coordinator runs one job at a time: reward-audit, world-models, and Study 3's white-box stage (~8–15 GPU-h).
- We notify the GPU queue's coordinator when the Study 2 grounder stage frees GPU 1 (the end of Luna's qwen3vl pass), and asks for a GPU 1 slot before the white-box stage. The Study 3 prereg §2 item 6 now says this.

## 2026-11-10 22:35 UTC — Gemma main stage terminal

- `gemma main exit 0`. Planner time: 92.1 h against the 150 cap. That is 73.9 h for the qwen25 pass (67.7 replay + 6.1 localization) and 18.2 h for the qwen3vl pass. Results: 13,581 (qwen25) and 4,724 (qwen3vl, four box-dependent conditions).
- Operational counts only; no accuracy was computed or viewed:
  - Localization errors: 21/1,181 (qwen25) and 22/1,181 (qwen3vl).
  - Answers cut off at the token cap (finish_reason `length`): 369 (qwen25), spread across all conditions at 8–46 each; 122 (qwen3vl).
  - Re-request tool calls: 299 (qwen25; shifted 137, black 123) and 157 (qwen3vl; shifted 144).
  - Unparseable answers: 880 (qwen25) and 372 (qwen3vl). Both counts include the truncations and tool calls.
- The Gemma server was stopped and GPU 0 freed. The guarded launcher started Luna's qwen3vl pass at 22:35:51.

## 2026-11-11 — Study 3 Part A locked early (start-timing deviation)

- **Why early:** the project coordinator suggested starting Study 3 while Study 2's last stage runs. That stage is Luna's qwen3vl pass, which is API-only, and GPU 0 is idle. The draft's "after Study 2 is terminal" gate existed for GPU contention, not blindness. Study 2's `analyze` has not run, and no Study 2 accuracy has been computed or viewed. The deviation is disclosed in prereg §0 under Aidan's standing approval of 2026-11-08.
- **Harness:** `aidan_vision/benchmarks/mechanism_audit.py`, a new module that reuses Study 2's audited call path through a `PlannerRunner` subclass. Tests: `tests/test_mechanism_audit.py`, 12 tests; the full suite passes 148/148. No file in Study 2's implementation hashes changed: I checked every source hash against a pre-change snapshot, and Study 2's smoke-gate hashes still match.
- **Pre-lock amendments** (prereg §10, written before any Study 3 call):
  - Evidence dimensions follow each planner's Study 2 anchors. The oracle size differed on 92–102 of 844 items per planner.
  - Failed Study 2 histories are scored incorrect by intention-to-treat.
  - The factor f reduces to padded side / longer side.
  - The distractor rule and the drawing rules are specified.
  - Gemma@1120 runs from a separate Hugging Face cache (`output/models/gemma1120_hub`), with only `processor_config.json` and `config.json` changed. It is served on port 1236 by the unchanged `gemma_server.py`.
- **Lock:** `output/mechanism_lock_20261111`, digest `22ba6bf93f19484cddee858b29d30d48dac0696e73e773a90c2f379063664692`. The prereg's sha256 is frozen in the plan (`95f797fd…`). The arms config is `output/mechanism_arms.json`, with caps Gemma@280 40 GPU-h, Gemma@1120 85, Qwen3.8 20 and Luna $20. The lock holds 844 items and 17 GB of evidence images. Every rebuilt `full_image` and `oracle_crop` matched Study 2's hashes.
  - f = 1 on 38 items; median f 0.30, minimum 0.014.
  - Distractors: 3 on 778 items, 2 on 42, 1 on 23 and 0 on 1; on that last item `distractor_set` is the oracle crop alone.
  - Usable histories: Gemma 840/844, Qwen3.8 837/844, Luna 844/844.
- **Correction to prereg §10.7:** Study 2's largest ZoomBench image is also its largest counting item. The smoke set is therefore one row, `zoombench:590`. It is the largest image, which is what the Gemma@1120 VRAM check needs.
- **Scripts:** `output/mechanism_pa.sh`, `mechanism_stages.sh smoke|main` (GPU 0, one server at a time, with a soft-token preflight before each Gemma server) and `mechanism_luna.sh smoke|main` (API). GPU 1 is not used and is held for the project coordinator's queue.
- 00:50 UTC: smoke gate passed (Gemma@1120 VRAM 27.2/32.6 GB on the largest image; preflight max_soft_tokens 1120/280). Main runs started: GPU arms (mechanism_stages.sh main) and Luna (mechanism_luna.sh main).

## 2026-11-11 — Study 3 Part A analysis code written (before any Study 3 or Study 2 accuracy)

- **Module:** `aidan_vision/benchmarks/mechanism_audit_analysis.py` (CLI: `python -m aidan_vision.benchmarks.mechanism_audit_analysis --lock-dir … --lock-digest … --output-dir …`). It is a separate file so `mechanism_audit.py`, whose hash the queued Gemma@1120 and Qwen3.8 runs check at start, stays unchanged; I re-checked that `implementation_hashes()` still equals the smoke gate's. Tests: 5 new; the suite passes 153/153.
- **Blindness guard:** the analysis reads Study 2's `full_image`, `oracle_crop` and `direct_one_turn` results as anchors for Gemma@280, Qwen3.8 and Luna, which are Study 2 accuracies. It therefore refuses to run until Study 2's `analysis.json` exists and every Study 3 attempt is terminal.
- **Choices the prereg left open (fixed now, before any data):**
  - Bootstrap seed 20261112 (the prereg's other seeds are 20261108–20261111); 10,000 resamples, as in Study 2.
  - H17 is two-sided: `supported_negative` when the difference is ≤ −5 points, the CI upper bound < 0 and the Holm p < 0.05.
  - H18a uses H13's rule (DiD ≥ 5 with CI lower bound > 0; falsified if the CI upper bound is < 0 or the DiD is within ±3 with the CI spanning 0).
  - H18b is supported when both the H15 and H16 DiDs are ≤ +3 points ("≤ 0 or within ±3"), falsified when either is ≥ 5 with CI lower bound > 0, and inconclusive otherwise.
  - H18c: at each Gemma budget, the larger of H15 and H16 is picked by point estimate, and the paired CI of H14 − that contrast is computed. It is supported when the CI is above 0 at 280 and below 0 at 1,120, falsified when either CI excludes 0 in the wrong direction, and inconclusive otherwise.
  - Ordering agreement and the partial Shapley average are computed as paired combinations per item, using the same bootstrap.
  - ρ = 1 / (letterbox scale × encoder scale)², with encoder pixel budgets of Gemma@280 280·48², Gemma@1120 1,120·48², Qwen3.8 2048² and Luna 30,000·32². This approximation ignores each processor's rounding to its patch grid. Items whose history localization failed have no evidence size, so they have no ρ and fall outside the ρ bins.
  - Crop-rescued items are those with `oracle_crop` correct and `full_image` incorrect within the arm. The f ≤ median subset uses the median over all 844 items.

## 2026-11-11 04:40 UTC — combined GPU projection raised with the project coordinator

- **Rates measured:**
  - Study 3 Gemma@280: 3.69 GPU-h for 1,059 calls, 12.5 s per call (the prereg estimated 20 s), so about 18 h for 5,064 calls.
  - Study 3 Luna: $3.20 for 2,821 calls, projecting to about $5.7.
- **Projections:**
  - Study 3 GPU: about 75–85 GPU-h, assuming Gemma@1120 runs about 1.5× slower (≈40 h), plus Qwen3.8 (≈11 h) and the white box (8–15 h). That is inside its registered cap of 170.
  - Combined with Study 2's 129.2 planner GPU-h (grounder passes not yet totaled): about 205–215 GPU-h.
- **The 200 GPU-h line:** it was stated for Study 2 (2026-11-05/08). Asked the project coordinator whether it also covers Study 3. Runs continue meanwhile; combined use is about 135 h. If it does cover Study 3, pause before Gemma@1120 starts (around 18:30 UTC on 11-11).
- **Resolved (the project coordinator, ~04:45 UTC):** each study's own cap governs, and there is no combined total. Aidan approved the 120–200 GPU-h range on 2026-11-05 as Study 2's budget. Study 3 is covered by his standing VLM approval of 2026-11-08 and its registered 170 GPU-h / $20 cap (prereg §7), and the project has free rein over the GPUs. Runs continue. The new stop rule: stop and report only if Study 3 projects past 170 GPU-h.

## 2026-11-11 05:30 UTC — Study 2 terminal and analyzed

- Luna's qwen3vl pass exited 0 at 05:30:23, which released GPU 1; the project coordinator was told.
- Luna's final Study 2 spend is $21.74 against the $60 cap:
  - qwen25 pass: $18.14 main + $0.15 smoke.
  - qwen3vl pass: $3.42 main + $0.03 smoke.
- `paper_audit_pa.sh analyze` ran on 82,078 terminal attempts and wrote `output/paper_audit_run_20261105/analysis.json`. This is the first time any Study 2 accuracy was computed. Study 3 Part A was locked and its analysis code written before this point.
- **Paper A Study 2 results written (2026-11-11).** Every `\stwo{}` placeholder is filled from `analysis.json`. The table and figure are generated by `paper/scripts/fig_study2.py`. The build is clean at 18 pages, with `\emergencystretch` added for the long `\cond{}` names. Each prose number was checked against an `analysis.json` dump; four claims were scoped to the primary grounder after that check, and the IoU-miss share was corrected to 23–29%.
  - **Registered outcomes** (primary grounder):
    - ZoomBench: H7 supported for all three planners; H8 supported for Gemma and Luna, inconclusive for Qwen3.8 (scaffold −0.031); H9 not supported anywhere, with leakage strata of only 10–25 items; H10 supported for Gemma and Qwen3.8, inconclusive for Luna (+0.046); H11 falsified (the oracle–selected gap appears only where the box misses).
    - TreeBench: H7 inconclusive; H12 not supported.
    - H13 falsified: DiD −0.019 [−0.063, 0.025].
  - **Descriptive caveat in the paper:** Qwen3.8's `full_image` (0.549) falls below its direct answer (0.618) because of 75 re-requests, so H13's estimand partly reflects a depressed control.

## 2026-11-11 — Paper A revision after the independent pre-arXiv review (the project coordinator's requests, under Aidan's standing approval)

Inputs: `paper/REVIEW-2026-11-11.md` (independent reviewer, about 4/10 as written) and `paper/NOVELTY-CHECK-2026-11-11.md`. Every reviewer number I use was recomputed from our own files.

**1. Outage re-runs (prereg §5 compliance).**
- The 13 Luna infrastructure failures were re-run through the locked runner at 05:56–05:58 UTC for $0.008:
  - 12 HTTP 5xx errors or timeouts in the qwen3vl pass;
  - the HTTP 520 on treebench_183/selected_crop.
- The failed records were moved to `output/paper_audit_run_20261105/outage_originals_20261111/`. The first analysis is kept as `analysis_before_outage_reruns.json`, and `analyze` was re-run, giving 82,078 attempts.
- One decision changes: Luna/TreeBench/qwen25 H10 moves from falsified to inconclusive (+0.030 → +0.033). H13 stays falsified.
- The content-policy refusal (treebench_35/bbox_only, qwen3vl pass) stays scored incorrect under ITT.
- Gemma's zoombench:308 re-issue is now disclosed.
- **Correction:** the Gemma and Luna stage entries above said "0 errors" for Luna's qwen25 pass; it had 1 answer failure, the 520.
- Luna's total Study 2 spend is now $21.75.

**2. Post-hoc supplement.** `aidan_vision/benchmarks/paper_audit_supplement.py` writes `supplement.json` (seed 20261113, not preregistered). It contains:
- **H13 sensitivity.** The registered DiD is −0.019. The alternatives:
  - selected − direct: +0.057 [0.013, 0.101];
  - oracle − direct: +0.064;
  - selected − black: +0.033;
  - selected − shifted: +0.043;
  - re-requests excluded: +0.033 (n = 752);
  - re-requested full-image answers replaced by each planner's own direct answer: +0.023. This matches the reviewer only when both planners' re-requests are replaced; replacing Qwen3.8's alone gives +0.032.
  - items Qwen3.8 sees natively (n = 738): −0.028 against the full image, +0.041 against direct.
- **Qwen3.8 resizing.** Read from its server audits: 106/844 ZoomBench and 11/337 TreeBench base images were shrunk by more than 5% of their area. The reviewer's 104/8 came from an estimate.
- **Label = query.** Gemma 91% (+9% as a substring), Qwen3.8 79% (+20%), Luna 0.8% (81–84% as a substring); under Qwen3-VL, Gemma 100% and Qwen3.8 97%.
- **Magnification** (delivered pixels per native pixel, ZoomBench medians): full image 0.67, selected 2.9–3.1, oracle 2.3, tiles 1.11. The 0.67 for the full-image control is a new disclosure.
- **Complete-case contrasts.** Gemma selected − shifted falls from +0.226 under ITT to +0.130; every ZoomBench pixel contrast stays positive with its CI lower bound above 0.
- **MC vs counting:** Luna selected − full +0.052 vs +0.129.
- **Geometry:**
  - shifted crop taken from another image: 15–25 items per run;
  - shifted crop letterboxed: 52–76;
  - oracle crop letterboxed: 181–184 of 1,181;
  - second grounder's crop dimensions differ from the primary's: 7–8%.
- **Finish reasons** by condition.

**3. Paper text** (must-fixes 1–8 and the prioritized should-fixes). Every Study 2 number was regenerated after the re-runs.
- **H13** is reframed as "falsified as registered, unresolved", with Table `tab:h13`.
- **H9** is reframed: the label echoes the planner's query; bbox_only is the only true grounder text channel.
- **CounterCredit** is described correctly: in its Table 9, "Full" means the complete rollout. I re-opened the HTML to confirm.
- **History structure:**
  - the evidence image goes in a separate user turn;
  - text-only conditions end at the tool turn;
  - Qwen3.8's empty-think asymmetry is disclosed;
  - a TikZ schematic was added (Figure 1).
- **Preregistration claims** now say "before any held-out or main-phase call"; the pilot, calibration and smoke calls are disclosed; there is no third-party timestamp.
- **TextCall:** "therefore" became "consistent with", and the scaffold difference is stated.
- **H10:** tile magnification is reported and H10 reworded.
- **Should-fixes done:**
  - complete-case table and MC vs counting table;
  - geometry disclosures;
  - Luna's alias, dates and default sampling;
  - SC@3 at T = 0.7 and the honest equal-budget wording;
  - "no detectable drift", with `scaffold_plus_crop` as the redaction check;
  - ZoomBench construction (an MLLM proposed questions from the crops, per the ZwZ paper, which I opened) as a limitation favouring crop conditions;
  - TreeBench verdicts in Table 2;
  - the Gemma@280 justification and the weak-planner note;
  - Figure 2 with a ±3 band, a +5 line, a shared x-scale and new colours;
  - Study 1's PNG labelling, the source of the H6 numbering, the document-QA-era prompt, and an AI-assistance note.
- **Removed:** discussion.tex's "questions fixed before the results" sentence. It was not true.
- **Related work** was rewritten from NOVELTY-CHECK plus a verification pass that opened every cited paper. Corrections carried in:
  - CARVE's planner is trained, not training-free;
  - LFPC's 1k-token gap is large only for CoF-sft;
  - LOCI is a single model.
- **Novelty** is narrowed to image crops from a spatial grounder. Oracle and shifted crops are no longer claimed as new.
- **Bibliography:** 17 entries added through the arXiv API, including Florence-2.
- **Not cited:** the ICML'26 interleaved-images position paper. Only its poster abstract could be opened; there is no arXiv version and OpenReview blocked access.

**4. Study 2b** (`pre-registration-study2b.md`, lock `446133ae…`). Code is in `aidan_vision/benchmarks/study2b.py`, with tests in `tests/test_study2b.py`; the suite passes 157/157. Study 3's implementation hashes were checked and are unchanged.
- **Part (b): Florence-2-large** (revision `4271c66b`), phrase grounding of Luna's Study 2 queries.
  - The rule was fixed on a 5-item CPU check of two Florence modes:
    - open-vocabulary detection missed or hit the wrong object on 3 of 5;
    - phrase grounding was on target on 5 of 5, e.g. the correct fork on zoombench_590 and the correct woman on treebench_10.
  - The smoke gate passed; the main run started on GPU 1 at about 06:28 UTC (the project coordinator granted the slot).
- **Part (a): Luna is moot.** The smoke showed reasoning_tokens = 0. Study 2's Luna localizations have a median of 44 output tokens (p90 58).
  - the project coordinator chose Qwen3.8: on GPU 1 behind a feasibility gate, otherwise GPU 0 after Study 3's Qwen3.8 arm.
  - The amendment (a′) was appended to the prereg (new sha `54a65a01…`) and locked as `6d6676e3…`.
  - Gate checks so far: (i) same snapshot `a35e75a7` 5.00bpw: pass; (ii) the ExLlamaV3 1.6.6 extension has sm_89 cubins: pass; (iii) VRAM: pending GPU 1.
- **Part (b) grounding done at 06:44 UTC.** Florence-2 grounded 1,181/1,181 with no localization errors. The detector was released; Luna's API answers continue in a terminal session.
- **Part (a′) feasibility gate passed at about 06:46 UTC on GPU 1:**
  - (i) same snapshot, `a35e75a7` 5.00bpw;
  - (ii) sm_89 cubins present;
  - (iii) peak 22,829 / 24,564 MiB on zoombench_590 at the 4.19 MP cap (12,500×5,000 → 3,232×1,280), with thinking on and 32,768 context. That is 1.7 GB of headroom, measured with Part (b)'s 504 MiB context resident.
  - The smoke gate passed: thinking captured (188 characters), all 5 conditions parsed, about 9 s per call.
- **Part (a′) main** started at 06:47 UTC in a terminal session, with the server in a terminal session (port 1235). Projection: about 12 GPU-h against a 20 GPU-h cap.
  - The server must be stopped before Study 3's Qwen3.8 arm starts: same port, and `mechanism_stages.sh` would reuse a live server.

## 2026-11-11 07:08 UTC — Study 3 Luna arm terminal

- `luna main exit 0` at 07:07:40 UTC: 5,064 results and 5,064 calls, $6.05 against the $20 cap.
- Five answer calls failed with infrastructure errors:
  - HTTP 500 on zoombench:145/masked_full_blur and zoombench:155/crop_lowres;
  - HTTP 520 on zoombench:824/boxed_full, zoombench:790/distractor_set and zoombench:829/distractor_set.
- Following the Study 2 outage rule that Study 3's analysis inherits, the five records were moved to `output/mechanism_run_20261111/outage_originals_20261111/` and re-run by resuming `mechanism_luna.sh main` (07:08:22–07:08:46, exit 0). All five now parse.
- The originals are kept for a sensitivity analysis at analysis time.
- No accuracy was computed.

## 2026-11-11 12:55 UTC — Study 2b Part (b) terminal and analyzed

- `part b exit 0` at 12:36:55 UTC: 4,724/4,724 records. Florence-2 grounding used GPU 1 for 06:29–06:44 UTC (about 0.25 GPU-h).
- Spend: $3.54 main, plus $0.03 for each of the two smoke runs. About $3.60 in total.
- **One outage.** zoombench:121/selected_crop failed with HTTP 520 (Cloudflare).
  - The record was moved to `output/study2b_run_20261111/outage_originals_20261111/b/` and re-run by resume. It now parses (incorrect).
- **Deviation: the smoke gate was re-run.** The resume was refused because `smoke_gate_b.json` recorded implementation `1ebae16f…`. The main run used that implementation, but `study2b.py` became `2b91b5e0…` when the Part (a′) code was added, at about 06:40 before (a′)'s smoke.
  - I moved the old smoke results and gate to `superseded_smoke_b_1ebae16f/`. I re-ran the Part (b) smoke under `2b91b5e0` with no GPU visible, reusing Florence's cached smoke boxes (8 calls, all parsed), then re-ran the gate (passed).
  - Only the one outage call ran under `2b91b5e0`. No copy of `1ebae16f` was kept, so I cannot diff the two. The fresh smoke exercised the current Part (b) path, and it passed.
- **Analysis** (`study2b_a2.sh analyze` → `output/study2b_run_20261111/analysis.json`; parts a and a2 pending):
  - **H24 ZoomBench: inconclusive** (prediction "supported" not met).
    - selected − full +3.9 [1.1, 6.9];
    - selected − shifted +5.2 [2.4, 8.2];
    - selected − black +3.6 [0.6, 6.5].
    - All Holm p < 0.05, but two estimates fall below the 5-point threshold.
  - **H24 TreeBench: falsified.**
    - selected − shifted −6.5 [−11.3, −1.8];
    - selected − black −8.6 [−13.1, −4.2];
    - selected − full −2.4 [−7.7, 3.0].
  - **H25 descriptives:**

    | | ZoomBench | TreeBench |
    |---|---|---|
    | Florence − Qwen2.5-VL selected crop | −3.3 [−5.9, −0.7] | −6.8 [−11.9, −1.8] |
    | Median IoU, Florence vs Qwen2.5-VL | 0.54 vs 0.59 | 0.10 vs 0.18 |
    | IoU < 0.1, Florence vs Qwen2.5-VL | 30% vs 29% | 50% vs 38% |
    | bbox_only − direct | −0.9 | — |
    | label_only − direct | −1.8 | — |
    | Oracle − selected, miss / hit | +11.0 / +2.7 | +10.8 / +5.9 |

  - **Label = query is 0.0.** Florence returns the first grounded phrase, never the whole query. Post hoc, that phrase is a substring of the query on 1,174/1,181 items (99.4%).
  - The `accuracy` dict's `end_to_end_single` and `scaffold_plus_crop` values divide the 211-item subset by the full n. They are not reported.
- Paper: `study2.tex` §2b(b) results written.

## 2026-11-11 12:46 UTC — Code snapshots at every lock, gate and launch (the project coordinator)

- **Why.** `vlm-reasoning/.git` is empty, so the stale Part (b) smoke-gate hash (`1ebae16f…`) could not be diffed against the code that ran. the project coordinator asked for Study 1's pattern at every lock, smoke gate and main-run launch: a tarball, a per-file sha256 manifest, and the tarball hash in this log. the project coordinator is asking Aidan about a local git repo; I did not initialize one.
- **`output/code_snapshot.sh <dest> <label>`.**
  - It tars the `aidan_vision/` project, excluding `output/`, caches, `build/` and egg-info: 57 files, about 150 KB.
  - The tarball is deterministic (`--mtime=@0`, `gzip -n`), so identical code gives an identical hash.
  - It writes `code_snapshot_<label>.sha256` beside the tarball and prints the tarball's sha256.
- **Wrappers.** `mechanism_pa.sh`, `study2b.sh` and `study2b_a2.sh` now snapshot before every command except `analyze`, into `<run root>/code_snapshots/` with the hash appended to `index.log` there.
  - `mechanism_stages.sh` was not edited because it is running and bash reads scripts as it executes.
  - It starts a fresh `mechanism_pa.sh` for each arm, so the Gemma@1120 and Qwen3.8 arm launches will be snapshotted automatically.
- **In-flight snapshots.**
  - Study 2b (a′) main: `output/study2b_run_20261111/code_snapshots/code_snapshot_a2_main_20261111.tar.gz`, sha256 `7fd38bc8668da42c7cc139152508002ebec0ad9cb6d8b0c98e03aa8be499cc80`.
    - No `aidan_vision` .py file has changed since the 06:46 UTC launch.
    - `study2b.py` in the snapshot is `2b91b5e0…`, matching the main_a2 run header, so this snapshot is the code that is running.
  - Study 3: `output/mechanism_run_20261111/code_snapshots/code_snapshot_main_inflight_20261111.tar.gz`, the same sha256 `7fd38bc8…`.
    - All 17 implementation hashes in Study 3's smoke gate and all 8 run headers match the current files, so the code that launched Study 3 is unchanged and no separate lock-time snapshot is needed.
- **The Part (b) main implementation `1ebae16f…` is not recoverable.** The disclosure in the 12:55 entry stands.

## 2026-11-11 15:35 UTC — Study 2b Part (a′) terminal and analyzed; GPU 1 released

- **Run.** `part a2 exit 0` at 15:18:06 UTC: 4,220/4,220 records. Planner time was 8.47 GPU-h (sum of call seconds) against the 20 GPU-h cap.
- **GPU 1 released.** The Qwen server (port 1235, a terminal session) was stopped at about 15:19 UTC; GPU 1 is at 1 MiB, and the project coordinator was told.
- **No infrastructure failures.**
  - 5/844 localization turns ended with `stop` and no tool call: zoombench:357, 341, 135, 78 and 181, each with 264–386 characters of thinking.
  - That is model behavior, so it is scored incorrect in the 4 replayed conditions per item (ITT, as registered), and nothing was re-run.
- **Analysis** (`study2b_a2.sh analyze`):
  - **H22: prediction confirmed (equivalence).** scaffold_reasoning_text − direct = −1.9 [−4.5, 0.7], Holm p = 0.17. The interval's lower end extends past −3, which is disclosed in the text. The code labels this `supported` because H22 is "falsified if supported(≥5)" with equivalence as the predicted outcome.
  - **H23: supported.** oracle_crop_reasoning_text − scaffold_reasoning_text = +12.8 [10.1, 15.5].
  - **Descriptives:**
    - scaffold_reasoning_text − scaffold_only −0.6 [−2.8, 1.7];
    - oracle_reasoning − oracle +0.4 [−2.0, 2.7];
    - oracle − direct +10.5 [7.5, 13.6];
    - scaffold_only − direct −1.3.
  - Accuracies: direct 0.616, scaffold 0.603, scaffold+reasoning 0.597, oracle 0.722, oracle+reasoning 0.725.
  - Median reasoning length is 249 characters, with 0 empty.
  - The re-run query equals Study 2's on 73.7% of items: the run moved from the 5090 to the 4090, and greedy decoding is not bit-identical across GPUs.
- **Spend.** Study 2b's API total is $3.63: Part (b) $3.60, against a projection of about $5 (no USD cap was registered for (b)), and Part (a) smoke $0.03. The $20 cap was Part (a)'s.
- **Paper.** §2b(a) results, the abstract sentence, the intro bullet, the appendix gate and smoke-gate deviation, and the compute line are filled in. No `\todo` remains, and the build is clean.

## 2026-11-11 15:45 UTC — Study 3 Part B built, locked, smoke-gated and running; second-round review applied

**Part B (white box, Qwen2.5-VL-7B, GPU 1).**
- **Amendments.** `pre-registration-mechanism-partB.md` (B1–B10) records the implementation rules. It was written before any Part B forward pass. The frozen prereg was not edited, because Study 3 Part A's lock records its sha.
- **Main amendment, B7.** §5's "rank of the gold option's first token" is unworkable on ZoomBench, where options often share a prefix. M5 uses VELens eq. 1 on each option's distinguishing tokens. Its threshold τ is the 95th percentile of shifted-region scores on calibration.
- **Other rules fixed:**
  - sinks are per item, from the full pass;
  - M3's window and β are selected by calibration accuracy;
  - M1's and M5's windows are chosen on calibration;
  - the M4 residual sweep is not run.
- **Module.** `aidan_vision/benchmarks/mechanism_whitebox.py`, tested by `tests/test_mechanism_whitebox.py` (9 tests). The full suite passes 166/166, and Study 3 Part A's 17 hashes are unchanged.
- **Wrappers.** `output/mechanism_whitebox.sh` snapshots the code on every command. `output/mechanism_whitebox_stages.sh` runs everything in a terminal session.
- **First lock superseded.** Lock `20e99ece…` and its smoke run are kept in `output/mechanism_whitebox_run_20261111/superseded_20e99ece/`.
  - The gate failed only on `vstar:34` at the low budget. Its single target token at β = 1 moved the letter logits by less than bf16 resolution.
  - That token is not a sink, and steering changed the logits on the other 19 smoke passes.
  - The steering check became "changes the logits on ≥ 1 item per budget". Isolation is still checked per item.
  - B9 was amended to say this, and the lock was rebuilt. No calibration or evaluation pass had run.
- **Lock.** `output/mechanism_whitebox_lock_20261111`, digest `81e25188899108ee384d81daf1c54c97ef46ad8f999d75aa032c2f9616da56ab`.
  - 496 evaluation, 124 calibration and 10 V\* smoke items.
  - 103 ZoomBench items have no valid shifted box, so they have no M2–M4 control.
  - *f* has a median of 0.35, and 32 items have *f* = 1.
- **Smoke gate passed at 15:37 UTC.**
  - Identity patch exactness was 0.0, isolation changed the logits on every item, and the grid matched `smart_resize`.
  - VRAM was 19,310/24,564 MiB at the high budget.
  - Time per item: 2.2 s (low) and 11.8 s (high).
  - Calibration started at 15:38. the project coordinator was told when GPU 1 was taken.

**Second-round review (`paper/REVIEW-2-2026-11-11.md`), applied except must-fix 5, which awaits Aidan's choice of host. The Discussion was left for Aidan.**
- **Must-fixes 1–4 and 6:**
  - study2.tex's "No accuracy was computed before then" is corrected.
  - Abstract: the H13 sentence is scoped (only the two contrasts against direct favour Gemma). 2b is "added after these results", "adds no accuracy" carries its CI, and the trained/untuned contrast is scoped to V\*/ZoomBench.
  - "never trained" → "not fine-tuned for this tool or pipeline".
  - H22/H23 qualifiers added: one planner, short reasoning, visible-text replay, oracle crop, empty-think asymmetry, and TextCall's text-only judge.
  - Study 3 is referred to as "a companion study (in preparation)" everywhere.
- **Numbers:**
  - drift bound ≈ 8 (max |CI| 7.6);
  - leakage stratum 0.6–3.0% (verified, 0.59–2.96%);
  - two of three Florence contrasts fall below the threshold;
  - thinking on all 844 turns, with the tool called on 839;
  - magnification caption says medians;
  - tab:h13 caption notes the registered row comes from analysis.json.
- **2b:**
  - registered descriptives reported (oracle − direct +10.5, scaffold − direct −1.3);
  - the Part (b) outage sensitivity is identical (both records incorrect);
  - no USD cap was registered for Part (b);
  - the implementation hash changed between the (a) and (b) smoke runs;
  - Study 2's 16 hashes all match snapshot 7fd38bc8 (verified).
- **2b fix: `study2b.py` `analyze_part_b` accuracy normalization.** It divides by the condition's row count, so end_to_end/scaffold_plus_crop are now 0.635/0.664 on ZoomBench. Decisions are unchanged and `analysis.json` was re-written.
- **Post hoc: Florence-2 crop magnification** (`study2b_run_20261111/posthoc_florence_magnification.{py,json}`).
  - ZoomBench median 2.1× (IQR 1.1–4.4), against 3.0× for Qwen2.5-VL.
  - TreeBench 1.6×.
- **Study 1 registered descriptives**, computed now (`frozen_replay_local_20261025/registered_descriptives_20261111.{py,json}`), primary stratum:
  - localization latency median 6.4 s;
  - box area median 0.14% of the image;
  - IoU with the ground truth ≥ 0.5 on 40% and < 0.1 on 40%;
  - shifted box IoU 0, with no fallbacks;
  - answer latency lowest for the selected crop.
  - The black family's Holm p values were added, and the lack of a grounder-alone baseline is noted.
- **Related work: nine papers added, each opened by a verification pass from its arXiv PDF.**
  - LazyMCoT 2606.16158, RAP 2503.01222, GroundingAgent 2511.19516, ECP 2507.10202, ActiveScope 2606.24292, Entropy-Gradient Grounding 2604.08456 and BVS 2607.03184, as training-free methods.
  - TVC 2503.13360 and Ask Twice Look Twice 2607.15565, as probes of whether models read their input.
  - "zoom-everywhere" was renamed.
  - The arXiv metadata was refetched (55 entries).
- **Not done:** the qualitative crop-example figure. ZoomBench/TreeBench images are SA-1B under research-only terms, and the paper states it redistributes no images, so that is Aidan's call.
- **Public decision-log copy.** `paper/release/decision-log-public.md`, made by `paper/scripts/curate_decision_log.py`.
  - It strips agent/session names, terminal-session names, local paths, credential-manager and key mentions, and personal contact details. It drops 6 lines and rewrites 8 phrases; the script prints the list.
  - It has not been published anywhere.
- The build is clean.
- **15:45 UTC: Part B low-budget calibration done and the selection frozen.** `selection_low.json` sha256 `c9d1775798aca1f22cccb0d0480616c6915f2f2071d0fc8c939f710f60f16bdc`; evaluation started immediately.
  - M3: middle window, β = 1.
  - M1: window "last". The calibration AUCs are all below 0.5 (0.45–0.46).
  - M5: window "last", τ = 1.0. The 95th percentile of the shifted-region score saturates at the maximum, because the best of many tokens reaches 1. Target − shifted is +0.008 on 91 items.
  - So at this budget the M5 readout as registered (B7) is close to uninformative. This is noted now and will be reported as such; the rule is not changed after seeing calibration.
  - Median sink attention share: 0.16.
- **16:02 UTC: Part B low-budget evaluation done** (496 items, 0.26 GPU-h). Analysis: `mechanism_whitebox_run_20261111/analysis.json` (low; high pending).
  - **Gate G passed.** oracle − full +24.6 [19.8, 29.2]; accuracy full 0.395, oracle 0.641.
  - **crop_lowres ≈ oracle:** −0.6 [−2.6, 1.4]. lowres − masked is +19.6 [14.9, 24.0].
    - With the full image's pixel information held fixed, a frame-filling crop recovers the whole gain. At this budget the gain is compaction/token allocation, not new detail.
    - This is §4's H17 contrast. It is computed here descriptively, because the Part B families are H19–H21.
  - **H19: inconclusive.** iso − full +0.2 [−3.0, 3.4]; recovery 0.008 [−0.13, 0.14]; masked recovery 0.23 [0.08, 0.37]. LLM-level isolation of the target tokens does nothing.
  - **H20: falsified (equivalence).** steer target − shifted +1.0 [−1.7, 3.6]; steer − full +2.0.
  - **H21:**
    - encoder clutter (patch target − patch shifted) +3.6 [0.0, 7.1];
    - LLM clutter (iso − full) +0.2.
  - **Descriptives:** boxed − full −0.2; masked − boxed +5.8 [2.2, 9.5]. Masking the surround helps; a drawn pointer does not.
  - **M1:** eval AUC 0.496 [0.44, 0.55].
  - **M5:** evidence-positive 78% (full), 78% (masked), 99.8% (oracle), but τ saturated at 1.0. Steering corrected 8.8% of evidence-positive errors vs 4.3% of evidence-negative ones (n 216/70). Given the saturation, the M5 split is not interpretable.
  - 24 items have no distinguishing tokens, and 76 eval items have no shifted control.
- **16:45 UTC: Part B high-budget calibration done; selection frozen.** `selection_high.json` sha256 `30af8bff8f3745e2c980b4c280c6f2aafa53e02613ff14c6da0d4b56c1123c42`. Evaluation started.

## 2026-11-11 16:50 UTC — Study 3 Gemma@280 arm terminal; Gemma@1120 started

- `gemma main exit 0` at 16:48:13 UTC: 5,064/5,064 records.
  - 4,890 parsed.
  - 150 unparsed (Gemma loops or re-requests; ITT incorrect).
  - 24 `replay_unavailable`: items whose Study 2 localization failed, scored incorrect as registered.
  - No infrastructure failures, so nothing was re-run.
- `gemma1120 main start` at 16:48:27 UTC. The preflight records `max_soft_tokens` 1120.
- The automatic launch snapshot is `code_snapshot_run_20261111T164827Z.tar.gz`, sha256 `806120b95db87f612c1a7832a7703058cb1c7ad787c53c9041f480f1e01b8e9a`.
  - It differs from the earlier in-flight snapshot (`7fd38bc8…`) only by files added or edited since: `mechanism_whitebox.py`, its tests, and the `study2b.py` normalization fix.
  - The arm's own gate re-checks Study 3's 17 implementation hashes at launch, and it passed.
- No Study 3 accuracy has been computed.

## 2026-11-11 18:20 UTC: Study 3 Part B complete (both budgets); GPU 1 released

- `run --phase evaluation --budget high exit 0` at 18:15:12 UTC. GPU 1 showed 1 MiB in use afterward, and the project coordinator was told it is released.
- `mechanism_whitebox.sh analyze` wrote `mechanism_whitebox_run_20261111/analysis.json` for both budgets. sha256 `7b91567542df494e2e863eca743562b4fcecc3dfb0150c10144faebc7a351cd6`.
- `gpu_seconds` in the analysis: low 939 s (0.26 h), high 5,305 s (1.47 h).
- **High-budget results** (496 eval items; selection: M3 middle window with β = 4, M1 middle, M5 middle with τ = 1.0):
  - **Accuracy:** full 0.504, crop_lowres 0.631, oracle 0.657, masked 0.585, boxed 0.526.
  - **Gate G passed:** oracle − full +15.3 [10.7, 20.0].
  - **Decomposition:**
    - lowres − full is +12.7.
    - oracle − lowres is +2.6 [0.2, 5.0] (p = 0.053), so at this budget a small detail component appears beside compaction. At the low budget the same contrast is −0.6.
    - lowres − masked is +4.6 [0.6, 8.7].
  - **H19: inconclusive.**
    - iso − full is +0.6 [−2.2, 3.2], with recovery 0.04 [−0.17, 0.21].
    - Masked recovery is 0.53 [0.32, 0.76], so the E1 reading does not apply.
    - iso_shifted − full is −15.7: isolating the wrong region hurts, so the isolation does act on the answer.
  - **H20: supported under the registered rule.**
    - steer target − shifted is +5.2 [1.0, 9.5], p = 0.023. The point estimate only just clears the 5-point threshold.
    - steer − full is +2.0 [−1.6, 5.6] (n.s.), and steer_shifted is 3.5 points below full.
    - Most of the contrast therefore comes from shifted steering hurting, not from target steering helping. The paper must say this next to the decision.
    - Gap recovered: 0.13 [−0.11, 0.35].
  - **H21:**
    - encoder clutter (patch target − patch shifted) is +4.8 [1.7, 8.1];
    - patch target − full is +4.0 [1.2, 7.1];
    - LLM clutter (iso − full) is +0.6.
    - Interference localizes to the encoder outputs at both budgets; at the high budget its CI excludes 0.
  - **Descriptives:** boxed − full +2.2 [0.0, 4.4]; masked − boxed +5.8 [2.2, 9.5].
  - **M1:** AUC 0.487 [0.44, 0.53], at chance.
  - **M5:** τ is saturated at 1.0 again; evidence-positive rates are 93% full, 93% masked and 100% oracle. Steering corrected 20% of evidence-positive errors (n = 220) and 0% of evidence-negative ones (n = 17). Because of the saturation this split is not interpretable as registered.
- **Across budgets:**
  - Isolating the target tokens inside the LLM does nothing at either budget.
  - Context-free encoder outputs help (more at the high budget).
  - Attention to the box does not track correctness (M1 at chance).
  - Steering is weak: falsified at the low budget and borderline-supported at the high budget, carried by the control.
- Negative or uninformative as registered: H19 (both budgets), H20 at the low budget, M1, and M5 (τ saturated at both budgets).

## 2026-11-12 01:31 UTC: Server reboot interrupted Study 3 Gemma@1120; arm resumed

- **What happened.** The machine rebooted at 01:27:27 UTC (`uptime -s`), killing every process, including the Gemma@1120 arm (running since 2026-11-11 16:48) and its server. the project coordinator reported it and asked for the restart. Both GPUs were idle afterward (10 MiB and 1 MiB). `stages.log` has no exit line for `gemma1120 main`.
- **State at interruption.**
  - 1,734 of 5,064 Gemma@1120 result files existed.
  - Results are written atomically only after a call completes, so no partial result files exist.
  - One call was in flight: `zoombench:192/distractor_set_boxed`. It had a server request audit (`request_000001711.json`) and a client request audit, but no response audit and no result.
  - No other Study 3 audit lacks a result.
- **Handling: the outage rule** (Study 2's, which Study 3 inherits). A reboot is an infrastructure failure, so the call is re-run.
  - On resume, the harness re-issues any call without a result. Its one-audit check would then find two request audits for one tag and score the call as an `answer_error`, which is what happened to Study 2's `zoombench:308` after the planned stop on 2026-11-08.
  - To re-run the call cleanly, the orphaned audit dirs were moved, not deleted, to `mechanism_run_20261111/outage_originals_20261112/reboot/{request_audit,client_audit}/mech_main_gemma1120_zoombench_192_distractor_set_boxed-b972ba97958e/`. sha256: server request `374a2b88…7c23`, client request `6c2372b4…fe50`.
  - There is no original answer to score. The sensitivity analysis scores this one call incorrect.
  - This differs from Study 2's `zoombench:308` handling (scored incorrect after the duplicate audit). There the stop was deliberate, for a re-lock; here it was an unplanned outage.
- **Wrapper change.** `output/mechanism_stages.sh` now takes an optional arm list (`main [arms...]`, default unchanged), so the restart skips the finished Gemma@280 arm instead of reloading its server. The script is outside `aidan_vision/`, so no locked implementation hash changes.
- **Code snapshot.** `code_snapshot_restart_after_reboot_20261112T013054Z.tar.gz`, sha256 `806120b95db87f612c1a7832a7703058cb1c7ad787c53c9041f480f1e01b8e9a`. This is identical to the Gemma@1120 launch snapshot, so the code is unchanged since launch. The arm's own launch gate re-checks Study 3's implementation hashes.
- **Restart.** At 01:30:54 UTC, `./mechanism_stages.sh main gemma1120 qwen38` was started in a terminal session on GPU 0 (Gemma@1120 resumes, then Qwen3.8).
- **Lost time.** The killed call's GPU time and the interrupted partial generation are not counted in the cap totals, because totals are summed from result records. The call was at most a few minutes in.
- No accuracy was viewed.
- **01:36 UTC check.** The re-issued `zoombench:192/distractor_set_boxed` completed in one planner call, with no failure and one audit. The arm is advancing (1,735/5,064).
- **ETA.** Before the reboot the arm averaged about 200 results/h (1,734 in 8.7 h), so the remaining 3,329 should take about 17 h, finishing around 18:30 UTC on 2026-11-12. Qwen3.8 follows on GPU 0.

## 2026-11-12 — Paper A release prepared (GitHub + OSF; nothing published); figure-candidate search

Request: the project coordinator relayed Aidan's 2026-11-12 publication decision (arXiv now; an ICML 2027 version adds Study 3; artifacts on GitHub plus OSF) and asked for the release to be prepared. Creating the repo or the OSF project, pushing, uploading and submitting to arXiv each need Aidan's OK; none was done.

- **Plan.** `paper/release/RELEASE-PLAN.md` covers the layout, the OSF contents, the exclusions, the scan results and six decisions for Aidan.
- **Staging.** `paper/scripts/stage_release.sh` builds `paper/release/staging/` locally: GitHub 14 MB, OSF 39 MB, with `SHA256SUMS`.
  - Code is snapshot `7fd38bc8`, byte-identical (`sha256sum -c`). Locks and preregistrations are byte-identical (`cmp`).
  - The record tarballs exclude every image. Logs lose only their credential-manager banner lines.
  - Scans found:
    - 0 images, and no key patterns;
    - every `api_key` field is `"<redacted>"`;
    - no matches for personal or company contact strings;
- **Curated decision log.** `curate_decision_log.py` now withholds Study 3: 7 whole sections, plus the Study 3 blocks of the 2026-11-11 15:45 section, whose Paper A review block is kept under a rewritten heading. The header discloses this. Design-stage mentions of Study 3 remain; there are no Study 3 numbers.
- **Paper.** `\releaseurl` was added to `main.tex` as a visible red placeholder and used in `method.tex`. That paragraph now says that the locks, preregistrations, a curated decision log, code snapshots and raw records (without benchmark images) are released at the URL. The build is clean, with the placeholder on page 7. `discussion.tex` was not touched.
- **Qualitative-figure sources** (`paper/release/figure_candidates/`, script `paper/scripts/figure_candidates.py`):
  - **No per-item sources are recoverable.**
    - The HF parquet has no source field.
    - The images are re-encoded PNG with no filename or EXIF data.
    - `id` is not the MD5 of the image bytes.
    - The ZwZ repo has no source list.
    - The ZwZ paper (App. 8.1–8.2, opened) names only the six-dataset pool.
  - **SA-1B vs not is recoverable.** SA-1B's shorter side is exactly 1500 px (SAM paper §5 and datasheet, opened). 242 of 845 ZoomBench images are not 1500 px on the short side, so they are not SA-1B.
  - **The non-SA-1B images are web-scraped photos**, including identifiable people (some of them private individuals), an advertisement and product shots. Their copyright holder and license are unknown, so option A is not safer than B unless an image's original is traced to a permissive license.
  - **Shortlist:** five object-only clean flips (2 of 3 planners each): `zoombench:701`, `746`, `416`, `514` and `603`. Reverse image search would need Aidan's OK; it was not done.

## 2026-11-12 — Qualitative crop figure (Aidan's decision, relayed by the project coordinator)

- **Decision.** Aidan (2026-11-12): use whatever benchmark images the figure needs, SA-1B included, with proper credit; prefer object-only items; no identifiable people; credit each image's source dataset; reword the Limitations sentence. The release packages stay image-free.
- **Figure** `paper/figures/examples.pdf`, generated by `paper/scripts/fig_examples.py` from the locked images and Gemma's Study 2 records (primary grounder qwen25). It is Figure 4, in §Study 2 Results, on page 15, and the Pixels (H7) paragraph refers to it as illustrative, not sampled.
  - **Items:** `zoombench:701` (sticker colour, gold B), `746` (character's eyes, gold D) and `514` (paint-can handle, gold A), from the shortlist. Each is a clean flip for Gemma: full wrong, selected right, shifted wrong, black wrong. On 746's black image Gemma asked for another crop, which is scored incorrect, and the panel says so.
  - **Not used:** 416 (its selected crop barely magnifies) and 603 (its crop is blurry).
  - **Panels:** the full image with Gemma's selected box (green) and shifted box (orange), drawn for the reader only; then the selected, shifted and black returns, with Gemma's parsed answer under each.
- **Credit.** The caption credits ZoomBench and its non-SA-1B sources: LAION-5B, Meta CLIP 2, Visual Genome, CC12M and STPLS3D. It states that ZoomBench does not record each image's source, and that these images are not SA-1B by the 1500 px rule.
  - The six citations were added to `make_bib.py`'s fixed entries (LAION-5B 2210.08402, Visual Genome 1602.07332, CC12M 2102.08981, STPLS3D 2203.09065, Meta CLIP 2 2507.22062, SAM 2304.02643). Each was opened on its arXiv abstract page and built from its citation metadata, because the arXiv API was rate-limited.
- **Limitations** now says:
  - V\*/TreeBench images come from SA-1B (research use);
  - ZoomBench draws from SA-1B and five other datasets;
  - the only benchmark images reproduced are Figure 4's three, none from SA-1B, credited in the caption;
  - the released artifacts contain no benchmark images.
- The build is clean, and every citation resolves. `discussion.tex` was not touched. RELEASE-PLAN.md notes that `examples.pdf` is the only image-bearing file if the paper source is ever added to the repo.

## 2026-11-13 01:10 UTC — Study 3 Part A: Gemma@1120 complete; Qwen3.8 started

- Gemma@1120 main exited 0 at 01:10 UTC (`logs/stages.log`). It has 7,596 of 7,596 records: 844 items × 9 locked conditions (the six mechanism conditions plus `full_image`, `oracle_crop` and `direct_one_turn`). Wall time from 2026-11-11 16:48 UTC, less the reboot gap, is about 32.3 GPU-h against its 85 GPU-h cap.
- 32 records are `replay_unavailable`: 4 items × the 8 replay-based conditions. These are the same 4 items as in Gemma@280 (24 = 4 × 6), which have no Study 2 replay. The analysis handles them as registered. `direct_one_turn` has none.
- Monitoring error, corrected: from the reboot until 16:18 UTC on Nov 12, progress was reported against 5,064 records (the six-condition arms) instead of 7,596, so the ETAs sent to the project coordinator were too early. The data were not affected; the project coordinator was sent a correction.
- Qwen3.8 main (5,064 records) started automatically on GPU 0 at 01:10 UTC.

## 2026-11-13 09:50 UTC — Study 3 Part A complete; registered analysis run

- **Qwen3.8:** main exited 0 at 09:35 UTC with 5,064 of 5,064 records. 42 records (7 items × 6 conditions) are scored incorrect without a call, because Qwen3.8's Study 2 localization failed on those items (the lock's 837/844 usable histories). They carry no `error` field, so my first count, made by checking that field, reported 0; corrected the same day. `stages.log` reports "gpu arms main done; GPU 0 free". All four arms are terminal: Gemma@280, Gemma@1120, Qwen3.8 and Luna.
- **Analysis:** `python -m aidan_vision.benchmarks.mechanism_audit_analysis` was run with the locked digest `22ba6bf9…4692`. It used 30,384 rows and wrote `output/mechanism_run_20261111/analysis.json` (sha256 `9171b0eb4ec443729cf23efef97f3f4bdbc2073d8970a6d8d6fbce9cb288f39b`). The code is unchanged since the pre-data commit (2026-11-11).

Results are in points, paired over 844 ZoomBench items, with 95% CIs in brackets.

| Arm | Gap: oracle − full | Pointer (H16) | Clutter (H15) | Compaction (H17) | Information (H14) |
|---|---|---|---|---|---|
| Gemma@280 (primary) | 15.4 [12.1, 18.8] | 0.9, equivalent | 1.7, equivalent | 15.4 [12.1, 18.7], **supported** | −2.6 [−5.1, −0.2], inconclusive |
| Gemma@1120 | 16.8 [13.6, 20.0] | 3.3 [1.1, 5.7], inconclusive | 1.1, equivalent | 12.9 [9.8, 16.0], **supported** | −0.5, equivalent |
| Qwen3.8 | 16.6 [13.4, 19.8] | 5.1 [2.8, 7.3], **supported** | 2.8 [0.7, 5.0], inconclusive | 7.0 [4.1, 9.8], **supported** | 1.7, equivalent |
| Luna | 9.1 [6.2, 12.1] | 0.7, equivalent | −0.1, equivalent | 7.9 [5.1, 10.8], **supported** | 0.6, equivalent |

- **The crop's benefit is compaction, not pixel information.** In every arm, the low-resolution crop (the same pixels as the full image, filling the frame) matches or beats the oracle crop. At Gemma@280, `crop_lowres` scores 61.6 against `oracle_crop`'s 59.0. Pointer and clutter are small, except Qwen3.8's pointer (+5.1).
- **H14 at Gemma@280 is the opposite of the registered prediction.** The prediction was supported at 0.65; instead, the oracle crop is *worse* than the low-resolution crop by 2.6 points, with a CI that excludes 0. The verdict is inconclusive under the registered rule.
- **H18 (budget moderation, Gemma 280 vs 1120):**
  - H18a: **falsified**. The gap does not shrink with budget (DiD −1.4 [−5.5, 2.5]).
  - H18b: **supported**. The clutter and pointer DiDs are within ±3.
  - H18c: **falsified**. At both budgets, H14 is below the larger of H15 and H16: −4.3 [−7.7, −0.8] at 280 and −3.8 [−7.1, −0.4] at 1120.
- **Decomposition agreement between orderings A and B:**
  - Gemma@1120 and Luna: all shares agree.
  - Gemma@280: pointer and resolution agree; clutter disagrees on sign (A +1.7, B −0.4; the A−B CI spans 0).
  - Qwen3.8: all three shares disagree, which is order-dependent, as is evidence of interaction (§9 caveat applies).
- **Cross-planner DiDs against Gemma@280 (descriptive):** compaction is larger for Gemma than for Luna (+7.5 [3.0, 11.7]) and for Qwen3.8 (+8.4 [4.3, 12.6]).
- **Consistency with Part B (white box, Qwen2.5-VL-7B):** `crop_lowres` vs oracle was −0.6 at the low budget and +2.6 [0.2, 5.0] at the high budget.
- **Next:** write up Study 3 for the ICML version. The numbers are not in Paper A (arXiv v1 withholds Study 3).

## 2026-11-13 — Study 3 write-up drafted for the ICML version (the project coordinator's request)

- **Draft:** `paper/sections/study3.tex`. It covers the design, the hypothesis table, Part A results, Part B results, a summary and the deviations.
  - Tables are generated by `paper/scripts/study3_tables.py` → `paper/sections/study3_table.tex`, from both locked `analysis.json` files.
  - Prose numbers were checked by hand against dumps of those files.
- **Build:** `paper/icml-draft.tex` defines `\withstudythree` and inputs `main.tex`. `main.tex` now inputs Study 3 only under that flag (one guarded line). The arXiv v1 build (`main.tex`, 30 pages) is unchanged and contains no Study 3 text. The ICML draft builds clean at 36 pages.
- **Reported plainly, as the project coordinator asked:**
  - the reversed H14 at Gemma@280 (−0.026 [−0.051, −0.002]; Holm p 0.18; inconclusive);
  - the order-dependence of Qwen3.8's three shares and of Gemma@280's clutter, with the A and B values and the A−B intervals.
  - The re-request explanation for Qwen3.8's disagreement is labelled post hoc.
- **Outage sensitivity:** scoring the 6 re-run calls' originals incorrect.
  - 4 of the 5 Luna re-runs are now correct (masked_full_blur, crop_lowres and 2× distractor_set), so 3 Luna accuracies move by ≤ 0.002 and no decision changes. The Luna H17 margin is 7.9 vs the 5-point threshold.
  - The Gemma@1120 reboot call is incorrect either way.
- **Correction in the 09:50 entry:** Qwen3.8 has 42 no-call records (7 failed histories), not 0.
- **Still open for the ICML version** (not done, partly Aidan's voice):
  - the abstract, introduction, related-work and Discussion integration;
  - the "companion study (in preparation)" mentions in related.tex and study2.tex;
  - an appendix entry for Study 3's locks and hashes;
  - a decomposition figure;
  - the venue template.

## 2026-11-15 — One paper: Study 3 integrated into the manuscript; release package extended (nothing published)

- **Decisions (Aidan, relayed by the project coordinator, 2026-11-15).** The release defaults are approved:
  - the repo goes under his personal GitHub account and becomes public on arXiv day;
  - MIT for code, CC BY 4.0 for records and data;
  - an OSF project;
  - frozen documents stay unedited.
- **One paper.** Aidan asked whether arXiv and ICML should be one paper. the project coordinator recommends yes, and we are planning on it unless he objects. Nothing goes public until his final go on the finished manuscript.
  - Study 3 is now in the abstract, the introduction (a paragraph and contribution 5), related work, Study 2's two cross-references, limitations (a new Study 3 bullet) and the appendix (preregistration, both Part B locks, code snapshots, analysis hashes and compute).
  - No "companion study" text remains, except in `discussion.tex`, which is left for Aidan and flagged in the brief.
  - New figure: `paper/scripts/fig_study3.py` makes `figures/study3.pdf`, the ordering-A shares by arm with intervals. An open marker means the orderings disagree. Its colours follow `fig_study2.py`, and each arm also has its own marker shape.
  - The palette check flags Luna's grey for low chroma. I kept the grey for consistency with Figure 3, since the marker shapes carry identity.
  - No Study 3 novelty claim was added to related work: no literature search has been run for the decomposition itself. This is an open item.
- **Release package** (`paper/scripts/stage_release.sh`, `curate_decision_log.py`):
  - The curated log no longer withholds Study 3. A doubled `tools/tools/` path and one line describing the earlier scan were also fixed.
  - The GitHub code is now snapshot `806120b9`, which ran Study 3's later arms and Part B and wrote 2b's reported analysis. It differs from `7fd38bc8` only by `mechanism_whitebox.py`, its tests and the `study2b.py` normalization fix, as I checked with `diff -rq`. Both snapshots go to OSF.
  - Added Study 3's preregistrations, locks (including the superseded Part B lock `20e99ece…`), launchers, `mechanism_arms.json`, results, and record tarballs (Part A 103,586 files, Part B 1,301; counts match the sources).
  - Added `LICENSE` (MIT) and `LICENSE-DATA.md` (CC BY 4.0, with the benchmarks keeping their own terms).
  - GitHub is 19 MB and OSF 53 MB; `SHA256SUMS` verifies.
  - Scans: 0 images in 440,101 OSF files plus GitHub, no keys, and no personal or company strings. The only `Bearer` match is the header template in `openrouter.py`.
  - The first scan ran out of `/tmp` inodes (tmpfs limit) and was re-run on `/home`; the scratch directory was deleted.
- **Proposed repo name:** `frozen-replay`. `RELEASE-PLAN.md` and `README-draft.md` are rewritten, and `DISCUSSION-BRIEF.md` now covers Study 3.

## 2026-11-15 — Study 3 novelty check; related work narrowed; title options; Discussion factual fix (the project coordinator's requests)

- **Novelty check:** `paper/NOVELTY-CHECK-STUDY3.md`, from a search agent. I re-checked the decisive claims myself against the PDFs (§5 of that file).
- **Closest prior: Shi, Gan & Jiang (2610.09313), App. J.** In a small-object detection zoom agent, enlarging crops without new information gives GPT-5.6 +0.11 F1 [0.02, 0.26], and native pixels add +0.01. Claude Sonnet 5.5 needs native pixels.
- **Consequence:** the paper does not claim to be first to show that magnification carries zoom gains.
  - **Claimed new:** the preregistered four-factor decomposition with an order check in a training-free replayed loop on VQA, and the encoder-patching intervention.
  - **Stated as not new:** the degraded-crop control and the budget manipulation.
- **Conflicts now discussed in `study3.tex`:**
  - HiDe's clutter account. Our black box disagrees; Part B's masking recovers 23% and 53% for Qwen2.5-VL-7B.
  - Hu et al.'s budget trend vs H18a. Our ρ range is 2–8 for most items, and compaction is smaller at ρ < 2 for Gemma@1120 (+0.070 vs +0.150).
  - VELens's LLM-side attribution vs our encoder reading.
- **References:** 7 new arXiv entries through `make_bib.py` (metadata merged into `arxiv_meta.xml`; backup in the session scratchpad). Six are cited.
- **Title options:** four, in `DISCUSSION-BRIEF.md` §0, for Aidan.
- **`discussion.tex`:** one factual fix at the project coordinator's request. "…is the follow-up study's purpose." became "Study 3 separates these factors (§6)." Nothing else was touched.
- **Build:** `main.tex` and `icml-anon.tex` are clean at 40 pages. The staged release's curated log predates this entry; re-stage at the final go, as planned.

## 2026-11-21: title chosen; prose frozen pending Aidan's read

- **Decision (Aidan, relayed by the project coordinator):** the title is option 1, "Why Looking Again Works: A Causal Audit of Training-Free Visual Tool Use". Set in `main.tex` (so also `icml-anon.tex`), `release/README-draft.md`, `paper/README.md`, STATUS, RELEASE-PLAN and the brief. Both builds are clean at 40 pages with the new title.
- **Hosting:** GitHub + OSF, as staged. Unchanged.
- **Prose freeze:** Aidan is reading the draft. No prose edits until his feedback; then tighten (shorter, plainer, no hedged filler). The Discussion and the final go remain his.

## 2026-11-21: one-word-go package (Aidan, relayed by the project coordinator)

- **Decisions:** the repo is `aidanandrews22/why-looking-again-works`. Publication of both papers should need only Aidan's "go". The prose is to be redrafted by the `editor` agent, with this session checking that no claim, number, caveat or citation changes meaning; no prose edits here before then. `icml-anon.tex` is the same paper, anonymized for double-blind review.
- **Done, without prose edits:**
  - The preamble is engine-agnostic: pdflatex uses T1 and lmodern, tectonic uses fontspec.
  - `\releaseurl` is set to the repo.
  - `scripts/make_arxiv.sh` and `arxiv_metadata.py` are added. The source tarball passed a clean recompile with TeX Live 2025 pdflatex in docker.
  - `scripts/publish_github.sh` and `publish_osf.py` are added and have not been run. OSF needs `OSF_TOKEN` (scope `osf.full_write`).
  - `stage_release.sh` writes `SHA256SUMS` (repo-relative, excluding README) and `SHA256SUMS-osf`.
  - The README maps the paper's run paths to repo paths.
- **AI disclosure:** both arXiv (moderation page) and ICML 2027 (UseOfGenerativeAIByAuthors) require it; see `paper/release/POLICY-CHECK.md`. The appendix's two-sentence "Use of AI assistants" is replaced by an unnumbered "AI Disclosure Statement" before References (`sections/ai_disclosure.tex`). It lists design and preregistration drafting, code, runs, analysis, literature search, interpretation drafts and manuscript drafting. Aidan must confirm the sentence on his role. This is a required statement, not a prose edit.
- **Blocker:** the abstract is 3,341 characters against arXiv's 1,920 limit. It is left to the editor's redraft.
- **Unverified:** whether arXiv cross-lists need endorsement. If the form asks, drop the cross-list.

## 2026-11-22: disclosure confirmed; OSF credential

- **Aidan (relayed by the project coordinator):**
  - He confirmed the AI Disclosure Statement, including the sentence on his role.
  - The public log keeps "Aidan is reading the draft".
- `publish_osf.py` now reads `OSF_KEY`. Its `--dry-run` makes one read-only call (`GET /v2/users/me/`). That call authenticated as Aidan Andrews; nothing was created. Write scope is checked only by the real run.
- **Waiting on:** the editor's redraft (which must bring the abstract to 1,920 characters or fewer), its meaning check, the Discussion, and "go".

## 2026-11-22: content check of the editor's prose redraft

- **What was checked:** the editor redraft (`paper/sections-redraft/`, `main-redraft.tex`), compared word by word with `sections/`. Its builds are clean, at 39 pages with no `??`. The abstract is 1,811 characters by `arxiv_metadata.py`'s conversion. Discussion, AI disclosure, appendix and table files are byte-identical. Every number dropped from the body is in `appendix_study1/2/3.tex`. Study 3's deviations list was moved verbatim, apart from one cross-reference.
- **Eleven meaning shifts sent back to the editor, with exact replacements:**
  - **Abstract (four):** the baseline for "7–17 points"; "gave nothing" → "no gain over answering directly"; Study 2b flagged as added after Study 2's results; "isolating" restored.
  - **Introduction (two):** "not on TreeBench" → "not established"; "Two objections do not hold up" overstated for Florence-2.
  - **Method (one):** "each control removes one thing" is not true of the oracle or the tiles.
  - **Study 1 (one):** the re-request label gets "often".
  - **Study 2 (three):**
    - the re-request generalization (it excludes Luna);
    - H13's "Gemma gains more", which holds only against the direct answer;
    - "tracks end-to-end behavior" → "no detectable drift", plus the post-hoc tag on Florence-2's label.
- **Abstract length:** with the four abstract fixes it is 1,901 of 1,920 characters.
- **Status:** `sections/` is unchanged until the redraft is fixed and Aidan accepts it.

## 2026-11-22: editor redraft verified and swapped in; arXiv package rebuilt

- **Verification:** the editor applied all 11 fixes as worded. Each new sentence is present and each old one is gone. Only the five files the fixes named changed: abstract, introduction, method, study1 and study2.
- **Swap (the project coordinator: the swap is not gated on Aidan; his acceptance gates "go"):**
  - The old text went to `paper/archive/sections-pre-editor-2026-11-22/`, with `archive/main-pre-editor-2026-11-22.tex`, following reward-audit's convention.
  - `sections-redraft/` became `sections/`, and its three `\input{sections-redraft/…}` paths were fixed.
  - `main.tex` now inputs `appendix_study1/2/3`, and `main-redraft.*` was removed.
- **Builds:**
  - `main.pdf` has 39 pages, and its text is identical to the verified `main-redraft.pdf`.
  - `icml-anon.pdf` has 39 pages with no author or repo strings.
  - `make_arxiv.sh` passed the clean TeX Live 2025 pdflatex recompile. The abstract is 1,901 of 1,920 characters; the comments read "39 pages, 5 figures, 12 tables".
- **Remaining before "go":** Aidan reads it and gives the go, and the Discussion (still the pre-redraft text, his to rewrite).

## 2026-11-26: the Discussion is drafted by the editor, not Aidan; content check

- **Decision (Aidan via the project coordinator, 2026-11-26):** Aidan would rather not write the Discussion. The editor drafts it in his voice from `paper/DISCUSSION-BRIEF.md`; vlm-paper runs the usual content check, swaps it in, rebuilds the arXiv package and tells the project coordinator. The only gate left is Aidan's read and "go", before 2026-11-30.
- **Brief corrected first:** the brief predated the 2026-11-22 redraft. A dated corrections list at its top fixes 12 points where it disagreed with the paper. Among them: compaction is the whole gap only at Gemma@280; H14 is inconclusive, not falsified; Qwen3.8's shares are order-dependent; the complete-case analysis is post hoc; Florence-2 was run with Luna only; "within 8 points" means the drift the intervals allow; and Luna's cost is $21.75.
- **Draft checked:** `paper/sections/discussion-draft.tex` (955 words, five paragraphs), against `sections/*.tex`. Eleven fixes were sent to the editor:
  - Study 1's scope (Gemma, V* attribute items), and the complete-case check marked post hoc;
  - the single-region scope, which TreeBench's single-box items show is not sufficient (H12);
  - "short" pre-call reasoning;
  - the working claim (budget-dependent, study3.tex:13);
  - compaction numbers given as shares of each arm's gap (15.4/15.4, 12.9/16.8, 7.0/16.6, 7.9/9.1), not as "the crop's gain";
  - the budget claim restricted to Gemma at 280 vs 1,120 tokens;
  - H21 measured against the shifted patch, plus the white box's roughly 3-point information component at its high budget;
  - "the language around the call contributes nothing" → adds no accuracy and costs some planners some;
  - "In these models … mainly";
  - tiling scoped to ZoomBench;
  - "two image returns".

  Every other number checked out.

## 2026-11-26: Discussion fixes verified and swapped in; arXiv package rebuilt

- **Verification:** the editor applied all 11 fixes as worded. Each new sentence is present and each old one is gone. The editor also took the optional P2 wording fix, and the rest of the text is unchanged. It is 1,087 words. The editor left out the optional redaction line.
- **Swap:**
  - The old `sections/discussion.tex` went to `paper/archive/discussion-pre-editor-2026-11-26.tex`.
  - `discussion-draft.tex` became `sections/discussion.tex`.
  - `main-discdraft.tex`, `.blg` and `.log` were removed; its PDF went to the scratchpad.
- **Builds:**
  - `main.pdf` and `icml-anon.pdf` are 40 pages each, with no `??`. The ICML build has no author or repo strings.
  - `make_arxiv.sh` passed the clean TeX Live 2025 pdflatex recompile, with 0 errors, undefined references or reruns in the log. The comments read "40 pages, 5 figures, 12 tables"; the abstract is 1,901 of 1,920 characters.
- **Remaining:** Aidan's read and "go", before 2026-11-30.

## 2026-11-29: final citation and arXiv-rules audit before "go"

- **Method:**
  - The metadata of all 72 bib entries was checked against the arXiv API: title, full author list and year.
  - Five subagents checked 208 claims about the 70 cited works against the sources' full text.
  - I re-checked each WRONG finding myself against the extracted source text before applying a fix.
- **Result:** 169 SUPPORTED, 26 MINOR, 13 WRONG, 0 UNVERIFIABLE. All WRONG claims and 25 of the 26 MINOR ones were fixed; the 26th was overtaken by a rewording. One bib entry was retitled to its v2 title, and the OpenAI citation now points to the Luna model page. Details are in `paper/release/CITATION-AUDIT-2026-11-29.md`.
- **The one substantive change:** the paper said the Illusion audit found "calling without looking" in trained agents and pixel dependence in "untuned" Qwen3-VL. In the source, Qwen3-VL is a tool-trained model (tool-integrated RL), and calling without looking is its dominant mode. Corrupted returns collapse Mini-o3 and Qwen3-VL, but not DeepEyes or Thyme.
  - The intro, related work, Discussion paragraph 2 and Study 1 were rewritten to say this.
  - Our result now agrees with Illusion's Mini-o3 and Qwen3-VL finding.
  - The Discussion no longer frames the result as trained vs untuned, and says the same audit finds both patterns among trained models.
- **Also fixed:** the abstract and intro said compaction "carries the gain" in every arm; it is the largest share. They also gave the encoder-patch effect without its baseline (a shifted patch). Both are now consistent with the Discussion.
- **arXiv rules checklist:** passes.
  - The AI disclosure is present.
  - No AI is listed as an author.
  - The metadata is ASCII.
  - The abstract is 1,910 of 1,920 characters.
  - The comments give 40 pages, 5 figures and 12 tables.
  - The abstract and intro lead with the experiments.
  - The source passes arXiv's format checks: pdflatex on TL2025, no hidden files, allowed filenames, images well under 34 MP.
- **Builds:** `main.pdf` and `icml-anon.pdf` are 40 pages, clean and anonymous; `make_arxiv.sh` passed.

## 2026-11-30 — Go: release staged and published privately; arXiv submission tonight

- **Decision (Aidan, relayed by the project coordinator at about 21:15 ET):** "go". The paper is to be submitted to arXiv before the November slot closes at midnight ET.
- **Deviation from the release plan:** the GitHub repo and the OSF project are created **private** and stay private until the announcement, on the project coordinator's instruction. Both publish scripts made their targets public at the end; each now takes a private mode (`PRIVATE=1` for `publish_github.sh`, `--private` for `publish_osf.py`) that skips only that last step.
- **Sequence:** curate the log, stage, scan, then OSF, then GitHub; `make_arxiv.sh` and the web-form fields (`paper/release/arxiv/SUBMIT-NOW.md`) for Aidan.
