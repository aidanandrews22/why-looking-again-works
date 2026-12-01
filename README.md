# Why Looking Again Works: A Causal Audit of Training-Free Visual Tool Use (release artifacts)


Code, preregistrations, locks, analysis outputs and the curated decision log for *Why Looking Again Works: A Causal Audit of Training-Free Visual Tool Use* (arXiv link to follow), covering Studies 1, 2, 2b and 3. The raw records (every model call's request and response, the per-condition results and the run logs) are attached to this repository's release `records-v1` (https://github.com/aidanandrews22/why-looking-again-works/releases/tag/records-v1).

## What is here

| Path | Contents |
|---|---|
| `aidan_vision/` | The harness, byte-identical to code snapshot `806120b9` (`code_snapshot_run_20261111T164827Z.tar.gz` in `records-v1`). It ran Study 3's Gemma@1120 and Qwen3.8 arms and Part B, and wrote Study 2b's reported analysis. Study 2's 16 locked implementation hashes and Study 3 Part A's 17 match it. It differs from snapshot `7fd38bc8` (in `records-v1`), which ran Study 2, Study 2b and Study 3's first two arms, only by Part B's module and tests and a fix to Study 2b's accuracy normalization. Study 1's code is a separate snapshot in `records-v1`. |
| `launchers/` | The shell wrappers that ran each stage, as run, and Study 3's arm configuration. Paths are the authors' machine. |
| `preregistration/` | The preregistration documents, byte-identical to the versions recorded in the locks and the decision log. |
| `locks/` | Every lock's JSON files (`lock.json`, `manifest.json`, `plan.json`, and Study 3 Part A's `evidence.json`), including superseded locks. Images are excluded (see below). |
| `results/` | `analysis.json` for each study and part, smoke gates, Study 2's `supplement.json` (post-hoc analyses), the outage-sensitivity analyses, and Study 1's registered descriptives. |
| `decision-log.md` | The project decision log, curated: internal tooling, session names, local paths and credential details are removed. |
| `SHA256SUMS`, `SHA256SUMS-osf` | Hashes of every file here, and of every file in `records-v1`. |

Paths the paper cites are the run directories on the authors' machine. Here they are:

| Paper | Here | In `records-v1` |
|---|---|---|
| `output/paper_audit_run_20261105/analysis.json` | `results/study2/analysis.json` | `records_study2.tar.gz` |
| `output/mechanism_run_20261111/analysis.json` | `results/study3_partA/analysis.json` | `records_study3_partA.tar.gz` |
| `output/mechanism_whitebox_run_20261111/analysis.json` | `results/study3_partB/analysis.json` | `records_study3_partB.tar.gz` |

## Benchmark images are not redistributed

V\*, TreeBench and ZoomBench images come under their own upstream terms (SA-1B images are research-only), so no image, crop or rendered evidence image is included.

Every manifest records each image's SHA-256. To rebuild the images, re-run the lock command against the pinned benchmark revisions and compare the manifest. For Study 2 the command is `python -m aidan_vision.benchmarks.paper_audit lock`, and for Study 3 `launchers/mechanism_lock.sh`; see `aidan_vision/README.md`. The crops and Study 3's evidence images are regenerated from the images and the recorded boxes by the same code.

## Verifying

1. `sha256sum -c SHA256SUMS` checks this repository; `sha256sum -c SHA256SUMS-osf`, run in a folder holding the `records-v1` downloads, checks those.
2. A lock's digest is the hash of its JSON files. The runner recomputes it and refuses a mismatch.
3. Implementation hashes in each smoke gate and run header can be checked against the files in the matching code snapshot.

## Notes on names in the frozen documents

The preregistrations and locks are released unedited so that their hashes verify. They mention:
- `research-a2`, the AI assistant that coordinated the project's runs and reviews on the author's behalf;
- `Infisical`, a credential manager used to inject API keys (no keys or secrets appear anywhere);
- local paths on the authors' machine.

## License

Code (`aidan_vision/`, `launchers/`): MIT (`LICENSE`). Preregistrations, locks, results, run records and the decision log: CC BY 4.0 (`LICENSE-DATA.md`). The benchmarks keep their own licenses.

## Citation

BibTeX to follow with the arXiv ID.
