# CMPE 255 midterm project plan

## Executive summary

Use APS Failure at Scania Trucks to predict whether a recorded component failure is APS-related. A Codex coordinator will delegate the data audit, modeling, independent critique, and reporting to distinct model-backed specialists. Local Python will execute the analysis and enforce acceptance checks. The official test split will be scored once for a frozen set of models and thresholds. The submission will include one executed notebook, reusable skills, run evidence, reproduction instructions, and a presentation video link.

## Verified during setup

| Item | Finding |
| --- | --- |
| Workspace | Empty Git repository on `main` at the start, with no commits. The configured origin is `atomicbunnies/Scania-APS-Multi-Agent-Data-Science`. |
| Host | macOS 27.2.1 on arm64, Apple M5 with 10 cores, 16 GB RAM, about 294 GiB free. |
| Tools | Python 3.14.7 default and Python 3.12.14 available with `venv`. Git, GitHub CLI, curl, unzip, and Codex CLI available. Codex CLI reports ChatGPT sign-in. Jupyter and the proposed scientific packages were absent from both Python environments checked. |
| Official source | UCI's listing and the bundled description agree on the class definitions, 60,000 training records, 16,000 test records, and cost of `10 × FP + 500 × FN`. A false positive triggers an unnecessary inspection and a false negative misses an APS fault. [UCI dataset and citation](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks) |
| Local files | Preserved the [official ZIP](https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip), both original CSVs, and the original description under `data/raw/`. All three ZIP members passed CRC validation. All four local files passed `shasum -a 256 -c data/checksums.sha256` using locally recorded digests. |
| Training check | Python's CSV reader verified 20 preamble lines, a unique 171-column header (one target and 170 predictors), consistent row widths, 59,000 `neg` and 1,000 `pos` records (1.67% positive), and finite numeric predictors wherever the value was present. Lowercase `na` appeared in 850,015 predictor cells across 169 predictors and 59,409 records. No predictor was entirely missing. |
| Hold-out check | The test row count comes from the documentation. The test CSV has only been extracted and checked for integrity. |

Setup used the Python standard library and existing utilities. No packages were installed and no modeling or workflow-agent runs were started. Keep the raw files out of Git and distribute a download-and-verify command using the hash manifest. UCI labels the dataset CC BY 4.0 and the files carry Scania's GPL-3.0-or-later notice. Cite UCI and Scania and preserve the upstream originals locally. [UCI dataset and license](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks)

## Reference review

All four public repositories were shallow-cloned into temporary storage. The links below pin the revisions reviewed. Package compatibility was assessed from manifests and source. The two agent frameworks were neither installed nor run.

| Reference | Source findings and reuse decision |
| --- | --- |
| Business Science | MIT. The LangGraph supervisor routes to real specialists, including a tool-using EDA agent. Cleaning can generate and retry code. The H2O model evaluator has a `random_split_in_sample` fallback that can score observations used in fitting. The base stack includes LangChain/LangGraph, scientific packages, and Streamlit. H2O/MLflow and EDA libraries are extras. Python 3.12 meets the declared Python floor. Use the supervisor and EDA roles as references and write the hold-out evaluator for the assignment's protocol. [Pinned source](https://github.com/business-science/ai-data-science-team/tree/4ffeb7f38178aa250917f29b01355f8b89ba809e) |
| K-Dense AI | MIT. The Google ADK orchestrator runs stage implementation and review loops with structured confirmation. The coding agent uses the Claude Agent SDK. The documented setup uses Claude Code and OpenRouter and Anthropic credentials. The manifest restricts Python to 3.12 and depends on ADK, LiteLLM, and the Claude Agent SDK. Use the bounded correction loop and explicit review status as design references. [Pinned source](https://github.com/K-Dense-AI/agentic-data-scientist/tree/702dee9dfb9e5165ce51b52ad7b7885948df7cd1) |
| Emily2040 | Reviewed nine `SKILL.md` files and relevant helper source. The Python 3.12 catalog validator passed 25/25 skills. These are agent instructions with standard-library checkers. The checkout had no license grant located, so cite the methods and write project-specific instructions and checks. Revisit direct reuse if upstream permission is confirmed. [Pinned source](https://github.com/Emily2040/data-science-agent-skills/tree/f6a146581a847c3cde648aff0b7e6a399834e47a) |
| Eric Wang | MIT. The standard-library plugin validator passed for 10 plugins, 79 skills, and 45 commands. Relevant Markdown includes `validate-data-quality`, `handle-missing-data`, `classification`, `model-evaluation`, and `experiment-tracking`. Selectively adapt the classification and evaluation skills for Codex, preserving MIT notices. Run tracking can use local JSON. The marketplace metadata and validator cover plugin structure. [Pinned source](https://github.com/ericwang915/data-scientist-skills/tree/c8bfca72a6bdc1300a52963e59b420214cdefe19) |

### Emily2040 skills mapped to planned checks

| Inspected skills | Application to Scania |
| --- | --- |
| `dataset-contract-forensics`, `messy-data-cleanroom`, `missingness-mechanism-investigator` | Verify schema and raw-file preservation, profile missingness and document uncertainty about its mechanism. The generic profiler assumes a standard CSV header and misses lowercase `na`, so use the project parser. |
| `leakage-adversary` | Check predictor/target separation, split overlap, duplicate fingerprints, and fit scope. The upstream probe expects an explicit key. Scania's anonymized predictors do not establish a stable truck ID or event time. |
| `baseline-ablation-lab`, `metric-design-review-board` | Use identical splits for baselines and ablations. Predeclare FP/FN costs, the denominator for per-record cost, and diagnostics. The generic ablation helper assumes that larger scores are better. Use a lower-is-better cost check. |
| `evaluation-reality-check` | Vet split choice and uncertainty. Use declared slices only when supported by available features and sample counts. |
| `experiment-provenance-ledger`, `notebook-repro-packager` | Hash data, code and run artifacts, record versions and seeds, and check notebook paths, execution order, sequential comments, and embedded outputs. |

## Workflow and evidence

Use a coordinator prompt that explicitly requests native Codex subagents using role definitions under `workflow/roles/` and skills under `skills/`. The coordinator supplies stage inputs, explicitly names each applicable skill, and checks the returned evidence. The managed native collaboration session exposes live assignments and returns. Preserve agent-authored execution records and a separate curated coordination summary. [Subagents](https://learn.chatgpt.com/docs/agent-configuration/subagents), [Skills](https://learn.chatgpt.com/docs/build-skills)

| Stage | Workflow specialist | Required evidence and checks |
| --- | --- | --- |
| Data audit | Profiles official training data and proposes the schema, missingness handling, and duplicate policy. | Schema and training summary, read provenance, split integrity and coverage, missing-token check. |
| Modeling | Runs approved pipelines and a small comparison on the training partitions, then proposes thresholds and a frozen configuration. | Fold and split manifests, preprocessing fit scope, baseline comparisons, threshold sweep and confusion counts, cost reconciliation. |
| Independent review | Reads evidence for each stage, re-runs checks, challenges leakage and metric claims, and issues a pass or actionable revision. | Commands, exits and results, written critique, any corrections and recheck status. The reviewer cannot approve its own modeling work. |
| Final evaluation and reporting | Requests the approved deterministic evaluator after model lock, then assembles the executive summary and notebook from verified outputs. | Lock and input hashes, one final scored panel, report-to-artifact consistency, and executed notebook checks. Final critique checks interpretation and reporting. |

Give analysis agents a training-only assignment and use a process guard to deny access to the test CSV and the ZIP during numerical development. Verify the guard with a synthetic fixture. The release command requires a frozen manifest with split, data, code, model, threshold, and metric identifiers, plus passing machine checks and a reviewer decision. Log the hold-out release and cache its final metrics for notebook execution. Halt on failed checks and allow up to two documented corrections per pre-release stage, then stop for review. Exercise a deliberately failing synthetic case and preserve the actual failure and successful recheck. Any final scoring failure should be logged without changing the frozen choices.

Record stage, attempt, role, actual session/thread ID, skills and revisions read, commands and exit results, artifact hashes, critique and disposition. Keep development chats separate from workflow evidence. Preserve authentic events locally and publish a redacted, traceable subset with commands and outputs. Deterministic checks must run even when an agent returns a favorable critique. A numerical rerun uses pinned Python and saved configuration. A new agent run may produce different analysis notes.

## Modeling and evaluation

1. Parse the official training CSV and map `pos` to 1. Parse lowercase `na` as missing and fail on unexpected values. Reserve roughly 20% for stratified model/threshold validation with fixed seeds and saved indices. Audit duplicate predictor fingerprints first. If duplicates are meaningful, use stratified grouped splitting for both the outer partition and inner folds to keep equal fingerprints together. Report class support and the limits of testing truck-level or temporal independence.
2. Develop only on the fitting partition. Compare all-negative and all-positive baselines, class-weighted logistic regression with and without missing indicators, and histogram gradient boosting with and without class weighting. Use fold-local median imputation and scaling for logistic regression and native missing-value handling for boosting. Keep learned transformations inside scikit-learn `Pipeline` objects. Use seeded five-fold stratified CV within the fitting partition for fixed-threshold diagnostics and fold variation.
3. Score each preregistered pipeline on validation. Choose an operating threshold per nonconstant model using total cost, considering tied scores and both constant-decision endpoints. Ties favor fewer false negatives, then the higher threshold. Choose the model by validation cost and use the preregistered candidate order for ties. Treat these validation scores as selection evidence. Freeze the fitted models and thresholds together to preserve the score distributions used to select operating points.
4. Evaluate the predeclared comparison panel in one pass on the official hold-out. Present the selected model alongside both dummy baselines and the logistic benchmark, with the hold-out results excluded from model selection. Report total and per-record cost, TP/TN/FP/FN, positive-class precision and recall, F1, and average precision and ROC-AUC when scores support them. Include a training-validation threshold plot, a final cost and confusion comparison, and uncertainty or sensitivity clearly labeled by split. Discuss class imbalance, anonymized predictors, missingness, and the limits of transfer beyond this benchmark.

## Project structure and delivery

```text
PROJECT_PLAN.md                  Phase 1 decisions and findings
README.md                        Workflow and numeric replay, UCI citation, video link
Scania_APS.ipynb                  Single locally executed presentation notebook
workflow/                        Codex role prompts, runbook, and preregistered protocol
skills/                          Reusable SKILL.md packages and notices
data/raw/                       Local original download, ignored by Git
data/checksums.sha256            Source integrity manifest
src/                             Deterministic data, model, evaluation, and validation code
scripts/                         Notebook execution and final evaluation lock generation
tests/                           Synthetic checks for leakage, metrics, and release gate
artifacts/                       Frozen configuration, metrics, critiques, and run evidence
requirements.txt                 Pinned Python dependencies after compatibility checks
```

The notebook will cover the question and cost asymmetry, data and leakage controls, agent handoffs and a correction example, validation and final results, and the executive summary's operational implications in 12–17 minutes. Execute it locally with a clean kernel and retain inline plots and tables. Verify that each code cell's first line is the sequential `# [1]`, `# [2]`, and so on. Presentation in Colab should work from saved outputs. The public GitHub repository will include workflow evidence, source and notices, a numeric replay command, and the user's recording link.

## Dependencies, compute, and decisions

- Use Python 3.12 in `.venv` with NumPy, pandas, scikit-learn, Matplotlib, nbformat, nbclient, and ipykernel. Published macOS arm64 Python 3.12 wheels were checked for pandas, scikit-learn, and Matplotlib. Resolve, pin, and smoke-test the whole stack before the workflow run. [pandas](https://pypi.org/project/pandas/), [scikit-learn](https://pypi.org/project/scikit-learn/), [Matplotlib](https://pypi.org/project/matplotlib/)
- The training predictors occupy about 78 MiB as a dense float64 array. Budget roughly 2–4 GB peak RAM, 1–2 GB of free disk for the environment and artifacts, and 5–20 minutes of local CPU wall time for the proposed small search and notebook run. These are estimates. Cap parallelism at two fold workers and benchmark an initial fold. Agent latency and any retries are additional. A GPU is unnecessary for the proposed models.
- ChatGPT-authenticated Codex is the preferred workflow. The numerical replay has no model-provider dependency. Plan for Codex usage limits and a network connection for fresh agent execution. A separate API-backed framework adds model-provider usage and possibly a second credential, so it requires a separate choice and spending approval. The existing login is verified, but actual subagent availability and export behavior for this project still need a smoke test. [Codex authentication](https://learn.chatgpt.com/docs/auth)
- Phase 2 was authorized locally. The Phase 2 instructions reserve Git commits and pushes for later approval. The video remains a later deliverable.

## Phase 2 implementation decisions

The native Codex collaboration tools launch the four specialists using the checked-in role prompts under `workflow/roles/`. Specialists explicitly read the matching skill under `skills/` and preserve the commands, results, and skill digests they used. `artifacts/evidence/coordination.md` records assignments and handoffs separately from agent-authored evidence. See [the runbook](workflow/RUNBOOK.md) for replay and the managed session's export limitations.

`workflow/protocol.json` was frozen before model execution. Every predefined candidate participates in five-fold diagnostics at the fixed default decision rule. For the outer development validation partition, the minimum tuned cost across the complete candidate list selects the operating point and model. The selected pipeline is retained at the original fitting partition size. Validation metrics used for those decisions are selection evidence.

The development command verifies the official training digest and denies other raw-file opens in the numerical Python process. The workspace profile allows reads broadly, so agent task scoping and execution evidence complement the process guard. The release procedure remains separate and requires explicit approval tied to a final lock and a one-attempt marker. The workspace contains the raw originals in their existing location.
