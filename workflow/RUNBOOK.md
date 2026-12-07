# Running the training-only workflow

Use one Codex session as coordinator. Explicitly delegate each role with the instructions in `workflow/roles/` and tell its agent to read and apply the named project `SKILL.md`. The role files are portable task configuration for the native collaboration tools. Keep the developer work and the actual scientific execution distinct when collecting evidence.

1. Rehearse each role on synthetic data. Require command output, a returned finding, and an artifact. A refusal or failure needs a documented fix and recheck.
2. Freeze `workflow/protocol.json` before running models. Have the data specialist run `.venv/bin/python -m src.guard src.data`, verify the data gate, and hand off the exact completed split hashes.
3. Have the modeling specialist run `.venv/bin/python -m src.guard src.modeling` against the approved splits. Scope corrections to the failed check. Keep failed attempts in the evidence record, repeat the applicable check, and stop after two unsuccessful corrections.
4. Have an independent review agent run the verification suite and author a pass or revise decision with evidence. The coordinator assembles the final lock only after a pass.
5. Have the reporting specialist execute the development notebook locally and validate its saved outputs. Verify output formatting and actual result values against the audited artifacts.

The numerical inputs, fitted model file and per-row evidence stay local. Public artifacts contain aggregate results and curated evidence records. These records identify the actual native agent by its collaboration task name. Artifacts are written by the specialist from executed commands and findings. The coordination record is a separate manually maintained summary of assignments and returns. This managed session does not expose a per-child JSONL export tool. Reproduce evidence by running the documented commands and opening the relevant child threads in a new run.

Each numerical stage admits only the canonical training bytes whose SHA-256 is preregistered. The development Python entry point denies opens of other paths under `data/raw/` and emits access evidence. This is process-level evidence. Agent shells receive an explicit training-only task scope. The workspace itself is readable, so this is not a filesystem isolation claim.

## Official evaluation release design

The coordinator generates the lock with `.venv/bin/python -m scripts.freeze_evaluation` after independent review. The lock includes the selected and comparison pipelines, thresholds, feature order, metric definitions, and exact input artifact digests. The test digest already exists in the Phase 1 manifest. Generating the lock does not reopen that file.

In a later phase, after the user explicitly authorizes official scoring, the coordinator records the authorization reference and exact lock digest in a private release record. The isolated final evaluation command verifies the release and creates an exclusive one-attempt marker before opening the official CSV. It scores the predeclared panel without refitting and writes aggregate results. An interrupted or failed attempt preserves the marker and needs a separately reviewed disposition. Development scripts and notebook cells never call the release entry point.
