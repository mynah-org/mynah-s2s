# Agent guide: mynah-s2s

mynah-s2s is the speech-to-speech **runtime**: engines, streaming inference, serving, web UI and their tests. It is
experimental research code (see `README.md`).

## Start here
1. `README.md` (profiles, install, run), `docs/architecture.md`, `docs/running.md`, `docs/limitations.md`.
2. `PLAN.md` for the current work, `CONTRIBUTING.md` for how changes are made.
3. `make help` lists every target. `make test-engine` is the CPU suite that CI runs (no GPU, no weights);
   `make smoke` is the GPU gate of a machine.

## Related projects (boundaries)
This repository owns runtime integration, streaming, serving and performance. **UPB**
(https://github.com/mynah-org/upb) owns phonetic model research, training, checkpoints and releases. **STIT**
(https://github.com/mynah-org/mynah-stit) owns reusable speech analysis, evaluator calibration and integrity
tooling. Interfaces, versions and the cross-repository workflow: `docs/related-projects.md`.
- Do not add training code, research checkpoints or evaluator implementations here: they belong to UPB or STIT.
- UPB promotes its shared model generation by generation; a loader here targets a published generation's tag and
  input contract, never a research checkpoint.
- Do not import from a sibling checkout. A model reaches this runtime only as a published release tag.

## Independent verification
A change that can affect model quality, what is served, or execution safety (model loading, audio paths, gates,
benchmarks whose numbers are published) is independently reviewed before its results are treated as authoritative,
whoever wrote it; passing tests is not correctness. Show regression tests failing on the defective code and state
what earlier results a found defect affects. Low-risk changes need no review. The shared policy is in the UPB
repository (`docs/REVIEW_POLICY.md`, https://github.com/mynah-org/upb).

## Rules
- This is a public repository: no hosts, addresses, home paths, credentials, client or person names in tracked
  files or commit messages.
- Commits: English, imperative subject, a body that says what changed and why. Stage files explicitly.
- Weights, datasets and audio are downloaded by the setup targets; they are never committed (small demo clips of
  the web UI are the stated exception).
- Report what was verified. A command that exits 0 is not a pass until its output was checked; write NOT VERIFIED
  where nothing was measured.
