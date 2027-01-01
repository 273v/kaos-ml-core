# Changelog

All notable changes to `kaos-ml-core` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]

### Security

- Refreshed `uv.lock` and `Cargo.lock`, which clears the known
  vulnerabilities in the locked certifi, filelock, fsspec, pillow and pyjwt.
  One remains: pillow 13.0.0 (CVE-2026-137940) has no fixed release yet. It
  is locked only through the dev group.

### Changed

- Updated the pinned GitHub Actions.

## [0.1.5] — 2026-09-23

### Fixed

- `[build-system]` now requires `maturin>=1.8.2`. maturin 1.8.0 and 1.8.1
  cannot parse the PEP 639 `license-files` list, so an sdist build that
  resolved them failed.

## [0.1.4] — 2026-09-23

### Fixed

- `[mcp]` extra now requires `kaos-mcp>=0.1.5`. Older kaos-mcp releases
  leave `mcp` unbounded, so a fresh install could resolve mcp 2.x, which
  removed `mcp.server.fastmcp` and made `import kaos_mcp` fail.

### Changed

- pyo3 0.29.2 and a Python lock refresh (pillow 12.3.0 security fix,
  scipy 1.18.1 with Python 3.15 wheels).

## [0.1.3] - 2026-06-23

## [0.1.2] — 2026-05-25

Dependabot batch.

### Dependabot

- chore(deps): bump the deps-minor group with 10 updates (#30)

## [0.1.1] — 2026-05-23

audit-04 remediation: classifier bump (Family D) + `register_ml_tools`
public re-export (§23-D).

### Changed

- `pyproject.toml` classifier bumped from `Development Status :: 3 - Alpha`
  to `Development Status :: 5 - Production/Stable` to reflect the
  0.1.0 GA release (WU-L #543) that froze the public API for the
  0.1.x line. Closes audit-04/kaos-ml-core.md Family D (classifier drift).
- **audit-04 §23-D `register_ml_tools` re-export.** Top-level
  `kaos_ml_core.__all__` now includes `register_ml_tools` and the
  callable is imported into the package namespace. Pre-fix, the
  package docstring (`__init__.py:20`) and the README concept table
  (`README.md:199`) both treated `register_ml_tools` as part of the
  public surface, but the actual `__init__.py` did not re-export it —
  callers had to know to `from kaos_ml_core.tools import
  register_ml_tools`. The import is placed AFTER the `__version__`
  bind block because `kaos_ml_core.tools` reads `__version__` from
  this module at import time, and any earlier import would trigger a
  circular import.

### Tests

- `tests/unit/test_register_ml_tools_reexport.py` — pins identity
  (top-level IS `kaos_ml_core.tools.register_ml_tools`) plus
  `__all__` membership so the regression cannot reopen silently.


## [0.1.0] — 2026-05-20

### Released

- 0.1.0 GA — WU-L of GA plan. First stable release. Public API frozen.
- Pin floor raised to `>=0.1.0,<0.2` across all kaos-* runtime and
  optional dependencies. Refreshed `uv.lock` to pick up the 0.1.0
  line of every upstream.

### Internal

- WU-L of the 0.1.0 GA plan
  (`kaos-modules/docs/plans/2026-05-20-0.1.0-ga-plan.md`).


## [0.1.0rc1] — 2026-05-20

### Changed — WU-J of 0.1.0 GA plan

- Release candidate; pin floor raised to `>=0.1.0rc1,<0.2` across
  kaos-* deps; freezes public API ahead of 0.1.0 GA.
- Cargo `[package].version` bumped `0.1.0-alpha.4` → `0.1.0-rc.1`;
  Python wheel metadata follows via maturin (`0.1.0rc1`).
- Runtime pins: `kaos-core`, `kaos-content`, `kaos-nlp-core` raised
  to `>=0.1.0rc1,<0.2`.
- Optional extras: `[transformers]` (`kaos-nlp-transformers`),
  `[llm]` (`kaos-llm-core`), `[mcp]` (`kaos-mcp`) all raised to
  `>=0.1.0rc1,<0.2`. The `<0.2` ceiling is load-bearing for
  `kaos-nlp-transformers` (legacy 0.2.0a* line still on PyPI).
- Dev pin: `kaos-pdf` raised to `>=0.1.0rc1,<0.2`.
- `uv.lock` refreshed: kaos-core, kaos-content, kaos-llm-client,
  kaos-llm-core, kaos-mcp, kaos-nlp-core, kaos-nlp-transformers,
  kaos-pdf all → 0.1.0rc1.

### Verified

- Rust QA: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`,
  `cargo test --no-default-features` (1 passed), `maturin develop --release`.
- Python QA (with `--extra transformers --extra mcp`):
  `ruff format --check`, `ruff check`, `ty check`,
  `pytest -m "not live and not network and not slow and not integration"`
  → 199 passed, 1 skipped, 8 deselected.


## [0.1.0a4] — 2026-05-20

### Changed — kaos-core 0.1.0a12 catch-up (WU-D.2)

- Layer 1 Rust+Python catch-up release per the 0.1.0 GA plan
  (WU-D.2 — largest delta in the layer). Runtime pin bump:
  `kaos-core>=0.1.0a4` → `kaos-core>=0.1.0a12,<0.2` (post-URI redesign
  + 0.1.0a12 capability type). No source changes required — this
  package's Rust core has no kaos-core dependency at the boundary, and
  the Python wrappers operate on `kaos-content` AST primitives that
  already align with the current contract.
- `uv.lock` refreshed: `kaos-core` 0.1.0a10 → 0.1.0a12.
- Linux x86_64 `maturin develop --release` build is green; CI matrix
  builds macOS arm64 + Windows wheels on tag push.

### Verified
- Rust QA: `cargo fmt`, `cargo clippy --all-targets -- -D warnings`,
  `cargo test --no-default-features` (1 test passed; this crate's
  Rust surface is a version stub).
- Python QA (with `--extra transformers --extra mcp`):
  `ruff format --check`, `ruff check`, `ty check`,
  `pytest -m "not live and not network and not slow and not integration"`
  (199 passed, 1 skipped — "kaos-nlp-transformers is installed; cannot
  test import-error path", 8 deselected).


## [0.1.0a3] — 2026-05-16

### Fixed

- **`kaos_nlp_transformers` REGISTRY import path corrected.**
  `tools.py` referenced `kaos_nlp_transformers.models.REGISTRY`,
  which broke when `kaos-nlp-transformers` 0.2.0 reorganized its
  public surface to expose `REGISTRY` at the top level. The
  Pipeline-train tool now imports from the documented public
  path `kaos_nlp_transformers.REGISTRY`. Behavior is unchanged
  on the happy path; the previous ImportError-swallow now
  succeeds and records the embed-model revision in the Pipeline
  envelope.

### Changed

- **Lockfile refreshed across kaos-* siblings.** Pinned sibling
  package versions catch up to today's releases — `kaos-core`
  → 0.1.0a7, `kaos-content` → 0.1.0a8, `kaos-llm-client` →
  0.1.0a4, `kaos-llm-core` → 0.1.0a12, `kaos-mcp` → 0.1.0a4,
  `kaos-nlp-core` → 0.1.0a8, `kaos-nlp-transformers` → 0.2.0a8,
  `kaos-pdf` → 0.1.0a4. The published base-install constraints
  are unchanged.
- **Significantly slimmer transitive dependency footprint.**
  `kaos-nlp-transformers` 0.2.0a8 statically links the ONNX
  Runtime into the Rust cdylib and ships HuggingFace tokenizers
  via the Rust crate, so the transitive Python deps for
  `onnxruntime`, `protobuf`, `tokenizers`, `py-rust-stemmers`,
  `mmh3`, `loguru`, `requests`, `urllib3`, and `win32-setctime`
  are no longer pulled in.

### Infrastructure

- Public-PR CI workflows hardened.
- Dependabot migrated to the uv ecosystem with a 72-hour cooldown
  matching the rest of the kaos-* org.
- CycloneDX SBOM release asset (F8).
- CODEOWNERS expansion + Dependabot + OpenSSF Scorecard.
- Smoke-test wheel filename globbed in CI so it survives
  version bumps.

### Documentation

- Fixture provenance README backfilled (audit-03 D9).


## [0.1.0a2] — 2026-05-11

### Fixed

- **CI: Python 3.15 ``pillow`` source-build failed for missing
  libjpeg/zlib headers.** No published Pillow wheel exists for 3.15
  (pre-release) yet, so uv source-builds. Pillow's setup.py raises
  ``RequiredDependencyException: jpeg`` immediately when the system
  dev packages are absent. The CI workflow was missing the apt-get
  install step entirely (uses `ubuntu-latest`, not the self-hosted
  runner). Added the standard image-codec apt-get list (libjpeg,
  zlib, tiff, freetype, lcms2, webp, openjp2, imagequant) gated on
  ``runner.os == 'Linux'``. Also normalised the Install dependencies
  step to ``shell: bash`` for cross-OS consistency with the Run
  tests step. The 3.15 leg stays ``experimental: true``. Files:
  ``.github/workflows/ci.yml``.
### Security

- **bandit + vulture now run in both pre-commit and CI.** The
  ``.pre-commit-config.yaml`` gains two new hooks (bandit static
  security scan + vulture dead-code scan), mirrored by jobs in
  ``security.yml`` so the scan is publicly visible on every PR.
  Bandit skip list is justified inline per audit
  (``B101,B404,B603,B607``); vulture runs at ``--min-confidence
  100`` with a shared ``--ignore-names`` list for framework
  callbacks / signal handlers / OAuth field names that vulture
  can't infer from the import graph alone. Both hooks currently
  pass clean. Mirrors the rollout pattern from kaos-core.
### Changed

- **uv.lock is now tracked in git.** Previously gitignored at v0.1.0a1
  because the ``[mcp]`` optional extra (and the ``kaos-mcp`` dev
  dependency) referenced a sibling not yet on PyPI; ``uv lock``
  couldn't resolve them. ``kaos-mcp`` shipped (0.1.0a2), so the
  original gating reason no longer applies. Tracking the lockfile
  gives reproducible local dev environments, lets Dependabot surface
  sibling-version bumps as PRs, and makes the supply-chain pin set
  publicly auditable. Mirrors the org-wide convention being adopted
  across all 16 kaos-* repos.

### Added

- **Per-wheel smoke test in release.yml** — every built wheel now
  imports its target package on its target runner before
  publish-pypi gates. Catches PE/ELF/Mach-O dyld issues, ABI
  mismatches, and missing-runtime-dep surprises that the build step
  alone can't see. Pre-fix, all 5 wheels uploaded blind.

### Removed

- **musllinux wheels (Alpine Linux / musl libc)** dropped from the
  release.yml matrix. ``kaos_ml_core-*-cp313-abi3-musllinux_1_2_x86_64.whl``
  and ``-aarch64.whl`` will not ship on the next release. Family-
  consistency move (matches kaos-nlp-core / kaos-graph /
  kaos-nlp-transformers): downstream sibling kaos-nlp-transformers
  can't ship musllinux because ort's ``download-binaries`` feature
  pulls Microsoft's official libonnxruntime which is glibc-only.
  Shipping musllinux for kaos-ml-core while the ML sibling can't
  install on Alpine creates a fragmented user experience. Pre-1.0
  alpha allows the platform reduction; the 0.1.0a1 release retains
  its musllinux wheels on PyPI for standalone Alpine users
  (``pip install kaos-ml-core==0.1.0a1``).

## [0.1.0a1] — 2026-05-08

First public alpha. Closes the eight `audit-01` findings (KMC-001..008,
documented below) and ships the full classical-ML pipeline for
classification of legal documents at four granularities.

This release was paused mid-prep on 2026-05-08 to address scope gaps
surfaced during a functionality review (the package shipped the
6-step happy path but missed evaluation, threshold tuning, pipeline
persistence, granularity levels beyond paragraph/sentence, and the
agentic MCP surface that the docs claimed). Those gaps are now closed.

### Added

- **`metrics.py`** — `Metrics` (precision, recall, F1, accuracy, ROC
  AUC, confusion matrix, support, **Wilson 95% recall CI**) +
  `evaluate(y_true, y_pred, *, y_proba, classes, confidence)` +
  `wilson_score_interval(positives, total, confidence)`. Wilson 1927
  hand-rolled (no scipy dependency) and tested against tabulated
  reference intervals at the boundary cases. Closes CLAUDE.md hard
  rule #3 ("never report a recall point estimate without a Wilson 95%
  CI").
- **`split.py`** — `SplitResult(train_idx, test_idx, control_idx)` +
  `stratified_split(labels, *, test_frac, control_frac, seed)`.
  Stratified two-step split (peel control, then peel test from the
  remainder) on top of `sklearn.model_selection.StratifiedShuffleSplit`.
  The `control_idx` is what `tune_threshold` consumes — closes
  CLAUDE.md hard rule #5 at the API level.
- **`threshold.py`** — `ThresholdResult` + `tune_threshold(y_true,
  y_proba, *, target_recall, target_precision)`. Sweeps
  `precision_recall_curve` and picks the operating point. Refuses
  hard predictions (0.0/1.0 only) with a `RuntimeWarning` pointing at
  CLAUDE.md hard rule #5. Mutually exclusive targets enforced.
- **`pipeline.py`** — `Pipeline(@frozen, slots)` bundling
  `embed_model_id`, `embed_revision` (pinned), `classifier`,
  `threshold`, `classes`, `kaos_ml_core_version`, `train_metrics`,
  `notes`, `extras`. Methods: `predict(corpus) -> TabularDocument`,
  `predict_proba(corpus) -> np.ndarray`, `save(path)`, `load(path)`.
  Persistence: a directory with `manifest.json` (carrying the magic
  string `kaos-ml-core/pipeline:v1` — load refuses files without it,
  matching the kaos-graph A2-#4 hardening pattern) + `classifier.joblib`.
  Cross-version load: refuses manifests with `format_version >`
  installed kaos-ml-core's; warns on `embed_revision` drift between
  manifest and live registry but does not refuse.
- **`aggregate.py`** — `aggregate_predictions(predictions, *, by,
  method, positive_class)` rolls fine-grained predictions up to a
  coarser key (`doc_uri`, `section_ref`, etc.). Six methods: `any`,
  `all`, `max`, `mean`, `count`, `majority`. Output preserves
  `supporting_block_refs` (semicolon-separated, capped at 50) so a UI
  can drill from doc-level decisions back to the triggering paragraph.
  Built on top of `kaos_content.model.tabular.TabularDocument`.
- **`tools.py`** — `register_ml_tools(runtime)` registers 11 MCP tools
  spanning the full lifecycle: `kaos-ml-build-corpus`,
  `kaos-ml-corpus-info`, `kaos-ml-cluster`,
  `kaos-ml-label-seeds-with-llm`, `kaos-ml-train`, `kaos-ml-evaluate`,
  `kaos-ml-tune-threshold`, `kaos-ml-predict`, `kaos-ml-aggregate`,
  `kaos-ml-save-pipeline`, `kaos-ml-load-pipeline`. Session-scoped
  registries (`_CORPORA`, `_PIPELINES`, `_PREDICTIONS`) keyed by
  `KaosContext.session_id`, same shape as kaos-tabular's `_ENGINES`.
  Tool descriptions explicitly chain prerequisite + follow-up tools so
  an agent can run the full TAR / due-diligence flow end-to-end.
- **`Corpus.from_documents(level="section")`** — group paragraphs by
  `section_ref`; concatenate intra-section paragraphs into one
  CorpusUnit. Joins `level="paragraph"`, `"sentence"`, `"document"`
  for **four supported granularities**, matching the contract-analytics
  / due-diligence / ediscovery use-case grid.
- **`train_logreg`** now accepts EITHER a sparse `dict[int, str]`
  (legacy v0 shape from `label_seeds_with_llm()`) OR a dense
  `np.ndarray | list[str]` aligned with X (the new
  `stratified_split`-driven flow). Backward compatible.
- **23-symbol public API** (was 13). New top-level exports: `Metrics`,
  `Pipeline`, `PipelineError`, `SplitResult`, `ThresholdResult`,
  `aggregate_predictions`, `evaluate`, `stratified_split`,
  `tune_threshold`, `wilson_score_interval`.
- **Optional extras** (all resolvable as of 0.1.0a1): `[transformers]`
  → `kaos-nlp-transformers>=0.1.0a2`, `[llm]` → `kaos-llm-core>=0.1.0a3`,
  `[mcp]` → `kaos-mcp>=0.1.0a2`. No vaporware extras.

### Security (audit-01)

Pre-release audit pass `audit-01` (8 findings, all fixed with
regression tests).

- **KMC-001 (MED) — benchmark tests separated from `tests/unit`.**
  Benchmark workloads moved to `tests/benchmarks/` and re-marked
  `pytest.mark.benchmark` so the bounded unit command no longer pulls
  benchmark workloads.
- **KMC-002 (MED) — `live` marker registered for credential-bearing
  tests.** Live LLM tests get both `integration` and `live` so
  validators can select tiers cleanly.
- **KMC-003 (MED) — Cargo metadata.** `Cargo.toml` carries
  `repository`, `homepage`, `documentation`, `readme`, `keywords`,
  `categories`, plus `[package.metadata.docs.rs]`.
- **KMC-004 (LOW) — Rust crate-root warning lints + free-threaded PyO3
  module.** `rust/lib.rs` declares `#![warn(rust_2018_idioms,
  rust_2021_compatibility, unreachable_pub, unused_qualifications)]`;
  PyO3 root module annotated `#[pymodule(gil_used = false)]`.
- **KMC-005 (LOW) — dev dependency group aligned with the platform
  baseline** (`pytest>=9.0.3`, `pytest-asyncio>=1.3.0`,
  `pytest-cov>=7.1.0`, `ty>=0.0.34`).
- **KMC-006 (LOW) — uv cache keys for the Rust extension.**
  `[tool.uv].cache-keys` covers `pyproject.toml`, `Cargo.toml`, and
  `**/*.rs`.
- **KMC-007 (LOW) — public API export renamed from `_rust_version` to
  `rust_version`.** No private-name binding in `__all__`.
- **KMC-008 (LOW) — `embed_corpus(settings=...)` keyword.** Settings
  injection at the call site.

### Changed

- README rewritten to describe the actual shipped surface — full
  end-to-end Quick Start backed by `tests/integration/test_pipeline_endtoend.py`.
  No vaporware Rust-hot-path paragraph; the Rust crate stays a
  `version()` smoke-test stub in 0.1.0a1 (v2.0+ phases land hot paths
  there as profiling warrants).
- License flipped from `LicenseRef-Proprietary` to `Apache-2.0`
  (PEP 639 string form). LICENSE (`md5 18c184a417afab6dcc2bebdd20e0add1`)
  + NOTICE shipped.
- All five `[project.urls]` declared (Homepage, Documentation,
  Repository, Issues, Changelog) for PyPI page rendering.

### Deferred (honestly documented; v0.1.0a2 / v1.x)

- **TF-IDF / sparse features** — `tfidf_corpus()` exists as a
  `NotImplementedError` stub. v1.1 wires `kaos_nlp_core.search.Searcher`
  + `SparseTermMatrix`.
- **Active learning** — `[al]` extra with `small-text>=2.0`. v1.6.
- **Calibration helpers** — Platt scaling / isotonic regression
  wrappers around sklearn. Users can use `sklearn.calibration.CalibratedClassifierCV`
  directly today.
- **CLI `train` / `evaluate` / `predict` subcommands** — only `info`
  ships in 0.1.0a1. The Python API and MCP tool surface are the
  canonical entry points.
- **Reranker integration in the labeling step** — kaos-nlp-transformers
  ships `CrossEncoderReranker`; we don't yet use it in `label.py`.
  Future: refine the seed-labeling step by reranking the cluster
  representatives.
- **Clause-level granularity** — needs a clause chunker that doesn't
  yet exist. v0 supports `paragraph` / `sentence` / `section` /
  `document` and users with custom chunkers can call
  `Corpus.from_units(...)` to build any granularity manually.

### License

This release is the first to ship under the Apache License 2.0. Earlier
internal versions were proprietary.

[Unreleased]: https://github.com/273v/kaos-ml-core/compare/v0.1.0a2...HEAD
[0.1.0a2]: https://github.com/273v/kaos-ml-core/compare/v0.1.0a1...v0.1.0a2
[0.1.0a1]: https://github.com/273v/kaos-ml-core/releases/tag/v0.1.0a1
