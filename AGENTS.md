# CFP research prototype

Read README.md, docs/IMPLEMENTATION.md and docs/RESULTS.md before changing code.
This repository is a review snapshot of a paper-oriented prototype.

- Current experimental scope (author decision, 2026-12-10): pp=1 with
  4/8/16-GPU SPMD, representative model widths and real inputs, reducing depth
  as needed for memory. Defer new PP and pipeline-combination work; preserve prior results.
  See docs/reviews/2026-12-10-author-direction.md for decisions and proposed extensions.
- Work toward the paper mechanisms: relation analysis, legal grouping,
  joint grouping/sharding/conversion selection, dynamic membership and paired backward execution.
- Keep changes narrow and checks proportional to the concrete research question.
- Distinguish implemented behavior, measured results and proposed extensions.
- Preserve numerical failures and negative performance results.
- Read current design and relevant code; no historical chat review is required.
- Deployment paths and scheduler settings in exported launchers are placeholders.
- Running scripts requires explicit resources and data configuration; this repository
  does not authorize accessing a particular cluster or starting experiments.
- Third-party licenses and provenance remain with their source directories.
