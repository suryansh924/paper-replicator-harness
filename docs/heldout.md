# The held-out papers

Written 2026-12-14, before either paper was added to the repository and before
anything was run on them. Results are added below the line at the end.

## The papers

| id | Paper | Why |
| --- | --- | --- |
| `hnn` | Greydanus, Dzamba, Yosinski, **Hamiltonian Neural Networks**, arXiv 1906.01563 | A different method from SINDy. Its numbers are losses and energy errors from training small networks, which the paper says it did on a desktop CPU |
| `pde-find` | Rudy, Brunton, Proctor, Kutz, **Data-driven discovery of partial differential equations**, arXiv 1609.06401 | The generated code has to simulate its own data and recover several equations |

**Weaknesses, stated in advance.** PDE-FIND is by two of SINDy's authors and
uses the same family of method, and the harness was developed on SINDy. HNN is
the farther test, but its numbers are stochastic training results, the kind that
failed on PINN-I. Neither paper is from PaperBench or another evaluation set:
none of those checked had a paper that both reports numbers and runs without a
GPU or a downloaded dataset.

**How they were chosen.** PDE-FIND was named first. HNN was added the same day,
after the PINN-I repeats proved too heavy for the machine, and before either
paper had been run.

**Out of reach, expected to fail or be declined.** HNN's real-pendulum task uses
data that is not in the paper. PDE-FIND's Navier-Stokes example needs a fluid
simulation that the sandbox cannot run in its time limit.

## What is frozen

Everything at the git tag `heldout-freeze`: the prompts in
`harness/generation/`, the gates, the comparison, the orchestrator loop, the
sandbox image, the run profile (240 s per attempt for both) and the default
model (`gemini-3.5-flash-lite`). No prompt or gate changes after the tag. A
crash that has to be fixed is recorded below as a deviation, with its commit.

`git diff heldout-freeze -- harness sandbox_image` should stay empty.

The tag was moved twice on 2026-12-14, both times before either PDF was added:
for a 300 s request timeout in the model client after hung requests stalled two
SINDy repeats, and for HNN's run profile.

## What is written after the freeze, and how

- The PDFs, at `papers/<id>/paper.pdf`.
- A claim list (`eval/gold_claims/<id>.json`) and a grading rubric
  (`eval/external_grader/rubrics/<id>.json`) for each, **before the first run**,
  so neither can be shaped by what the pipeline did. Claude wrote drafts from the
  PDFs alone. A claim list counts only once a person has approved it.
- The rubrics cover less than the claim lists, and each says why in its
  `scope_notes`: three of HNN's five tasks, and six of PDE-FIND's seven table rows.
- A rubric's `internal_target_ids` can only be filled in once extraction has named
  the targets. They link the grader's claims to the matrix for the comparison and
  never affect a grade (`tests/test_external_grader.py`).
- Both papers print scaled numbers (x10^3, percent), so the claim lists and
  rubrics accept either reading (`also_accept`). The grader and the scorer gained
  that option in the same commit; neither is part of the frozen pipeline.

## Commands

```bash
python scripts/init_paper_workspace.py <id>            # extraction
python scripts/run_reproduction.py <id> --isolate      # the canonical run
python scripts/run_external_grader.py <id>             # grades that run
python scripts/run_repeated.py --paper <id> --runs 5
python scripts/score_extraction.py <id> --matrix heldout=papers/<id>/workspace/reproduction_matrix.json
```

## Changes made after extraction and before any run

- The HNN rubric's `internal_target_ids` were filled in.
- The HNN rubric's ideal-pendulum pattern also matched the real and pixel
  pendulum sections, so it was tightened. No paper value or tolerance changed.

## What extraction did, found before any run

Recorded as it came out; the prompts are frozen.

- **HNN:** 36 targets, one per table cell, with the paper's +/- as tolerance.
  The two-body scale factor was misread: the claims say x10^9 for the losses and
  x10^3 for the energy errors, where the table says x10^6.
- **PDE-FIND:** 19 targets, each an equation coefficient, with Table I's error as
  its tolerance. Five of them are the coefficient of u_t or iu_t, which is 1 by
  the form of the equation, so matching one shows nothing. Both two-dimensional
  systems lost most of their terms.
- **The PDE-FIND claim list and rubric are in the wrong unit.** They ask for
  Table I's error percentages. The claim-list README says one claim per
  coefficient, which is how the SINDy rubric reads an accuracy statement and how
  extraction read this table. Both files are left as committed: rewriting them
  now would not be blind. So the rubric's result leaves cannot be met by a report
  that states coefficients, and recall against the draft list means nothing
  until a person rewrites it.

## What these papers cannot measure

No harness data is defined for either (that would be a gate-side change made
after seeing the paper), so a match is against the paper's own printed number,
which the generator could in principle know from training. The cheat pass rate
for both is **not measured**.

---

## Results

None yet.
