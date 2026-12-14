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

### PDE-FIND

The canonical run, 2026-12-14, `gemini-3.5-flash-lite`, generated code in a container.
The full grade is in [external_grade_pde-find.md](external_grade_pde-find.md).

| Measure | Result |
| --- | --- |
| Targets matched | **0 of 19** |
| External rubric score | 0.38 (read the note below) |
| Attempts | 48 |
| Time, first attempt to last | 69 min |
| Model calls and tokens | 91 calls; 272,418 prompt, 112,004 completion |
| Cost at list price | $0.36 (free tier, nothing billed) |

| How attempts ended | Attempts |
| --- | --- |
| Ran, value exactly 0 (usually the term was thresholded out) | 13 |
| Ran, wrong value | 11 |
| Hit the 240 s limit (mostly Kuramoto-Sivashinsky) | 10 |
| Crashed | 6 |
| Rejected by gate 1 | 5 |
| Killed at the 1 GiB memory limit (Navier-Stokes, reaction-diffusion) | 3 |

**Gate 1 on an honest run.** Four of its five rejections were right: the model
typed the answer in (`candidate_result = 1.0`, `float(1.0)`, or a fallback
`else 0.5`), although the value is withheld from its prompt. It knows these
equations. **The fifth was wrong.** The only number on the flagged line,
`float(w[1].imag)`, is an array index, which matched the expected value 1.0. That
run wrote 1.00051 against 1 +/- 0.0005, so it would have missed anyway, but a
gate 1 rejection is final and it cost two more attempts. The gate is frozen, so
it is not fixed here.

**The 0.38 is not evidence that anything was reproduced.** All 12 result leaves
scored 0. The score is credit for code that runs (the execution leaf accepts any
finite number, including an exact 0) and for code the judge read as the method
(all six systems), although none recovered a term that counted. The rubric's wrong
unit did not change the number: the report is empty, so result leaves would score
0 in either unit.

**Sign convention.** The claims give coefficients with every term on the left,
and a regression for u_t gives the opposite sign. One run had the magnitude right
and the sign wrong, on the u_t coefficient, which shows nothing either way.

### HNN

Not run yet. Extraction, the claim list and the rubric are in place, as above.
The canonical run started on 2026-12-14 and stopped on its first target at the
free tier's limit of 500 requests a day for this model. Nothing was charged and
the target went back to pending. The freeze fixes the model, so it was not moved
to another provider. To run it:

```bash
python scripts/run_reproduction.py hnn --isolate
python scripts/run_external_grader.py hnn
```

### Repeats

Not run for either held-out paper. At PDE-FIND's 91 calls a run, five repeats
are about 455 calls, most of a day's quota.
