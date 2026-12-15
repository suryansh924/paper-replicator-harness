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

**Canonical run (`gemini-3.5-flash-lite`).** Started on 2026-12-14 (stopped on the first target at the 500 req/day free-tier quota) and completed on 2026-12-15/16 in a container (resumed once after a transient `503 InternalServerError` at 21 of 36 targets; total ~90 min active time). The full grade is in [external_grade_hnn.md](external_grade_hnn.md).

| Measure | Result |
| --- | --- |
| Targets matched | **0 of 36** |
| External rubric score | 0.40 |
| Attempts | 99 (38 crashed, 61 exited 0; 5 rejected by Gate 1) |
| Resumed-half model usage (15 targets) | 71 calls; 453,198 prompt, 112,722 completion tokens |

**Why it scored 0.40 externally with 0 of 36 matched.** All 18 result leaves scored 0 (no target matched, and `report/main.md` is empty), while all 3 execution leaves and all 3 `code_development` leaves scored 1.00 — the code judge accepted the mass-spring, ideal-pendulum, and two-body implementations.

**Gate 1 false positives on unit scaling.** Five attempts on the three-body task were rejected by Gate 1 because the generated script scaled by `10 ** 2` on the `candidate_result = ...` line (for example, `candidate_result = float(mean_test_loss * (10 ** 2))`), and Gate 1's proximity check flagged the literals `10` and `2` against HNN's wide tolerances (`±40`, `±48`). The gate is frozen, so it is not changed here.

**One run on a different model, not the frozen one.** With the quota gone, one run
was made on Qwen3.8 on the owner's Modal endpoint, on 2026-12-15. It is labelled
as what it is: another backbone, and not comparable with the PDE-FIND number.

- It was cloned from the 36 live targets of the canonical extraction, so only
  the specs and the code differ.
- The endpoint takes text only, so the paper went in as text extracted from the
  PDF (superscripts flatten: "x10^3" reads "103"). The specs may be worse for it.
- Prompts, gates and the 240 s run profile are the frozen ones.
- Cost: 200 model calls, 1,967,727 prompt and 434,323 completion tokens, billed
  to the owner's Modal account. No price was recorded.
- The report's 260 min wall time is the script's own timer. The machine was idle
  for long stretches overnight (the run records show gaps of 6.9 h and 2.4 h), so
  calendar time was longer.

| Measure | Result |
| --- | --- |
| Targets matched | **2 of 36** |
| Failed after three attempts | 32 |
| Left pending: the spec check blocked the spec, so no code ran | 2 |
| External rubric score | 0.23 |

**What the two matches show.** Both are three-body targets and both tolerances
are wide.

| Target | Paper | Tolerance | Value found |
| --- | --- | --- | --- |
| Baseline test loss x 10^2 | 38 | +/- 40, so 0 to 78 passes | 0.12, which is 99.7% below the paper's 38 |
| Baseline energy MSE x 10^2 | 1100 | +/- 800 | 1421, which is 29% above |

The code behind the first is a real implementation: it generates three-body data,
trains 10 seeds of the baseline network and reports the mean test loss times 100.
But the same target gave 5446 and 147 on its first two attempts, and the third
passed only because the tolerance reaches down to zero. Read it as a loose
tolerance met, not as a reproduced loss. The `+/-` columns in the paper's tables
are spreads over seeds, not accuracy bars, which is how the claims were frozen.

**The spec check blocked two specs, and one block contradicts itself.** For the
pixel-pendulum baseline energy, the reviewer returned `spec_ok: false` with a
reason that ends "The spec is consistent with the claim." The harness acts on
the boolean, so that target never ran. The reviewer is frozen, so it is not
changed, and the two targets were not retried.

**The external score, 0.23, is credit for running code.** All 18 result leaves
scored 0, because the run's report is 745 characters and addresses none of them.
The score is the execution leaves (3 of 3 rerun and emitted a number) and one
code judge accepting the mass-spring implementation; the judge rejected the
pendulum and two-body implementations. The rubric covers three of the five
tasks, and the two matches are in the three-body task, so the grade cannot see
them. The full grade, with Qwen as the judge, is in
`experiments/repeats/hnn/Qwen-Qwen3.8-2.4T-A95B/run1/external_grade_hnn.md`.

**Failures by task.** Mass-spring and ideal pendulum ran and gave wrong values
(several look unscaled by the table's 10^3, and the ideal pendulum's losses
were about five times the paper's). Real pendulum needs data the paper does not
contain, and the pixel pendulum and the three-body appendix were attempted but
none passed except the two above. Nothing here was tuned: no prompt, gate or
tolerance changed after the freeze.

### Repeats

Not run for either held-out paper. At PDE-FIND's 91 calls a run, five repeats
are about 455 calls, most of a day's quota.
