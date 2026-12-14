# The held-out paper

Written 2026-12-14, before the paper was added to the repository and before
anything was run on it. Results are added below the line at the end; nothing
above it changes.

## The paper

**Rudy, Brunton, Proctor, Kutz, "Data-driven discovery of partial differential
equations", arXiv 1609.06401 (PDE-FIND).** Its id here is `pde-find`.

It reports many numbers (recovered coefficients and their errors, across
several equations) and the generated code has to simulate its own data, so it
exercises extraction, specification and execution on claims the harness has not
seen.

**Its weakness as a held-out test:** it is by two of SINDy's authors and uses
the same family of method, sparse regression over a library of candidate terms.
The harness was developed on SINDy. A good result here says less than one on an
unrelated paper would. Hamiltonian Neural Networks (arXiv 1906.01563) is the
farther alternative; choosing it instead is only honest if it is done before
either paper's PDF is added.

## What is frozen

Everything at the git tag `heldout-freeze`: the prompts in
`harness/generation/`, the gates, the comparison, the orchestrator loop, the
sandbox image, the run profile (240 s per attempt, set now) and the default
model (`gemini-3.5-flash-lite`). No prompt or gate changes after the tag. A
crash that has to be fixed is recorded below as a deviation, with its commit.

`git diff heldout-freeze -- harness sandbox_image` should stay empty.

The tag was moved once, on 2026-12-14, before the PDF was added and before any
run on this paper: the model client got a 300 s request timeout after hung
requests stalled two SINDy repeats.

## What is written after the freeze, and how

- The PDF, at `papers/pde-find/paper.pdf`.
- The gold claim list (`eval/gold_claims/pde-find.json`) and the grading rubric
  (`eval/external_grader/rubrics/pde-find.json`), both from the PDF alone,
  **before the first run**, so neither can be shaped by what the pipeline did.

## Commands

```bash
python scripts/init_paper_workspace.py pde-find        # extraction
python scripts/run_reproduction.py pde-find --isolate  # the canonical run
python scripts/run_external_grader.py pde-find         # grades that run
python scripts/run_repeated.py --paper pde-find --runs 5
python scripts/score_extraction.py --matrix heldout=papers/pde-find/workspace/reproduction_matrix.json
```

## What this paper cannot measure

No harness data is defined for it (that would be a gate-side change after
seeing the paper), so its matches are against the paper's own printed numbers,
which the generator could in principle know from training. The cheat pass rate
for this paper is **not measured**.

---

## Results

None yet.
