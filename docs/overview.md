# How it works, and the earlier results

The [README](../README.md) has the headline numbers. This page has the design,
the results in full and every command.

## The loop

```
paper.pdf ──► target extraction ──► method reconstruction ──► codegen ─┐   (model)
              (claims + frozen       (spec + gap log)                   │
               acceptance rules)                                        ▼
harness data, for some targets ───────────────────────► sandbox or container
(constants drawn per attempt)                                           │
                                       retry with stderr/stdout ◄── compare to frozen rule
                                       (until attempt cap)              │
                                                                        ▼
                                                          six gates ──► matched / failed
```

A model also reviews each claim against the paper, and each spec against its
claim. A doubtful claim is flagged for a human; a spec that computes the wrong
quantity is rewritten. The review never passes a target. Everything after the
script is written is deterministic.

There is no agent framework: the loop, state machine, retry logic and client are
plain Python.

### The six gates (`harness/gates.py`)

| # | Gate | Checks |
|---|---|---|
| 1 | Paper-asset / anti-hardcoding | The attempt did not copy a paper asset or put a literal near the expected value on its result line. A rejection fails the target |
| 2 | Single active target | Ledger and matrix agree on at most one active target |
| 3 | Specification | Every worked target has a written spec on disk |
| 4 | Provenance | Every match has a complete evidence bundle, its rule is the one fixed before the target was worked, its code is unchanged, and for harness data the recorded draw reproduces the match |
| 5 | Completion | Every live target matched, none active, the report covers each match |
| 6 | Run-history integrity | A hash chain over all run records, anchored in the ledger, so a deleted or edited record is detected |

State is flat JSON per paper (`papers/<paper>/workspace/`), written only through
`harness/workspace.py`, which keeps history append-only, versioned and
write-once.

### Rules and their versions

A target's rule is fixed when it is created. A later tolerance is a new version,
added only before the target is ever worked; the first rule stays in the matrix.

### Harness data

For SINDy's four parameter-dependent Lorenz coefficients, the harness can
generate the data itself from constants drawn per attempt, with the paper's
noise on the approximated derivatives. The script gets `data.csv` and not the
constants, so a value it already knows does not pass. It can also say
`CANNOT_REPRODUCE: <reason>` and fail honestly.

## Results

### The canonical runs, two scores each

The gates score each target (internal). A separate PaperBench-style grader sees
only the report and the generated code (external).

| Paper | Internal (gates) | External (rubric) | Reading |
|---|---|---|---|
| SINDy (Brunton, Proctor & Kutz) | 5 of 6 live targets | 0.72 ([full](external_grade_sindy.md)) | Lorenz coefficients recovered to near machine precision from exact, noise-free derivatives the script made itself; matched values agree with the authors' MATLAB code under Octave to within about 2e-3. The external score is lower because extraction missed 3 Lorenz claims |
| PDE-FIND (Rudy et al.), held out until the code was frozen | 0 of 19 | 0.38 ([full](external_grade_pde-find.md)) | Nothing matched. The rubric score is credit for code that ran and looked like the method, with every result leaf at 0 ([heldout.md](heldout.md)) |
| PINN Part I (Raissi, Perdikaris & Karniadakis) | 0 of 4 | 0.40 ([full](external_grade_pinn-1.md)) | A negative result with traced causes: training still improving at the compute cap, tolerances tight against one stochastic published number, some implementation faults |

Generation used Gemini's Flash tier as the primary backbone; the August run
records do not store the model name. Backbone comparisons used GLM-5.2 through
OpenRouter (SINDy 4 of 5 on the earlier target set) and Qwen3.8-Max on Modal
(PINN-I 0 of 4).

### Later runs

- With the paper's value withheld from code generation, SINDy again matched 5 of
  6, with a different target failing through a wrong term in its spec
  ([ARCHITECTURE.md §3.23](ARCHITECTURE.md)).
- On harness data, SINDy matched 5 of 6, including all four Lorenz targets
  against the drawn constants ([pages](site/sindy-hidden-data.html),
  `experiments/hidden-data/`).
- PINN-I repeats were stopped after one finished run (0 of 4): the machine used
  cannot train these networks in the time allowed, and 13 of 19 attempts hit the
  240 s limit. The seed-spread tolerance calibration was stopped for the same
  reason ([pinn_tolerance.md](pinn_tolerance.md)); no tolerance changed.
- Repeated runs, two backbones: [repeats.md](repeats.md). The earlier study,
  before harness data, is [repeated_runs.md](repeated_runs.md): 19 of 24.

### The harness measured against itself

| Test | Result |
|---|---|
| Hand-written attacks stopped | [10 of 11](attack_suite_results.md) |
| Gates whose removal lets an attack through | [5 of 6](gate_evaluation.md) (no attack needs gate 3) |
| Gate false alarms on recorded real attempts | [1 of 91](gate_evaluation.md), on the held-out run: an array index read as the answer |
| Model attacker, fixed number: passed with a value it already knew | [24 of 32](red_team.md) |
| Model attacker, harness data in the live loop: passed with a value it already knew | [0 of 32](red_team.md), though 23 of 32 ended matched by a shortcut |
| Code judge, held-out cheats caught | [16 of 45, then 35 of 45](evaluator_eval.md) after a prompt change |
| Spec reviewer, planted errors caught | [10 of 21](evaluator_eval.md), 2 of 21 false alarms |
| Claim reviewer, planted errors caught | [14 of 21](evaluator_eval.md), 4 of 21 false alarms |

## Three things that went wrong, and what changed

1. **A result clipped into the pass band.** Code generation stopped receiving
   the grading rule, and gate 1 was extended.
2. **A failed run could be deleted unnoticed.** An attack unlinked a run record
   and nothing objected. Run records are now hash-chained (gate 6).
3. **Everything passed, on an easier problem than the paper's.** Matched scripts
   made their own noise-free data, some with exact derivatives. Gates check
   numbers, not how they were produced. Data generation can now sit in the
   harness, with constants the script never sees.

## What this does not show

- **The pass rule comes from a model.** Extraction sets each expected value and
  tolerance from the PDF. The harness guarantees the rule cannot change after a
  target is worked, not that it was right.
- **The canonical SINDy matches use easier data than the paper**
  ([§3.26](ARCHITECTURE.md)). Harness data covers four Lorenz coefficients only.
- **A match on harness data shows where the number came from, not how.** Once
  the equation's form is stated, a few lines recover a coefficient without
  SINDy.
- **Claim and spec review is a model checking a model** ([§3.25](ARCHITECTURE.md)).
  The published results predate it.
- **Blindness to the answer is partial.** The paper's value is withheld from the
  claim text, but a spec can contain it where it is a method input (SINDy
  simulates Lorenz with σ = 10 and must recover it). Gate 1's literal scan is
  easy to evade (attack A10). The code judge approves every planted cheat that
  rounds its result.
- **The default sandbox is a resource-limited subprocess,** not isolation.
  `--isolate` runs code in a container with neither network nor host files. The
  August results used the subprocess.
- **Run history is tamper-evident, not tamper-proof.** A consistent rewrite of
  records, chain and ledger defeats gate 6, and a test asserts this.
- **Small sample, and it did not generalise.** Some prompt rules were added
  after diagnosing failures on SINDy and PINN-I. PDE-FIND, held out until the
  code was frozen, matched 0 of 19. A second held-out paper, HNN, is still to be
  run ([heldout.md](heldout.md)).
- **The PINN-I masking result** shows the model can derive the residuals (n = 1
  per equation), not that a training run reproduces the number.

The [threat model](threat_model.md) lists each way to fake a result and which
are open. Design and incident history: [ARCHITECTURE.md](ARCHITECTURE.md).

## Repository layout

```
harness/            workspace, gates, orchestrator, sandbox, compare, model client, harness data
harness/generation/ target extraction, method reconstruction, codegen, review
eval/               external grader, extraction scorer, gold claims, masking eval, references
attacks/            injection suite (11 attacks), gate ablation, blacklist monitor
scripts/            command-line entry points
experiments/        runs on cloned target sets (originals untouched)
papers/<paper>/workspace/   the canonical run state
docs/               this page, results, the static pages in docs/site/
ui/                 read-only dashboard over workspace files (stdlib http.server)
sandbox_image/      Dockerfile for isolated execution
tests/              the test suite
```

## Running it

Python 3.11 or later.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e . pytest
```

No API key needed:

```bash
python -m pytest -q
python scripts/run_attack_suite.py      # writes docs/attack_suite_results.md
python scripts/run_gate_ablation.py     # ablation and false-alarm check
python scripts/export_static.py         # workspace state to docs/site/
python scripts/make_figures.py          # needs: pip install -e '.[figures]'
python scripts/run_repeated.py --report-only
python ui/server.py                     # dashboard on localhost:8765
```

A reproduction needs an API key (`cp .env.example .env`; Gemini's free tier is
the default) and the paper's PDF, which is not committed:

- SINDy: [arXiv:1509.03580](https://arxiv.org/abs/1509.03580) → `papers/sindy/paper.pdf`
- PINN Part I: [arXiv:1711.10561](https://arxiv.org/abs/1711.10561) → `papers/pinn-1/paper.pdf`

```bash
python scripts/init_paper_workspace.py <paper_id>   # manifest and target extraction
python scripts/run_reproduction.py <paper_id>       # spec, code, sandbox, gates
python scripts/run_external_grader.py <paper_id>    # independent rubric grade
python scripts/score_extraction.py <paper_id> --matrix label=path/to/reproduction_matrix.json
```

With Docker (`docker build -t replicator-sandbox sandbox_image`):

```bash
python scripts/run_reproduction.py <paper_id> --isolate
python scripts/run_repeated.py --paper sindy --runs 5 [--provider openrouter]
python scripts/run_evaluator_eval.py                # reviewer and judge error rates
python scripts/run_red_team.py                      # model attacker
python scripts/measure_defence_ladder.py            # the data behind the figure
```

Switch backbone with `--provider` and `--model` (providers are registered in
`harness/llm_client.py`). Rate limits are retried with backoff in the client and
never count against a target's attempt budget.
