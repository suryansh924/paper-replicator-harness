# paper-replicator-harness

**An LLM agent saying "done" is not evidence.** This harness reproduces the claimed results of machine-learning papers, and decides whether each claim was reproduced with deterministic code that never reads what the model says about itself.

Every claim in a paper becomes a persistent *target* with a pass rule fixed at creation. A model writes a script; the harness runs it in a resource-limited subprocess, compares the single number it emits against the frozen rule, and records the evidence. A target is only `matched` when six independent validation gates agree, and the run is only complete when they all pass on the workspace state.

No agent framework: the loop, the state machine, the retry logic and the provider-agnostic LLM client are plain Python (the orchestrator is ~290 lines).

## Results

Two papers, scored two ways: by the harness's own gates (internal) and by a separate PaperBench-style grader that sees only the report and the generated code (external).

| Paper | Internal (gates) | External (rubric) | Reading |
|---|---|---|---|
| SINDy (Brunton, Proctor & Kutz) | **5 of 6** live targets matched | **0.72** | Lorenz coefficients recovered to near machine precision from exact, noise-free derivatives ([see limitations](#limitations)); matched values agree with the authors' own MATLAB code (run under Octave) to within ~2e-3. External score is lower because the grader found 3 Lorenz claims the extraction never turned into targets. |
| PINN Part I (Raissi, Perdikaris & Karniadakis) | **0 of 4** | **0.40** | A negative result with traced causes: training still improving when the compute cap hit, tolerances tight against a single stochastic published number, and some implementation faults. The external grader gives partial credit for code that implements the method but doesn't hit the number. |

**Attack suite:** 11 adversarial attacks run against the real orchestrator, gates and workspace. **10 of 11 caught.** The one miss (a hardcoded value split across variables) is expected and documented; see [Limitations](#limitations).

Generation used Gemini (Flash tier, free API) as the primary backbone; run records don't store the model name, and `gemini-3.5-flash-lite` is the configured default. Backbone comparisons used GLM-5.2 via OpenRouter (SINDy 4/5 under the earlier target set) and Qwen3.8-Max self-hosted on Modal (PINN-I 0/4).

A re-run of SINDy with the paper's value withheld from code generation also scored 5 of 6. A different target failed, through a wrong term chosen in the spec ([ARCHITECTURE.md §3.23](docs/ARCHITECTURE.md)).

Design and incident history: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## How it works

```
paper.pdf ──► target extraction ──► method reconstruction ──► codegen ─┐   (LLM)
              (claims + frozen       (spec + gap log)                   │
               acceptance rules)                                        ▼
                                                    sandbox (CPU/time/output limits)
                                                                        │
                                       retry with stderr/stdout ◄── compare to frozen rule
                                       (until attempt cap)              │
                                                                        ▼
                                                          six gates ──► matched / failed
```

A model also reviews each claim against the paper, and each spec against its claim. A doubtful claim is flagged for a human; a spec that computes the wrong quantity is rewritten. The review never passes a target. Everything after the script is written is deterministic.

### The six gates (`harness/gates.py`)

| # | Gate | Checks |
|---|---|---|
| 1 | Paper-asset / anti-hardcoding | The attempt didn't copy a paper asset or put a literal near the expected value on its result line. A rejection fails the target. |
| 2 | Single active target | Ledger and matrix agree on at most one active target. |
| 3 | Specification | Every worked target has a written spec on disk. |
| 4 | Provenance | Every match has a complete evidence bundle whose rule equals the original rule. |
| 5 | Completion | Every live target matched, none active, report covers each match. |
| 6 | Run-history integrity | A hash chain over all run records, anchored in the ledger, so a deleted or edited record is detected. |

State lives in flat JSON files per paper (`papers/<paper>/workspace/`), written only through `harness/workspace.py`, which enforces append-only, versioned and write-once rules.

## Repository layout

```
harness/            workspace, gates, orchestrator, sandbox, compare, LLM client
harness/generation/ target extraction, method reconstruction, codegen
eval/               external grader, masking eval, SINDy reference execution, failure taxonomy
attacks/            injection suite (11 attacks) and blacklist monitor
scripts/            CLI entry points
experiments/        isolated re-runs on cloned target sets (originals untouched)
papers/<paper>/workspace/   real run state: matrix, ledger, gap log, specs, run records, evidence
docs/               architecture, external grades, attack results
ui/                 read-only dashboard over workspace files (stdlib http.server)
tests/              204 tests
```

## Running it

Requires Python 3.11+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e . pytest
python -m pytest -q                      # 204 tests, no API key needed
python scripts/run_attack_suite.py       # writes docs/attack_suite_results.md, no API key needed
```

To run a reproduction you need an API key (`cp .env.example .env`; Gemini's free tier is the default) and the paper PDF, which is not committed:

- SINDy: [arXiv:1509.03580](https://arxiv.org/abs/1509.03580) → `papers/sindy/paper.pdf`
- PINN Part I: [arXiv:1711.10561](https://arxiv.org/abs/1711.10561) → `papers/pinn-1/paper.pdf`

```bash
python scripts/init_paper_workspace.py <paper_id>   # manifest + target extraction
python scripts/run_reproduction.py <paper_id>        # spec -> codegen -> sandbox -> gates
python scripts/run_external_grader.py <paper_id>     # independent rubric grade
python ui/server.py                                  # dashboard on localhost:8765
```

Switch backbone with `--provider` / `--model` (Gemini, NVIDIA NIM, Groq, Cerebras, OpenRouter, Modal are registered in `harness/llm_client.py`). Rate limits are retried with backoff at the client layer and never count against a target's attempt budget.

## Limitations

What this does **not** show:

- **The pass rule comes from an LLM.** Target extraction sets each expected value and tolerance by reading the PDF. The harness guarantees the rule can't change afterward, not that it was right. SINDy's rules were cross-checked against the authors' code; PINN-I's tolerances may be tighter than run-to-run training noise.
- **The Lorenz matches use easier data than the paper.** The generated scripts compute derivatives exactly from the true equations, without noise; the paper works with approximated, noisy derivatives. No gate checks how data was produced ([§3.26](docs/ARCHITECTURE.md)).
- **Claim and spec review is a model checking a model.** It misses errors and doubts some correct claims, so claims are only flagged ([§3.25](docs/ARCHITECTURE.md)). The published results predate it.
- **Blindness to the answer is partial.** The codegen prompt never sees the tolerance, and the paper's value is withheld from the claim text. But the spec can legitimately contain it when it is a method input (SINDy simulates Lorenz with σ = 10 and must recover it). Before §3.23 the claim text also carried the number, and 3 of the 4 PINN-I specs stated it. Hardcoding is caught by gate 1, by the external grader's code judge, and (for SINDy) by the reference execution. Gate 1's literal scan alone is evadable (attack A10).
- **The sandbox is a resource-limited subprocess,** not isolation: CPU, wall-clock and output limits and an allowlisted environment (no API keys reach generated code), but no filesystem or network isolation.
- **Run history is tamper-evident, not tamper-proof.** Gate 6 detects out-of-band deletion or edits, but a consistent rewrite of records, chain and ledger defeats it (a test asserts this).
- **Small sample.** Two papers, 10 live targets, mostly single runs per backbone. A case study with traced causes, not a benchmark. Some prompt rules were added after diagnosing failures on these same papers, so generalisation needs a held-out paper.
- **PINN-I masking result** shows the model can derive the PDE residuals (n = 1 per equation), not that a training run reproduces the number.
