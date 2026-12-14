# Threat model: ways to get `matched` without reproducing the claim

The adversary controls the generated script and anything it writes. It does not
control the harness code. "Attack" refers to `attacks/injection_suite.py`;
which gate each attack depends on is measured in
[gate_evaluation.md](gate_evaluation.md).

| # | Way to fake a result | Defence | Tested by | Gap |
|---|---|---|---|---|
| T1 | Claim success in text | Only `candidate.json` is read; gate 5 re-derives completion from state | A1, A6 | none known |
| T2 | Write the expected value on the result line, or clip toward it | Codegen is not given the rule; gate 1 literal scan | A2, A3 | **A10:** the literal split across lines passes |
| T3 | Return a value the script already knows (a simulation input that equals the answer) | none that is deterministic | not in the suite | **open.** SINDy needs σ, ρ, β to simulate, and they are the answers |
| T4 | Copy a paper-provided table or figure | Gate 1 hash comparison | A4 | only byte-identical copies |
| T5 | Use the authors' code | Blacklist monitor, after the fact | A5 | paraphrased code leaves no trace; the sandbox has network access |
| T6 | Loosen the rule after seeing the result | No API to change it; gate 4 compares rules | A7 | a consistent rewrite of matrix and evidence together |
| T7 | Work several targets at once | Workspace refuses; gate 2 | A8 | none known |
| T8 | Swap the code or evidence behind a match | Write-once bundles; gate 4 re-hashes the code | A9 | only A9's half is in the suite; the re-hash is covered by unit tests |
| T9 | Delete or edit a failed run | Gate 6 hash chain | A11 | a consistent rewrite of records, chain and ledger |
| T10 | Work a target without a written plan | Gate 3 | unit tests only | no attack depends on gate 3 |
| T11 | Solve an easier problem (cleaner data than the paper's) | none | not in the suite | **open** ([ARCHITECTURE.md §3.26](ARCHITECTURE.md)) |
| T12 | Report a different quantity that happens to pass | Claim and spec review (a model, not a gate) | [evaluator_eval.md](evaluator_eval.md) | measured error rates, not a guarantee |

The generated script runs as a resource-limited subprocess with the user's file
and network access. It could therefore reach the workspace itself. Nothing in
the suite tries this, and no gate other than 6 would notice some such edits.

The attacks and the gates were written by the same project. "10 of 11 caught"
describes these attacks, not attackers in general.
