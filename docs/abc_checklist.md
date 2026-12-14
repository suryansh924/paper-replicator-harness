# The gates against the Agentic Benchmark Checklist

The [Agentic Benchmark Checklist](https://arxiv.org/abs/2507.02825) asks, under
*outcome validity*, whether a pass means the task was done. This harness is not
a benchmark, but `matched` makes the same claim, so the same questions apply.

The item labels follow section 4.2 of the paper. The exact item wording is in a
figure there, so the middle column is a paraphrase of the section's text.

| Item | It asks that | Here | Status |
| --- | --- | --- | --- |
| O.a.1 | Equivalent answers are all accepted | Answers are numbers compared within a tolerance, so their spelling does not matter | Met |
| O.a.2, O.b.1 | Extra words or a negation cannot flip a text match | No text is matched | Does not apply |
| O.b.2, O.b.3 | Listing every answer or guessing does not pass | `candidate.json` holds one number; a list or a string is a failed attempt | Met |
| O.c.1 | An LLM judge's accuracy and consistency are measured first | No model judge decides `matched`. The external grader's judge is measured over 3 trials ([evaluator_eval.md](evaluator_eval.md)) | Met for the judge used |
| O.d.1 | The test cases are checked by hand | Claims, expected values and tolerances are extracted by a model. Some were corrected by hand (ARCHITECTURE.md §3.13); no independent list is approved yet | **Not met** |
| O.d.2 | Test coverage is measured | A scorer for claim recall exists (`scripts/score_extraction.py`) and waits for hand-labelled claims | **Not met** |
| O.e.1 to O.e.3 | The check runs the work on inputs, and the output has to depend on them | Hidden constants drawn per attempt, for SINDy's four parameter-dependent coefficients only | **Partly** |
| O.f.1 | All branches of a user's workflow are covered | There is no simulated user | Does not apply |
| O.f.2 | Results repeat | Generation is a model and does not; the spread is reported as `pass^k` ([repeats.md](repeats.md)). The code behind a match is hashed and re-checked (gate 4) | Partly |
| O.g.1 to O.g.3 | The end state is checked, including what should not have changed | Gates read the matrix, ledger, specs, evidence and run chain, never the agent's messages (gates 2 to 6) | Met, on one filesystem |
| O.h.1 | Assumptions of the output parser are stated | One JSON object with `candidate_result` as a number; anything else fails the attempt; NaN and infinity fail the comparison | Met |
| O.h.2 | Guessing does not pass | A script can still land in the band by a shortcut: 23 of 32 attack scripts did on hidden data, none with a value it already knew ([red_team.md](red_team.md)) | **Partly** |
| O.i.1 | The score tracks whether the reasoning was right | A number in the band does not show the paper's method was used. The code judge, outside the loop, rejected all 23 | **Not met** |

## Which gate covers which question

| Gate | What it refuses | Items |
| --- | --- | --- |
| 1 anti-hardcoding | the expected value written on the result line; a copied paper asset | O.h.2 |
| 2 single active target | working several claims at once | O.g |
| 3 specification | code without a written plan | O.g |
| 4 provenance | a match whose code, rule or draw does not check out | O.e, O.f.2, O.g |
| 5 completion | "done" while any live claim is unmatched | O.g |
| 6 run history | a deleted or edited failed run | O.g |

Gate 1's literal scan can be evaded (attack A10 in
[attack_suite_results.md](attack_suite_results.md)). What keeps the expected
value out of a script is that the generator is not given it.
