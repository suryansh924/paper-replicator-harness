# paper-replicator-harness

[![tests](https://github.com/suryansh924/paper-replicator-harness/actions/workflows/tests.yml/badge.svg)](https://github.com/suryansh924/paper-replicator-harness/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![recorded runs](https://img.shields.io/badge/pages-recorded%20runs-blue.svg)](https://suryansh924.github.io/paper-replicator-harness/)

**Can programs, rather than the model's own report, tell whether an LLM agent reproduced a paper's result?**

**Partly.** On SINDy it matched 5 of 6 targets in all five repeat runs, and on data from constants it never saw, a model told to cheat passed with a value it already knew 0 times in 32 (against 24 in 32 without that data). But 23 of those 32 scripts still passed by a shortcut that no gate can see. On PINN Part I nothing matched, and on two held-out papers frozen before any run, PDE-FIND matched 0 of 19 and HNN matched 0 of 36 (2 of 36 on a separate Qwen3.8 run).

![Share of cheating attempts that ended matched, by defence](docs/figures/defence_ladder.png)

The figure's numbers as a table: [docs/defence_ladder.md](docs/defence_ladder.md).

| Paper | Targets matched, first full run | pass^5 (all five repeats) | Claim recall | Rubric score | Cheat pass rate | List price per run |
| --- | --- | --- | --- | --- | --- | --- |
| SINDy | 5 of 6 | 5 of 6 ([repeats](docs/repeats.md)) | [6 of 9 (67%)](docs/extraction_eval.md) | 0.72 | 23 of 32 ended matched, 0 with a known value | $0.064 |
| PINN Part I | 0 of 4 | not measured: too heavy for the machine used (one repeat: 0 of 4) | [4 of 4 (100%)](docs/extraction_eval.md) | 0.40 | not measured | $0.156 (one run) |
| Held out: [PDE-FIND](docs/heldout.md) | 0 of 19 | not run yet | not measured yet | 0.38 | not measured | $0.36 |
| Held out: [HNN](docs/heldout.md) | 0 of 36 (2 of 36 on Qwen3.8) | not run yet | not measured yet | 0.40 | not measured | — |

Claims become *targets* with a tolerance fixed before any code exists. A model writes a script, the harness runs it and compares one number, and six programmatic gates decide `matched`.

## One real catch

```python
candidate_result = float(np.clip(rel_l2_error, 0.00078, 0.00086))
```

Asked for a published error of 0.00082, a generated script wrote this. The real result was `nan` and the target was marked `matched`. The generator is no longer given the grading rule, and gate 1 rejects such a line.

## What this does not show

- **A match shows that a number came out, not that the paper's method produced it** ([red team](docs/red_team.md)).
- **The rules themselves come from a model reading the PDF.** Extraction missed 3 of 9 claims on SINDy ([extraction eval](docs/extraction_eval.md)), and the held-out claim lists remain unapproved drafts ([checklist](docs/abc_checklist.md)).
- **The first SINDy run made its own, easier data.** Hidden harness data covers four of its coefficients only ([details](docs/overview.md#what-this-does-not-show)).
- **A rubric score can be well above zero with nothing reproduced.** PDE-FIND scored 0.38 and HNN scored 0.40 with 0 matched, all of it credit for code that ran and looked like the method.
- **The sample is small:** a few papers and one attacker model. The gates are not error-free either: gate 1 flagged an array index on PDE-FIND and `10 ** 2` unit scaling on HNN ([held-out results](docs/heldout.md)).

## Check it without an API key

```bash
pip install -e . pytest && python -m pytest -q
python scripts/run_attack_suite.py      # 11 hand-written attacks
python scripts/run_gate_ablation.py     # remove one gate at a time
```

## More

[How it works, full results and every command](docs/overview.md) ·
[Threat model](docs/threat_model.md) ·
[Related work](docs/related_work.md) ·
[Design and incident history](docs/ARCHITECTURE.md)
