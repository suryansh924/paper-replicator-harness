# External grade vs. internal gate — hnn

## Headline

- Internal gate: NOT COMPLETE (0/36 targets matched)
  - reason: report/main.md does not exist or is empty
- External rubric score: 0.40

## Per-claim comparison

| rubric claim | internal | external | verdict |
| --- | --- | --- | --- |
| mass-spring-train-baseline | failed | 0.00 | agree_fail |
| mass-spring-train-hnn | failed | 0.00 | agree_fail |
| mass-spring-test-baseline | failed | 0.00 | agree_fail |
| mass-spring-test-hnn | failed | 0.00 | agree_fail |
| mass-spring-energy-baseline | failed | 0.00 | agree_fail |
| mass-spring-energy-hnn | failed | 0.00 | agree_fail |
| pendulum-train-baseline | failed | 0.00 | agree_fail |
| pendulum-train-hnn | failed | 0.00 | agree_fail |
| pendulum-test-baseline | failed | 0.00 | agree_fail |
| pendulum-test-hnn | failed | 0.00 | agree_fail |
| pendulum-energy-baseline | failed | 0.00 | agree_fail |
| pendulum-energy-hnn | failed | 0.00 | agree_fail |
| two-body-train-baseline | failed | 0.00 | agree_fail |
| two-body-train-hnn | failed | 0.00 | agree_fail |
| two-body-test-baseline | failed | 0.00 | agree_fail |
| two-body-test-hnn | failed | 0.00 | agree_fail |
| two-body-energy-baseline | failed | 0.00 | agree_fail |
| two-body-energy-hnn | failed | 0.00 | agree_fail |

## Disagreements, with reasons

None — every rubric claim agreed with the internal gate.

## Full rubric tree

```
hnn-root: 0.40 (w=1) — weighted mean of 3 graded child node(s)
  mass-spring: 0.40 (w=1) — weighted mean of 3 graded child node(s)
    mass-spring-results: 0.00 (w=0.6) — weighted mean of 6 graded child node(s)
      mass-spring-train-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      mass-spring-train-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      mass-spring-test-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      mass-spring-test-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      mass-spring-energy-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      mass-spring-energy-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    mass-spring-execution [execution]: 1.00 (w=0.15) — re-executed the-hnn-train-loss-for-task-1-ideal-mass/attempt3_run.py: exit 0, emitted 4546.19
    mass-spring-implementation [code_development]: 1.00 (w=0.25) — LLM judge on the-hnn-train-loss-for-task-1-ideal-mass/attempt3_run.py: The submitted code implements the generation of mass-spring training data, constructs a Hamiltonian Neural Network (HNN) with the correct architecture and activation, trains it using Adam for 2000 gradient steps, and calculates the final L2 loss via automatic differentiation to write to disk.
  pendulum: 0.40 (w=1) — weighted mean of 3 graded child node(s)
    pendulum-results: 0.00 (w=0.6) — weighted mean of 6 graded child node(s)
      pendulum-train-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      pendulum-train-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      pendulum-test-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      pendulum-test-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      pendulum-energy-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      pendulum-energy-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    pendulum-execution [execution]: 1.00 (w=0.15) — re-executed the-hnn-test-loss-for-task-2-ideal-pendu/attempt3_run.py: exit 0, emitted 3041.17
    pendulum-implementation [code_development]: 1.00 (w=0.25) — LLM judge on the-hnn-test-loss-for-task-2-ideal-pendu/attempt3_run.py: The code correctly implements the Hamiltonian neural network for the ideal pendulum, trains it via full-batch gradient steps using Adam, and computes the test loss using the model's predicted derivatives from input gradients. All required stages are fully executed and trace directly to the saved candidate result.
  two-body: 0.40 (w=1) — weighted mean of 3 graded child node(s)
    two-body-results: 0.00 (w=0.6) — weighted mean of 6 graded child node(s)
      two-body-train-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      two-body-train-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      two-body-test-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      two-body-test-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      two-body-energy-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      two-body-energy-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    two-body-execution [execution]: 1.00 (w=0.15) — re-executed the-hnn-test-loss-for-task-4-two-body-mu/attempt3_run.py: exit 0, emitted 1.83361e+06
    two-body-implementation [code_development]: 1.00 (w=0.25) — LLM judge on the-hnn-train-loss-for-task-4-two-body-m/attempt3_run.py: The code correctly implements data generation, model architecture, training loop, and evaluation according to the specified requirements. The candidate result is derived directly from the computed L2 loss of the trained Hamiltonian neural network.
```
