# External grade vs. internal gate — sindy

## Headline

- Internal gate: NOT COMPLETE (5/6 targets matched)
  - reason: not all targets are matched yet: ['logistic-map-mu-x2-coefficient']
- External rubric score: 0.72

## Per-claim comparison

| rubric claim | internal | external | verdict |
| --- | --- | --- | --- |
| lorenz-dx-x | MATCHED | 1.00 | agree_pass |
| lorenz-dx-y | MATCHED | 1.00 | agree_pass |
| lorenz-dy-x | not targeted | 0.00 | coverage_gap |
| lorenz-dy-y | not targeted | 0.00 | coverage_gap |
| lorenz-dy-xz | MATCHED | 1.00 | agree_pass |
| lorenz-dz-xy | not targeted | 0.00 | coverage_gap |
| lorenz-dz-z | MATCHED | 1.00 | agree_pass |
| logistic-mu-x | MATCHED | 1.00 | agree_pass |
| logistic-mu-x2 | failed/superseded | 0.00 | agree_fail |

## Disagreements, with reasons

### lorenz-dy-x — coverage_gap
- claim: The report states a recovered value for the dy/dt coefficient of x is rho = 28, within .03% of the true value.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### lorenz-dy-y — coverage_gap
- claim: The report states a recovered value for the dy/dt coefficient of y is -1, within .03% of the true value.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### lorenz-dz-xy — coverage_gap
- claim: The report states a recovered value for the dz/dt coefficient of xy is 1, within .03% of the true value.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

## Full rubric tree

```
sindy-root: 0.72 (w=1) — weighted mean of 2 graded child node(s)
  lorenz: 0.74 (w=0.5) — weighted mean of 3 graded child node(s)
    lorenz-results: 0.57 (w=0.6) — weighted mean of 7 graded child node(s)
      lorenz-dx-x [result_match]: 1.00 (w=1) — report states -9.99976 for a paper value of -10; discrepancy 2.42e-05 against this rubric's rule (relative error <= 0.0003) — within tolerance
      lorenz-dx-y [result_match]: 1.00 (w=1) — report states 10 for a paper value of 10; discrepancy 3.55e-16 against this rubric's rule (relative error <= 0.0003) — within tolerance
      lorenz-dy-x [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      lorenz-dy-y [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      lorenz-dy-xz [result_match]: 1.00 (w=1) — report states -1 for a paper value of -1; discrepancy 7.22e-15 against this rubric's rule (relative error <= 0.0003) — within tolerance
      lorenz-dz-xy [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      lorenz-dz-z [result_match]: 1.00 (w=1) — report states -2.66667 for a paper value of -2.66667; discrepancy 1.67e-16 against this rubric's rule (relative error <= 0.0003) — within tolerance
    lorenz-execution [execution]: 1.00 (w=0.15) — re-executed the-coefficient-of-y-in-the-recovered-dx/attempt2_run.py: exit 0, emitted 10
    lorenz-implementation [code_development]: 1.00 (w=0.25) — LLM judge on the-coefficient-of-y-in-the-recovered-dx/attempt2_run.py: The code correctly implements the SINDy method on the Lorenz system by simulating trajectories, constructing a polynomial feature library, and applying sequential thresholded least squares (STLSQ) sparse regression to extract the coefficients.
  logistic: 0.70 (w=0.5) — weighted mean of 3 graded child node(s)
    logistic-results: 0.50 (w=0.6) — weighted mean of 2 graded child node(s)
      logistic-mu-x [result_match]: 1.00 (w=1) — report states 1 for a paper value of 1; discrepancy 1.58e-08 against this rubric's rule (relative error <= 0.001) — within tolerance
      logistic-mu-x2 [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    logistic-execution [execution]: 1.00 (w=0.15) — re-executed the-parameters-for-the-logistic-map-dyna/attempt3_run.py: exit 0, emitted 5.02142e-08
    logistic-implementation [code_development]: 1.00 (w=0.25) — LLM judge on the-parameters-for-the-logistic-map-dyna/attempt3_run.py: The code correctly implements SINDy for the parameterized logistic map by generating trajectories across multiple mu values, building a polynomial library in (x, mu), solving via sequentially thresholded least squares, and extracting the relevant coefficients.
```
