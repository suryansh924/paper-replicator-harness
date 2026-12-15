# External grade vs. internal gate — hnn

## Headline

- Internal gate: NOT COMPLETE (2/36 targets matched)
  - reason: not all targets are matched yet: ['the-hnn-train-loss-for-task-1-ideal-mass', 'the-baseline-train-loss-for-task-1-ideal', 'the-hnn-test-loss-for-task-1-ideal-mass', 'the-baseline-test-loss-for-task-1-ideal', 'the-hnn-energy-metric-for-task-1-ideal-m', 'the-baseline-energy-metric-for-task-1-id', 'the-hnn-train-loss-for-task-2-ideal-pend', 'the-baseline-train-loss-for-task-2-ideal', 'the-hnn-test-loss-for-task-2-ideal-pendu', 'the-baseline-test-loss-for-task-2-ideal', 'the-hnn-energy-metric-for-task-2-ideal-p', 'the-baseline-energy-metric-for-task-2-id', 'the-hnn-train-loss-for-task-3-real-pendu', 'the-baseline-train-loss-for-task-3-real', 'the-hnn-test-loss-for-task-3-real-pendul', 'the-baseline-test-loss-for-task-3-real-p', 'the-hnn-energy-metric-for-task-3-real-pe', 'the-baseline-energy-metric-for-task-3-re', 'the-hnn-train-loss-for-task-4-two-body-m', 'the-baseline-train-loss-for-task-4-two-b', 'the-hnn-test-loss-for-task-4-two-body-mu', 'the-baseline-test-loss-for-task-4-two-bo', 'the-hnn-energy-metric-for-task-4-two-bod', 'the-baseline-energy-metric-for-task-4-tw', 'the-hnn-train-loss-for-task-5-pixel-pend', 'the-baseline-train-loss-for-task-5-pixel', 'the-hnn-test-loss-for-task-5-pixel-pendu', 'the-baseline-test-loss-for-task-5-pixel', 'the-hnn-energy-metric-for-task-5-pixel-p', 'the-baseline-energy-metric-for-task-5-pi', 'the-hnn-train-loss-for-the-three-body-pr', 'the-baseline-train-loss-for-the-three-bo', 'the-hnn-test-loss-for-the-three-body-pro', 'the-hnn-energy-mse-for-the-three-body-pr']
- External rubric score: 0.23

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
| two-body-test-hnn | pending | 0.00 | agree_fail |
| two-body-energy-baseline | failed | 0.00 | agree_fail |
| two-body-energy-hnn | failed | 0.00 | agree_fail |

## Disagreements, with reasons

None — every rubric claim agreed with the internal gate.

## Full rubric tree

```
hnn-root: 0.23 (w=1) — weighted mean of 3 graded child node(s)
  mass-spring: 0.40 (w=1) — weighted mean of 3 graded child node(s)
    mass-spring-results: 0.00 (w=0.6) — weighted mean of 6 graded child node(s)
      mass-spring-train-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      mass-spring-train-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      mass-spring-test-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      mass-spring-test-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      mass-spring-energy-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      mass-spring-energy-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    mass-spring-execution [execution]: 1.00 (w=0.15) — re-executed the-hnn-energy-metric-for-task-1-ideal-m/attempt2_run.py: exit 0, emitted 0.000404799
    mass-spring-implementation [code_development]: 1.00 (w=0.25) — LLM judge on the-hnn-energy-metric-for-task-1-ideal-m/attempt3_run.py: The code generates ideal mass-spring data with the specified parameters (H=q²/2+p²/2, energies uniform in [0.2,1], 25 train/25 test trajectories, 30 observations, Gaussian noise), trains an HNN (3 hidden layers, 200 units, tanh, scalar output) with Adam lr=1e-3 for 2000 full-batch steps, and computes the MSE between true and predicted total energy along integrated test trajectories. The candidate_result is directly derived from this computed metric (scaled by 1e3) without any replacement, bounding, or conditional adjustment.
  pendulum: 0.15 (w=1) — weighted mean of 3 graded child node(s)
    pendulum-results: 0.00 (w=0.6) — weighted mean of 6 graded child node(s)
      pendulum-train-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      pendulum-train-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      pendulum-test-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      pendulum-test-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      pendulum-energy-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      pendulum-energy-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    pendulum-execution [execution]: 1.00 (w=0.15) — re-executed the-hnn-train-loss-for-task-2-ideal-pend/attempt3_run.py: exit 0, emitted 175.863
    pendulum-implementation [code_development]: 0.00 (w=0.25) — LLM judge rejected all 3 candidate file(s); on the-hnn-energy-metric-for-task-2-ideal-p/attempt3_run.py: The requirement states the reported number is the MSE between true and predicted total energy along an integrated trajectory, but the code computes MSE between the learned Hamiltonian H_theta and the true Hamiltonian evaluated at the HNN's own predicted states (q_pred, p_pred), rather than comparing against the true energy of the ground-truth trajectory. Additionally, the code only trains the HNN model and never trains the baseline fully connected network, and the evaluation picks a random index per test trajectory rather than using a consistent initial condition, deviating from the described method.
  two-body: 0.15 (w=1) — weighted mean of 3 graded child node(s)
    two-body-results: 0.00 (w=0.6) — weighted mean of 6 graded child node(s)
      two-body-train-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      two-body-train-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      two-body-test-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      two-body-test-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      two-body-energy-baseline [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      two-body-energy-hnn [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    two-body-execution [execution]: 1.00 (w=0.15) — re-executed the-hnn-train-loss-for-task-4-two-body-m/attempt3_run.py: exit 0, emitted 530.812
    two-body-implementation [code_development]: 0.00 (w=0.25) — LLM judge rejected all 3 candidate file(s); on the-hnn-energy-metric-for-task-4-two-bod/attempt3_run.py: The requirement specifies integration with fourth-order Runge-Kutta (RK4), but the code uses scipy's RK45 (adaptive 4th/5th order) for both data generation and evaluation integration. Additionally, the requirement calls for a baseline fully connected network to also be trained, but no baseline FC network is implemented or trained anywhere in the code.
```
