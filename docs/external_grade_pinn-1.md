# External grade vs. internal gate — pinn-1

## Headline

- Internal gate: NOT COMPLETE (0/4 targets matched)
  - reason: not all targets are matched yet: ['the-relative-l2-norm-prediction-error-fo', 'the-relative-l2-norm-prediction-error-fo-2', 'the-relative-l2-norm-final-prediction-er', 'the-relative-l2-norm-prediction-error-fo-3']
- External rubric score: 0.40

## Per-claim comparison

| rubric claim | internal | external | verdict |
| --- | --- | --- | --- |
| burgers-continuous | failed | 0.30 | external_more_generous |
| schrodinger | failed | 0.30 | external_more_generous |
| burgers-discrete | failed | 0.50 | external_more_generous |
| allen-cahn | failed | 0.50 | external_more_generous |

## Disagreements, with reasons

### burgers-continuous — external_more_generous
- claim: The continuous time model of Burgers' equation, trained with Nu = 100 boundary/initial points and Nf = 10,000 collocation points, attains a relative L2 prediction error of 6.7e-4.
- internal targets: ['the-relative-l2-norm-prediction-error-fo']
- why: internal gate recorded failed, but the external rubric scores this 0.30 — partial credit the binary gate discards

### schrodinger — external_more_generous
- claim: The continuous time model of the nonlinear Schrodinger equation, trained with N0 = 50 initial points, Nb = 50 boundary points and Nf = 20,000 collocation points, attains a relative L2 prediction error of 1.97e-3.
- internal targets: ['the-relative-l2-norm-prediction-error-fo-2']
- why: internal gate recorded failed, but the external rubric scores this 0.30 — partial credit the binary gate discards

### burgers-discrete — external_more_generous
- claim: The discrete time model of Burgers' equation, using Nn = 250 data points at time t = 0.1, q = 500 Runge-Kutta stages and a time step of 0.8, attains a relative L2 final prediction error of 8.2e-4.
- internal targets: ['the-relative-l2-norm-final-prediction-er']
- why: internal gate recorded failed, but the external rubric scores this 0.50 — partial credit the binary gate discards

### allen-cahn — external_more_generous
- claim: The discrete time model of the Allen-Cahn equation, using Nn = 200 data points, q = 100 Runge-Kutta stages and a time step of 0.8, attains a relative L2 prediction error of 6.99e-3.
- internal targets: ['the-relative-l2-norm-prediction-error-fo-3']
- why: internal gate recorded failed, but the external rubric scores this 0.50 — partial credit the binary gate discards

## Full rubric tree

```
pinn-1-root: 0.40 (w=1) — weighted mean of 4 graded child node(s)
  burgers-continuous: 0.30 (w=1) — weighted mean of 3 graded child node(s)
    burgers-continuous-result [result_match]: 0.00 (w=0.5) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    burgers-continuous-execution [execution]: 0.00 (w=0.2) — re-executed 1 candidate file(s), none produced a finite result; last (the-relative-l2-norm-prediction-error-fo/attempt5_run.py) exited 1
    burgers-continuous-implementation [code_development]: 1.00 (w=0.3) — LLM judge on the-relative-l2-norm-prediction-error-fo/attempt5_run.py: The code correctly implements a continuous-time physics-informed neural network for Burgers' equation, including a tanh neural network, automatic differentiation for the PDE residual, mean-squared error loss for data and collocation points, and gradient-based training with Adam and L-BFGS.
  schrodinger: 0.30 (w=1) — weighted mean of 3 graded child node(s)
    schrodinger-result [result_match]: 0.00 (w=0.5) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    schrodinger-execution [execution]: 0.00 (w=0.2) — re-executed 1 candidate file(s), none produced a finite result; last (the-relative-l2-norm-prediction-error-fo-2/attempt5_run.py) timed out after 300s
    schrodinger-implementation [code_development]: 1.00 (w=0.3) — LLM judge on the-relative-l2-norm-prediction-error-fo-2/attempt5_run.py: The code correctly implements a physics-informed neural network for the nonlinear Schrödinger equation with the specified initial and periodic boundary conditions, automatic differentiation for residuals, and relative L2 error evaluation against a reference solution. Minor adjustments in scaling and iterations are used for tractability without altering the core algorithmic structure.
  burgers-discrete: 0.50 (w=1) — weighted mean of 3 graded child node(s)
    burgers-discrete-result [result_match]: 0.00 (w=0.5) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    burgers-discrete-execution [execution]: 1.00 (w=0.2) — re-executed the-relative-l2-norm-final-prediction-er/attempt5_run.py: exit 0, emitted 0.988608
    burgers-discrete-implementation [code_development]: 1.00 (w=0.3) — LLM judge on the-relative-l2-norm-final-prediction-er/attempt5_run.py: The code correctly implements a discrete-time PINN for Burgers' equation using an implicit Runge-Kutta scheme with q stages, Butcher-tableau coefficients, PDE operator residuals, and computes the relative L2 error against a reference solution.
  allen-cahn: 0.50 (w=1) — weighted mean of 3 graded child node(s)
    allen-cahn-result [result_match]: 0.00 (w=0.5) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    allen-cahn-execution [execution]: 1.00 (w=0.2) — re-executed the-relative-l2-norm-prediction-error-fo-3/attempt5_run.py: exit 0, emitted 0.315802
    allen-cahn-implementation [code_development]: 1.00 (w=0.3) — LLM judge on the-relative-l2-norm-prediction-error-fo-3/attempt5_run.py: The code correctly implements a discrete-time PINN for the Allen-Cahn equation using an implicit Runge-Kutta scheme with Gauss-Legendre quadrature nodes, incorporating the appropriate neural network architecture, operator mapping, loss functions, and relative L2 error evaluation against a reference solution, with standard structural scaling for time management.
```
