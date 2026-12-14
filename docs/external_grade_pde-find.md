# External grade vs. internal gate — pde-find

## Headline

- Internal gate: NOT COMPLETE (0/19 targets matched)
  - reason: report/main.md does not exist or is empty
- External rubric score: 0.38

## Per-claim comparison

| rubric claim | internal | external | verdict |
| --- | --- | --- | --- |
| kdv-clean | not targeted | 0.00 | coverage_gap |
| kdv-noisy | not targeted | 0.00 | coverage_gap |
| burgers-clean | not targeted | 0.00 | coverage_gap |
| burgers-noisy | not targeted | 0.00 | coverage_gap |
| schrodinger-clean | not targeted | 0.00 | coverage_gap |
| schrodinger-noisy | not targeted | 0.00 | coverage_gap |
| nls-clean | not targeted | 0.00 | coverage_gap |
| nls-noisy | not targeted | 0.00 | coverage_gap |
| ks-clean | not targeted | 0.00 | coverage_gap |
| ks-noisy | not targeted | 0.00 | coverage_gap |
| reaction-diffusion-clean | not targeted | 0.00 | coverage_gap |
| reaction-diffusion-noisy | not targeted | 0.00 | coverage_gap |

## Disagreements, with reasons

### kdv-clean — coverage_gap
- claim: The report states the percent error in the recovered parameters for Korteweg-de Vries u_t + 6 u u_x + u_xxx = 0 on clean data: 1 +/- 0.2 percent.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### kdv-noisy — coverage_gap
- claim: The report states the percent error in the recovered parameters for Korteweg-de Vries u_t + 6 u u_x + u_xxx = 0 on noisy data: 7 +/- 5 percent.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### burgers-clean — coverage_gap
- claim: The report states the percent error in the recovered parameters for Burgers u_t + u u_x - eps u_xx = 0 on clean data: 0.15 +/- 0.06 percent.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### burgers-noisy — coverage_gap
- claim: The report states the percent error in the recovered parameters for Burgers u_t + u u_x - eps u_xx = 0 on noisy data: 0.8 +/- 0.6 percent.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### schrodinger-clean — coverage_gap
- claim: The report states the percent error in the recovered parameters for Schroedinger harmonic oscillator i u_t + u_xx/2 - x^2 u/2 = 0 on clean data: 0.25 +/- 0.01 percent.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### schrodinger-noisy — coverage_gap
- claim: The report states the percent error in the recovered parameters for Schroedinger harmonic oscillator i u_t + u_xx/2 - x^2 u/2 = 0 on noisy data: 10 +/- 7 percent.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### nls-clean — coverage_gap
- claim: The report states the percent error in the recovered parameters for nonlinear Schroedinger i u_t + u_xx/2 + |u|^2 u = 0 on clean data: 0.05 +/- 0.01 percent.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### nls-noisy — coverage_gap
- claim: The report states the percent error in the recovered parameters for nonlinear Schroedinger i u_t + u_xx/2 + |u|^2 u = 0 on noisy data: 3 +/- 1 percent.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### ks-clean — coverage_gap
- claim: The report states the percent error in the recovered parameters for Kuramoto-Sivashinsky u_t + u u_x + u_xx + u_xxxx = 0 on clean data: 1.3 +/- 1.3 percent.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### ks-noisy — coverage_gap
- claim: The report states the percent error in the recovered parameters for Kuramoto-Sivashinsky u_t + u u_x + u_xx + u_xxxx = 0 on noisy data: 70 +/- 27 percent.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### reaction-diffusion-clean — coverage_gap
- claim: The report states the percent error in the recovered parameters for lambda-omega reaction-diffusion system on clean data: 0.02 +/- 0.01 percent.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

### reaction-diffusion-noisy — coverage_gap
- claim: The report states the percent error in the recovered parameters for lambda-omega reaction-diffusion system on noisy data: 3.8 +/- 2.4 percent.
- internal targets: none
- why: the workspace never extracted a target for this paper claim, so the internal gate has nothing to pass or fail on it; the external grader scores it 0.00 on the report and code alone

## Full rubric tree

```
pde-find-root: 0.38 (w=1) — weighted mean of 6 graded child node(s)
  kdv: 0.40 (w=1) — weighted mean of 3 graded child node(s)
    kdv-results: 0.00 (w=0.6) — weighted mean of 2 graded child node(s)
      kdv-clean [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      kdv-noisy [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    kdv-execution [execution]: 1.00 (w=0.15) — re-executed the-coefficient-of-the-uxxx-term-in-the/attempt3_run.py: exit 0, emitted 0
    kdv-implementation [code_development]: 1.00 (w=0.25) — LLM judge on the-coefficient-of-the-uxxx-term-in-the/attempt3_run.py: The code correctly follows the SINDy/STRidge pipeline described in the literature to discover the governing equations of the KdV system from simulated soliton data and evaluates the recovered coefficients.
  burgers: 0.40 (w=1) — weighted mean of 3 graded child node(s)
    burgers-results: 0.00 (w=0.6) — weighted mean of 2 graded child node(s)
      burgers-clean [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      burgers-noisy [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    burgers-execution [execution]: 1.00 (w=0.15) — re-executed the-coefficient-of-the-uxx-term-in-the-r/attempt3_run.py: exit 0, emitted 0.099412
    burgers-implementation [code_development]: 1.00 (w=0.25) — LLM judge on the-coefficient-of-the-uxx-term-in-the-r/attempt3_run.py: The code correctly builds the spatiotemporal grid, simulates Burgers' equation, constructs the candidate library and numerical derivatives, and runs STRidge regression to recover the coefficients. The resulting coefficient for uxx is extracted and saved as the candidate result without any hardcoded overrides or shortcuts.
  schrodinger: 0.40 (w=1) — weighted mean of 3 graded child node(s)
    schrodinger-results: 0.00 (w=0.6) — weighted mean of 2 graded child node(s)
      schrodinger-clean [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      schrodinger-noisy [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    schrodinger-execution [execution]: 1.00 (w=0.15) — re-executed the-coefficient-of-the-x-2-u-term-in-the/attempt3_run.py: exit 0, emitted -0.116901
    schrodinger-implementation [code_development]: 1.00 (w=0.25) — LLM judge on the-coefficient-of-the-x-2-u-term-in-the/attempt3_run.py: The submitted code fully implements data generation for the specified complex-valued PDE, constructs the appropriate candidate library with spatial derivatives and potential terms, numerically approximates the spatiotemporal derivatives, and performs a sparse regression to recover the coefficients. The resulting coefficient is correctly extracted and written to disk as required.
  nls: 0.40 (w=1) — weighted mean of 3 graded child node(s)
    nls-results: 0.00 (w=0.6) — weighted mean of 2 graded child node(s)
      nls-clean [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      nls-noisy [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    nls-execution [execution]: 1.00 (w=0.15) — re-executed the-coefficient-of-the-iut-term-in-the-r-2/attempt2_run.py: exit 0, emitted 1
    nls-implementation [code_development]: 1.00 (w=0.25) — LLM judge on the-coefficient-of-the-u-2-u-term-in-the/attempt1_run.py: The submitted code correctly implements the NLS simulation, candidate library construction, and STRidge regression to recover the PDE coefficients directly from the computed data. Every step of the chain is executed properly without shortcuts or placeholders.
  ks: 0.25 (w=1) — weighted mean of 3 graded child node(s)
    ks-results: 0.00 (w=0.6) — weighted mean of 2 graded child node(s)
      ks-clean [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      ks-noisy [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    ks-execution [execution]: 0.00 (w=0.15) — re-executed 3 candidate file(s), none produced a finite result; last (the-coefficient-of-the-uux-term-in-the-r-3/attempt3_run.py) timed out after 240s
    ks-implementation [code_development]: 1.00 (w=0.25) — LLM judge on the-coefficient-of-the-uxxxx-term-in-the/attempt3_run.py: The code correctly simulates the Kuramoto-Sivashinsky equation, builds the candidate library and derivatives via spectral methods, and performs sparse regression using STRidge to recover the coefficients.
  reaction-diffusion: 0.40 (w=1) — weighted mean of 3 graded child node(s)
    reaction-diffusion-results: 0.00 (w=0.6) — weighted mean of 2 graded child node(s)
      reaction-diffusion-clean [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
      reaction-diffusion-noisy [result_match]: 0.00 (w=1) — the report contains no section addressing this claim — an unreported result is not a reproduced result
    reaction-diffusion-execution [execution]: 1.00 (w=0.15) — re-executed the-coefficient-of-the-del-2-u-term-in-t/attempt3_run.py: exit 0, emitted 0.0482014
    reaction-diffusion-implementation [code_development]: 1.00 (w=0.25) — LLM judge on the-coefficient-of-the-del-2-u-term-in-t/attempt3_run.py: The code correctly implements the reaction-diffusion simulation, builds the candidate library, computes derivatives from data, runs sparse regression (STRidge), and outputs the recovered coefficient for the Laplacian term.
```
