## Equations / algorithm

**System (for context; not used as input):**
The Lorenz system:
\[
\dot{x} = \sigma(y - x), \quad
\dot{y} = x(\rho - z) - y, \quad
\dot{z} = xy - \beta z.
\]
True parameters: \(\sigma=10\), \(\rho=28\), \(\beta=8/3\). Initial condition: \((x_0,y_0,z_0)=(-8,7,27)\).

**Library construction:**
Given state matrix \(X \in \mathbb{R}^{m \times 3}\) with columns \(x, y, z\), build the library matrix \(\Theta(X) \in \mathbb{R}^{m \times p}\) containing all monomials in \(x, y, z\) up to total degree 5 (i.e., \(x^i y^j z^k\) with \(i+j+k \le 5\), including the constant term \(i=j=k=0\)). Order of columns is arbitrary but must be fixed and used consistently.

**Column normalization:**
Scale each column \(\theta_j\) of \(\Theta(X)\) to unit \(\ell_2\) norm: \(\tilde{\theta}_j = \theta_j / \|\theta_j\|_2\). Store the norms \(n_j = \|\theta_j\|_2\) to rescale coefficients later.

**Sparse regression (per row of \(\dot{X}\)):**
For each \(k \in \{1,2,3\}\) (corresponding to \(\dot{x}, \dot{y}, \dot{z}\)), solve
\[
\min_{\xi_k} \frac{1}{2} \| \dot{X}_{:,k} - \tilde{\Theta} \xi_k \|_2^2 + \lambda \|\xi_k\|_1
\]
using the LASSO (ℓ1-regularized least squares). The regularization parameter \(\lambda\) is a hyperparameter (see Gaps).

**Coefficient rescaling:**
The solution \(\hat{\xi}_k\) corresponds to the normalized library. The physical coefficients are \(\Xi_{:,k} = \hat{\xi}_k ./ n\) (element-wise division by the column norms \(n_j\)).

**Target quantity:**
The coefficient of the library term \(z\) (i.e., the monomial with \(i=0,j=0,k=1\)) in the third row of \(\Xi\) (the \(\dot{z}\) equation). Denote this scalar \(c_z\). This is the `candidate_result`.

## Build order

1. **Load data** — Read `data.csv` (header: `t,x,y,z,dx,dy,dz`). Extract \(X = [x, y, z] \in \mathbb{R}^{m \times 3}\) and \(\dot{X} = [dx, dy, dz] \in \mathbb{R}^{m \times 3}\).
2. **Construct polynomial library** — Generate all exponent triples \((i,j,k)\) with \(i,j,k \ge 0\) and \(i+j+k \le 5\). For each triple, compute column \(x^i \odot y^j \odot z^k\) (element-wise powers and product). Stack as columns of \(\Theta \in \mathbb{R}^{m \times p}\). Record the column index `idx_z` where \((i,j,k)=(0,0,1)\).
3. **Normalize library columns** — Compute \(n_j = \|\Theta_{:,j}\|_2\) for each \(j\). Form \(\tilde{\Theta}_{:,j} = \Theta_{:,j} / n_j\).
4. **Solve LASSO for each equation** — For \(k = 1,2,3\):
   - Solve \(\min_{\xi} \frac{1}{2} \| \dot{X}_{:,k} - \tilde{\Theta} \xi \|_2^2 + \lambda \|\xi\|_1\) to obtain \(\hat{\xi}_k\).
   - Rescale: \(\Xi_{:,k} = \hat{\xi}_k ./ n\).
5. **Extract target coefficient** — Read \(c_z = \Xi_{\text{idx}_z, 3}\) (third column, row corresponding to the \(z\) monomial).
6. **Output** — Write `candidate_result = c_z` (a single scalar).

## Assumptions

- The paper states "polynomials up to fifth order" but does not list the exact monomial set or column ordering. We assume the full set of all monomials \(x^i y^j z^k\) with total degree \(\le 5\) (including constant term). This is standard for SINDy polynomial libraries.
- The paper mentions LASSO and "sequential thresholded least-squares" (Code 1 in SI Appendix) but does not specify which was used for the Lorenz example, nor the regularization parameter \(\lambda\). We assume LASSO with a \(\lambda\) chosen by the implementation (see gap).
- The paper says "normalize the columns of \(\Theta(X)\)" without specifying the norm. We assume unit \(\ell_2\) normalization, which is standard in sparse regression to equalize penalty across features.
- The paper reports coefficients accurate to 0.03% but does not state the noise level, integration time, sample count, or random seed used to generate the data. The harness supplies `data.csv` with derivatives already computed (numerical, noisy) from an unknown parameter draw; we treat the data as given.
- The target is the coefficient of \(z\) in the \(\dot{z}\) equation. The paper's true value is \(-\beta = -8/3\). The acceptance rule expects -2.6666666666666665 with tolerance.

---

## Gaps (for reference; each mirrors an Assumption above)

1. **Library composition and ordering** — Paper: "polynomials up to fifth order". Assumption: full monomial set \(i+j+k \le 5\). Test: vary max degree (4,5,6) and check stability of \(c_z\).
2. **Sparse regression method and \(\lambda\)** — Paper mentions LASSO and sequential thresholded least-squares but gives no \(\lambda\) or threshold. Assumption: use LASSO with \(\lambda\) selected via cross-validation or a fixed small value (e.g., 0.01). Test: sweep \(\lambda\) and verify \(c_z\) plateaus near -2.6667.
3. **Column normalization** — Paper: "normalize the columns". Assumption: unit \(\ell_2\) norm. Test: compare \(\ell_2\) vs max-norm vs no normalization; \(c_z\) should be invariant to column scaling if \(\lambda\) is scaled accordingly.
4. **Data generation parameters** — Paper gives \(\sigma,\rho,\beta\) and initial condition but not integration time, step size, noise level, or sample count. Harness supplies `data.csv` with random constants per run. Assumption: the supplied data are sufficient for SINDy to recover the correct term. Test: check that the \(z\) term is selected (non-zero coefficient) and that other spurious terms are zero/small.
5. **Derivative computation** — Paper uses total variation regularization for derivatives when only states are available, but `data.csv` already provides `dx,dy,dz`. Assumption: use the provided derivatives directly. Test: if state-only data were given, apply TV regularization (Chartrand 2011) and compare coefficients.

Each gap is defensible because the paper's reported 0.03% accuracy implies the method is robust to reasonable choices of these unspecified details, and the tolerance in the acceptance rule accommodates small variations.