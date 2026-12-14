## Equations / algorithm
The Kuramoto-Sivashinsky (KS) governing equation is:
$$u_t + uu_x + u_{xx} + u_{xxxx} = 0$$

The system is defined on the spatial domain $x \in [0, 100]$ with $n = 1024$ spatial grid points, and temporal domain $t \in [0, 100]$ with $m = 251$ time points.

The candidate library $\Theta(U)$ is constructed from polynomial terms in $u$ and its spatial derivatives up to appropriate orders (e.g., $u, u_x, u_{xx}, u_{xxx}, u_{xxxx}, uu_x, uu_{xx}$, etc.).

The sparse regression problem is solved using Sequential Threshold Ridge Regression (STRidge, Algorithm 1):
$$\hat{\xi} = \arg \min_{\xi} \| \Theta(U)\xi - U_t \|_{2}^{2} + \lambda \| \xi \|_{2}^{2}$$

Followed by hard thresholding:
$$\text{bigcoeffs} = \{ j : |\hat{v}_j| \ge \text{tol} \}$$
$$\hat{\xi}[\sim \text{bigcoeffs}] = 0$$
$$\hat{\xi}[text{bigcoeffs}] = \text{STRidge}(\Theta[:, \text{bigcoeffs}], U_t, \text{tol}, \text{iters} - 1)$$

## Build order
1. Simulate or load the Kuramoto-Sivashinsky space-time dataset $U(x, t)$ on the grid $x \in [0, 100]$ ($n = 1024$) and $t \in [0, 100]$ ($m = 251$), depending on the KS PDE definition.
2. Compute numerical time derivative $U_t$ and spatial derivatives (e.g., $u_x, u_{xx}, u_{xxxx}$) using polynomial interpolation or Fourier spectral differentiation methods as detailed in the paper/code repository.
3. Construct the candidate library matrix $\Theta(U)$ containing polynomial and derivative terms up to the required degree.
4. Execute the STRidge regression algorithm (Algorithm 1) using the constructed $\Theta$ and $U_t$ matrices with the specified regularization parameter $\lambda$ and thresholding tolerances to obtain the sparse coefficient vector $\hat{\xi}$.
5. Extract and output the recovered numerical coefficient corresponding to the $u_{xxxx}$ term from the sparse coefficient vector $\hat{\xi}$, specifically the scalar coefficient of the $u_{xxxx}$ term in the identified KS equation.