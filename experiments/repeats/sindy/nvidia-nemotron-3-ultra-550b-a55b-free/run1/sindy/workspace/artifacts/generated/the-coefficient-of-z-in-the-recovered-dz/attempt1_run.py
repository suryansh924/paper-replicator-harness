import numpy as np
import json
import sys

def build_library(X, max_degree=5):
    """Build polynomial library up to max_degree.
    X: (m, 3) array with columns x, y, z.
    Returns Theta (m, p), list of exponent tuples, index of (0,0,1)."""
    m = X.shape[0]
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    exponents = []
    for i in range(max_degree + 1):
        for j in range(max_degree + 1 - i):
            for k in range(max_degree + 1 - i - j):
                exponents.append((i, j, k))
    p = len(exponents)
    Theta = np.empty((m, p), dtype=np.float64)
    idx_z = -1
    for col, (i, j, k) in enumerate(exponents):
        Theta[:, col] = (x ** i) * (y ** j) * (z ** k)
        if (i, j, k) == (0, 0, 1):
            idx_z = col
    return Theta, exponents, idx_z

def lasso_coordinate_descent(A, y, lam, max_iter=1000, tol=1e-6):
    """Solve min 0.5||y - A xi||^2 + lam ||xi||_1 with A columns normalized to unit L2 norm.
    Returns xi (p,)."""
    p = A.shape[1]
    # Precompute Gram matrix and A.T @ y
    G = A.T @ A  # (p, p), diagonal = 1
    b = A.T @ y  # (p,)
    xi = np.zeros(p, dtype=np.float64)
    Gxi = np.zeros(p, dtype=np.float64)  # G @ xi
    for it in range(max_iter):
        max_change = 0.0
        for j in range(p):
            # c = b[j] - (G[j,:] @ xi) + xi[j]  because G[j,j]=1
            c = b[j] - Gxi[j] + xi[j]
            # soft threshold
            if c > lam:
                new_xi_j = c - lam
            elif c < -lam:
                new_xi_j = c + lam
            else:
                new_xi_j = 0.0
            delta = new_xi_j - xi[j]
            if abs(delta) > max_change:
                max_change = abs(delta)
            xi[j] = new_xi_j
            # Update Gxi incrementally
            Gxi += delta * G[:, j]
        if max_change < tol:
            break
    return xi

def main():
    # 1. Load data
    try:
        data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
    except Exception as e:
        print(f"CANNOT_REPRODUCE: Failed to load data.csv: {e}")
        return
    if data.shape[1] != 6:
        print(f"CANNOT_REPRODUCE: data.csv must have 6 columns (t,x,y,z,dx,dy,dz), got {data.shape[1]}")
        return
    t = data[:, 0]
    X = data[:, 1:4]   # x, y, z
    dX = data[:, 4:7]  # dx, dy, dz
    m = X.shape[0]
    if m == 0:
        print("CANNOT_REPRODUCE: Empty data")
        return

    # 2. Construct polynomial library up to degree 5
    Theta, exponents, idx_z = build_library(X, max_degree=5)
    p = Theta.shape[1]
    if idx_z == -1:
        print("CANNOT_REPRODUCE: Monomial (0,0,1) not found in library")
        return

    # 3. Normalize library columns
    norms = np.linalg.norm(Theta, axis=0)
    # Avoid division by zero (constant column has norm sqrt(m) > 0)
    if np.any(norms == 0):
        print("CANNOT_REPRODUCE: Zero norm column in library")
        return
    Theta_norm = Theta / norms

    # 4. Solve LASSO for each equation
    lam = 0.01  # regularization parameter
    Xi = np.zeros((p, 3), dtype=np.float64)
    for k in range(3):
        y = dX[:, k]
        xi_hat = lasso_coordinate_descent(Theta_norm, y, lam)
        # 5. Rescale coefficients
        Xi[:, k] = xi_hat / norms

    # 6. Extract target coefficient: coefficient of z in dz/dt equation (third column, row idx_z)
    c_z = Xi[idx_z, 2]

    # 7. Output
    if not np.isfinite(c_z):
        print(f"CANNOT_REPRODUCE: Computed coefficient is non-finite: {c_z}")
        return

    candidate_result = float(c_z)
    with open("candidate.json", "w") as f:
        json.dump({"candidate_result": candidate_result}, f)

if __name__ == "__main__":
    main()