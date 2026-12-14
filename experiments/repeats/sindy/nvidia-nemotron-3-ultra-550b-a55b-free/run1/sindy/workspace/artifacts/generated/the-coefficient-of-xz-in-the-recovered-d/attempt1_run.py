import numpy as np
import json

def main():
    # 1. Load data
    data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
    # columns: t, x, y, z, dx, dy, dz
    t = data[:, 0]
    x = data[:, 1]
    y = data[:, 2]
    z = data[:, 3]
    dx = data[:, 4]
    dy = data[:, 5]
    dz = data[:, 6]
    m = len(t)
    X = np.column_stack((x, y, z))          # m x 3
    Xdot = np.column_stack((dx, dy, dz))    # m x 3

    # 2. Build library Θ: all monomials x^i y^j z^k with i+j+k <= 5
    # Order: by total degree 0..5, then lexicographic (i, j, k)
    monomials = []  # list of (i, j, k)
    for deg in range(6):  # 0 to 5 inclusive
        for i in range(deg + 1):
            for j in range(deg - i + 1):
                k = deg - i - j
                monomials.append((i, j, k))
    p = len(monomials)  # should be 56
    # Find index for x*z -> (1,0,1)
    j_xz = monomials.index((1, 0, 1))

    # Construct Θ matrix
    Theta = np.ones((m, p))
    for idx, (i, j, k) in enumerate(monomials):
        if i == 0 and j == 0 and k == 0:
            continue  # constant term already 1
        Theta[:, idx] = (x ** i) * (y ** j) * (z ** k)

    # 3. Normalize columns of Θ
    scales = np.linalg.norm(Theta, axis=0)  # shape (p,)
    Theta_norm = Theta / scales  # broadcasting

    # 4. STLSQ for each equation k=0,1,2
    lambda_thresh = 0.1
    max_iter = 20
    Xi = np.zeros((p, 3))  # will hold rescaled coefficients

    for k in range(3):
        # Initial OLS on normalized library
        xi, _, _, _ = np.linalg.lstsq(Theta_norm, Xdot[:, k], rcond=None)
        # xi shape (p,)
        support = set(np.where(np.abs(xi) >= lambda_thresh)[0])
        # If initial support empty, keep all? But algorithm says threshold then re-solve.
        # We'll follow the iterative procedure exactly as described.
        # Actually the spec: "Initialize coefficient vector ξ_k by ordinary least squares"
        # Then "Repeat until convergence ... or max_iter=20:
        #   a. Identify small coefficients: small = {j : |ξ_k[j]| < λ}
        #   b. Set ξ_k[small] = 0.
        #   c. Re-solve least squares on the remaining (non-zero) support"
        # So we start with the full OLS solution, then iterate.
        xi_current = xi.copy()
        for it in range(max_iter):
            small = [j for j in range(p) if abs(xi_current[j]) < lambda_thresh]
            if not small:
                break
            # Set small to zero
            xi_current[small] = 0.0
            # New support
            support = [j for j in range(p) if xi_current[j] != 0]
            if not support:
                xi_current = np.zeros(p)
                break
            # Re-solve on support
            xi_support, _, _, _ = np.linalg.lstsq(Theta_norm[:, support], Xdot[:, k], rcond=None)
            xi_current = np.zeros(p)
            xi_current[support] = xi_support
        # After convergence, rescale
        Xi[:, k] = xi_current / scales

    # 5. Extract target coefficient: coefficient of xz in dy/dt equation (column 1)
    candidate_result = float(Xi[j_xz, 1])

    # 6. Write candidate.json
    with open('candidate.json', 'w') as f:
        json.dump({"candidate_result": candidate_result}, f)

if __name__ == '__main__':
    main()