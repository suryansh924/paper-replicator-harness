import numpy as np
import json
import sys

def build_library(x, y, z, max_degree=5):
    """Build polynomial library up to max_degree, ordered lexicographically by total degree, then x exponent (desc), then y exponent (desc)."""
    m = len(x)
    exponents = []
    for total_deg in range(max_degree + 1):
        for i in range(total_deg, -1, -1):
            for j in range(total_deg - i, -1, -1):
                k = total_deg - i - j
                exponents.append((i, j, k))
    p = len(exponents)
    Theta = np.zeros((m, p))
    for idx, (i, j, k) in enumerate(exponents):
        Theta[:, idx] = (x ** i) * (y ** j) * (z ** k)
    return Theta, exponents

def stlsq(Theta_tilde, y_target, lam=0.05, max_iter=20):
    """Sequential Thresholded Least Squares with support convergence check against previous iteration."""
    # Initial OLS
    xi, _, _, _ = np.linalg.lstsq(Theta_tilde, y_target, rcond=None)
    xi = xi.flatten()
    # Support of initial OLS (assume all non-zero unless exactly zero)
    prev_active = np.abs(xi) > 0
    
    for _ in range(max_iter):
        # Threshold current coefficients
        active = np.abs(xi) >= lam
        
        # Refit on active set
        if not np.any(active):
            xi_new = np.zeros_like(xi)
        else:
            Theta_active = Theta_tilde[:, active]
            xi_active, _, _, _ = np.linalg.lstsq(Theta_active, y_target, rcond=None)
            xi_new = np.zeros_like(xi)
            xi_new[active] = xi_active.flatten()
        
        # Check if support changed from previous iteration
        if np.array_equal(active, prev_active):
            xi = xi_new
            break
        
        xi = xi_new
        prev_active = active
    
    return xi

def main():
    try:
        # 1. Load data
        data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
        if data.ndim != 2 or data.shape[1] != 7:
            print("CANNOT_REPRODUCE: data.csv must have 7 columns")
            return
        t, x, y, z, dx, dy, dz = data.T
        m = len(t)
        if not (len(x) == len(y) == len(z) == len(dx) == len(dy) == len(dz) == m):
            print("CANNOT_REPRODUCE: column length mismatch")
            return
        if np.any(np.isnan(data)):
            print("CANNOT_REPRODUCE: NaN values in data")
            return
        
        # 2. Construct library Theta
        Theta, exponents = build_library(x, y, z, max_degree=5)
        p = Theta.shape[1]
        if p != 56:
            print(f"CANNOT_REPRODUCE: expected 56 library columns, got {p}")
            return
        
        # 3. Normalize library columns
        norms = np.linalg.norm(Theta, axis=0)
        if np.any(norms == 0):
            print("CANNOT_REPRODUCE: zero-norm library column")
            return
        Theta_tilde = Theta / norms
        
        # 4. STLSQ for dy
        lam = 0.05
        xi_y = stlsq(Theta_tilde, dy, lam=lam)
        
        # 5. Rescale coefficients
        Xi_y = xi_y / norms
        
        # 6. Identify xz column index (i=1, j=0, k=1)
        j_xz = None
        for idx, (i, j, k) in enumerate(exponents):
            if i == 1 and j == 0 and k == 1:
                j_xz = idx
                break
        if j_xz is None:
            print("CANNOT_REPRODUCE: xz term not found in library")
            return
        if j_xz != 6:
            print(f"CANNOT_REPRODUCE: xz term at unexpected index {j_xz}, expected 6")
            return
        
        # 7. Extract target coefficient
        candidate_result = float(Xi_y[j_xz])
        
        # 8. Write output
        with open('candidate.json', 'w') as f:
            json.dump({"candidate_result": candidate_result}, f)
            
    except Exception as e:
        print(f"CANNOT_REPRODUCE: {e}")
        return

if __name__ == '__main__':
    main()