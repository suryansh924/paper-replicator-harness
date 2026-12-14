import numpy as np
import json

def build_library(x, y, z, max_degree=5):
    """Build polynomial library up to max_degree, ordered lexicographically by total degree, then x exponent (desc), then y exponent (desc)."""
    m = len(x)
    # Generate all exponent tuples (i, j, k) with i+j+k <= max_degree
    exponents = []
    for total_deg in range(max_degree + 1):
        # Lexicographic: higher x exponent first, then higher y exponent
        for i in range(total_deg, -1, -1):  # i from total_deg down to 0
            for j in range(total_deg - i, -1, -1):  # j from (total_deg-i) down to 0
                k = total_deg - i - j
                exponents.append((i, j, k))
    p = len(exponents)
    Theta = np.zeros((m, p))
    for idx, (i, j, k) in enumerate(exponents):
        Theta[:, idx] = (x ** i) * (y ** j) * (z ** k)
    return Theta, exponents

def stlsq(Theta_tilde, y_target, lam=0.05, max_iter=20):
    """Sequential Thresholded Least Squares."""
    # Initial OLS
    xi, _, _, _ = np.linalg.lstsq(Theta_tilde, y_target, rcond=None)
    xi = xi.flatten()
    
    for _ in range(max_iter):
        # Threshold
        active = np.abs(xi) >= lam
        if not np.any(active):
            # All coefficients zero
            xi_new = np.zeros_like(xi)
        else:
            # Refit on active set
            Theta_active = Theta_tilde[:, active]
            xi_active, _, _, _ = np.linalg.lstsq(Theta_active, y_target, rcond=None)
            xi_new = np.zeros_like(xi)
            xi_new[active] = xi_active.flatten()
        
        # Check support convergence
        new_active = np.abs(xi_new) >= lam
        if np.array_equal(active, new_active):
            xi = xi_new
            break
        xi = xi_new
    return xi

def main():
    # 1. Load data
    data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
    t, x, y, z, dx, dy, dz = data.T
    m = len(t)
    assert len(x) == len(y) == len(z) == len(dx) == len(dy) == len(dz) == m
    assert not np.any(np.isnan(data))
    
    # 2. Construct library Theta
    Theta, exponents = build_library(x, y, z, max_degree=5)
    p = Theta.shape[1]
    assert p == 56, f"Expected 56 columns, got {p}"
    
    # 3. Normalize library columns
    norms = np.linalg.norm(Theta, axis=0)
    # Avoid division by zero (should not happen with this data)
    norms[norms == 0] = 1.0
    Theta_tilde = Theta / norms
    
    # 4. STLSQ for dy
    lam = 0.05
    xi_y = stlsq(Theta_tilde, dy, lam=lam)
    
    # 5. Rescale coefficients
    Xi_y = xi_y / norms
    
    # 6. Identify xz column index (i=1, j=0, k=1, total degree 2)
    # Find index in exponents list
    j_xz = None
    for idx, (i, j, k) in enumerate(exponents):
        if i == 1 and j == 0 and k == 1:
            j_xz = idx
            break
    assert j_xz is not None, "xz term not found in library"
    assert j_xz == 6, f"Expected xz at index 6, got {j_xz}"
    
    # 7. Extract target coefficient
    candidate_result = float(Xi_y[j_xz])
    
    # 8. Write output
    with open('candidate.json', 'w') as f:
        json.dump({"candidate_result": candidate_result}, f)

if __name__ == '__main__':
    main()