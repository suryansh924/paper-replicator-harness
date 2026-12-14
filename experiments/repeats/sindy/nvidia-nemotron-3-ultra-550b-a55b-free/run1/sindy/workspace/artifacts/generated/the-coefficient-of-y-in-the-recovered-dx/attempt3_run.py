import numpy as np
import json

def build_polynomial_library(X, max_degree=5):
    """
    Build polynomial library up to max_degree for 3 variables (x, y, z).
    Returns library matrix (m x p) and list of term names.
    Ordering: ascending total degree, within degree lexicographic with x > y > z.
    """
    m = X.shape[0]
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    
    terms = []
    powers = []  # list of (a, b, c) for each term
    
    for d in range(max_degree + 1):
        # Generate all (a, b, c) with a+b+c = d, sorted by (a, b, c) descending
        degree_terms = []
        for a in range(d, -1, -1):
            for b in range(d - a, -1, -1):
                c = d - a - b
                degree_terms.append((a, b, c))
        # degree_terms is already in correct order (a descending, then b descending)
        for a, b, c in degree_terms:
            powers.append((a, b, c))
            if a == 0 and b == 0 and c == 0:
                terms.append("1")
            else:
                parts = []
                if a > 0:
                    parts.append(f"x^{a}" if a > 1 else "x")
                if b > 0:
                    parts.append(f"y^{b}" if b > 1 else "y")
                if c > 0:
                    parts.append(f"z^{c}" if c > 1 else "z")
                terms.append(" ".join(parts))
    
    p = len(terms)
    Theta = np.zeros((m, p))
    for j, (a, b, c) in enumerate(powers):
        Theta[:, j] = (x ** a) * (y ** b) * (z ** c)
    
    return Theta, terms

def stlsq(Theta_norm, b, norm_Theta, threshold=0.05, max_iter=20):
    """
    Sequential Thresholded Least Squares.
    Returns coefficient vector xi_final (length p).
    """
    # Initial OLS
    xi = np.linalg.lstsq(Theta_norm, b, rcond=None)[0]
    
    prev_support = None
    for _ in range(max_iter):
        small = np.abs(xi) < threshold
        support = ~small
        if prev_support is not None and np.array_equal(support, prev_support):
            break
        prev_support = support.copy()
        
        if not np.any(support):
            xi[:] = 0
            break
        
        # Regress on active support
        Theta_active = Theta_norm[:, support]
        xi_active = np.linalg.lstsq(Theta_active, b, rcond=None)[0]
        xi = np.zeros_like(xi)
        xi[support] = xi_active
    
    # Rescale by library column norms
    xi_final = xi / norm_Theta
    return xi_final

def main():
    # Step 1: Load data
    data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
    t = data[:, 0]
    X = data[:, 1:4]      # x, y, z
    Xdot = data[:, 4:7]   # dx, dy, dz
    m = X.shape[0]
    
    # Step 2: Normalize X and Xdot
    mu_X = np.mean(X, axis=0)
    sigma_X = np.std(X, axis=0, ddof=1)
    X_norm = (X - mu_X) / sigma_X
    Xdot_norm = Xdot / sigma_X  # derivatives scale same as state
    
    # Step 3: Build polynomial library
    Theta, term_names = build_polynomial_library(X_norm, max_degree=5)
    p = Theta.shape[1]
    assert p == 56, f"Expected 56 library terms, got {p}"
    
    # Verify y is at index 2
    idx_y = term_names.index('y')
    assert idx_y == 2, f"Expected 'y' at index 2, found at {idx_y}: {term_names[:10]}"
    
    # Step 4: Normalize library columns
    norm_Theta = np.linalg.norm(Theta, axis=0)
    Theta_norm = Theta / norm_Theta
    
    # Step 5: STLSQ for each derivative component
    threshold = 0.05
    Xi = np.zeros((p, 3))
    for k in range(3):
        b = Xdot_norm[:, k]
        xi_final = stlsq(Theta_norm, b, norm_Theta, threshold=threshold, max_iter=20)
        Xi[:, k] = xi_final
    
    # Step 6: Extract coefficient of y in dx/dt equation
    candidate_result = float(Xi[idx_y, 0])
    
    # Write result
    with open('candidate.json', 'w') as f:
        json.dump({"candidate_result": candidate_result}, f)

if __name__ == '__main__':
    main()