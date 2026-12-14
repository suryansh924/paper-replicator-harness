import numpy as np
import json

def load_data():
    """Step 1: Load and parse data.csv"""
    data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
    t = data[:, 0]
    X = data[:, 1:4]  # x, y, z
    Xdot = data[:, 4:7]  # dx, dy, dz
    return X, Xdot, t

def normalize_X(X, Xdot):
    """Step 2: Normalize columns of X and scale Xdot accordingly"""
    mu_X = np.mean(X, axis=0)
    sigma_X = np.std(X, axis=0, ddof=1)
    X_norm = (X - mu_X) / sigma_X
    Xdot_norm = Xdot / sigma_X
    return X_norm, Xdot_norm, mu_X, sigma_X

def build_polynomial_library(X_norm, max_degree=5):
    """Step 3: Build polynomial library Θ(X_norm) up to 5th order"""
    m, n = X_norm.shape  # n=3 for (x, y, z)
    x, y, z = X_norm[:, 0], X_norm[:, 1], X_norm[:, 2]
    
    terms = []
    term_names = []
    
    # Degree 0: constant
    terms.append(np.ones(m))
    term_names.append('1')
    
    # Degrees 1 to max_degree
    for d in range(1, max_degree + 1):
        # Lexicographic order with x > y > z: a from d down to 0, b from d-a down to 0
        for a in range(d, -1, -1):
            for b in range(d - a, -1, -1):
                c = d - a - b
                term = (x ** a) * (y ** b) * (z ** c)
                terms.append(term)
                name_parts = []
                if a > 0:
                    name_parts.append(f'x^{a}' if a > 1 else 'x')
                if b > 0:
                    name_parts.append(f'y^{b}' if b > 1 else 'y')
                if c > 0:
                    name_parts.append(f'z^{c}' if c > 1 else 'z')
                term_names.append(' '.join(name_parts) if name_parts else '1')
    
    Theta = np.column_stack(terms)
    return Theta, term_names

def normalize_Theta(Theta):
    """Step 4: Normalize columns of Θ"""
    norm_Theta = np.linalg.norm(Theta, axis=0)
    # Avoid division by zero
    norm_Theta[norm_Theta == 0] = 1.0
    Theta_norm = Theta / norm_Theta
    return Theta_norm, norm_Theta

def stlsq(Theta_norm, b, threshold=0.05, max_iter=20):
    """Sequential Thresholded Least Squares for a single target"""
    # Initial OLS
    xi = np.linalg.lstsq(Theta_norm, b, rcond=None)[0]
    
    for _ in range(max_iter):
        small = np.abs(xi) < threshold
        if np.all(small == (np.abs(xi) < threshold)):  # support unchanged check
            # Actually check if support changed from previous iteration
            pass
        # Better: track support explicitly
        support = ~small
        if hasattr(stlsq, 'prev_support') and np.array_equal(support, stlsq.prev_support):
            break
        stlsq.prev_support = support.copy()
        
        if not np.any(support):
            xi = np.zeros_like(xi)
            break
            
        # Regress on remaining support
        Theta_support = Theta_norm[:, support]
        xi_support = np.linalg.lstsq(Theta_support, b, rcond=None)[0]
        xi = np.zeros_like(xi)
        xi[support] = xi_support
    
    # Clean up attribute
    if hasattr(stlsq, 'prev_support'):
        delattr(stlsq, 'prev_support')
    
    return xi

def run_stlsq_all(Theta_norm, Xdot_norm, threshold=0.05, max_iter=20):
    """Step 5: Run STLSQ for each of the 3 derivative components"""
    p = Theta_norm.shape[1]
    Xi = np.zeros((p, 3))
    
    for k in range(3):
        b = Xdot_norm[:, k]
        xi = np.linalg.lstsq(Theta_norm, b, rcond=None)[0]
        
        prev_support = None
        for _ in range(max_iter):
            small = np.abs(xi) < threshold
            support = ~small
            
            if prev_support is not None and np.array_equal(support, prev_support):
                break
            prev_support = support.copy()
            
            if not np.any(support):
                xi = np.zeros_like(xi)
                break
                
            Theta_support = Theta_norm[:, support]
            xi_support = np.linalg.lstsq(Theta_support, b, rcond=None)[0]
            xi = np.zeros_like(xi)
            xi[support] = xi_support
        
        Xi[:, k] = xi
    
    return Xi

def main():
    # Step 1
    X, Xdot, t = load_data()
    
    # Step 2
    X_norm, Xdot_norm, mu_X, sigma_X = normalize_X(X, Xdot)
    
    # Step 3
    Theta, term_names = build_polynomial_library(X_norm, max_degree=5)
    
    # Step 4
    Theta_norm, norm_Theta = normalize_Theta(Theta)
    
    # Step 5
    Xi_norm = run_stlsq_all(Theta_norm, Xdot_norm, threshold=0.05, max_iter=20)
    
    # Rescale coefficients
    Xi = Xi_norm / norm_Theta[:, np.newaxis]
    
    # Step 6: Extract coefficient of y in dx/dt equation
    # y term is at index 2 (0: constant, 1: x, 2: y, 3: z, ...)
    idx_y = 2
    candidate_result = float(Xi[idx_y, 0])
    
    # Write result
    with open('candidate.json', 'w') as f:
        json.dump({"candidate_result": candidate_result}, f)

if __name__ == '__main__':
    main()