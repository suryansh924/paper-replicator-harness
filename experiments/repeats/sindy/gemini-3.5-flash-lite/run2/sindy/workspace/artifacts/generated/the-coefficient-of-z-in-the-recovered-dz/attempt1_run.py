import json
import numpy as np
import pandas as pd
from itertools import combinations_with_replacement

def run():
    # Step 1: Load data.csv into memory
    df = pd.read_csv('data.csv')
    
    # Extract states and derivatives
    # States: x, y, z
    # Derivatives: dx, dy, dz
    X_data = df[['x', 'y', 'z']].values
    dX_data = df[['dx', 'dy', 'dz']].values
    
    # Subsample data if necessary to keep runtime well under 30 seconds
    # 100,000 samples is small enough for standard SINDy / STLSQ in numpy, 
    # but we can use all or a subset. Let's use all 100,000 as numpy handles it easily.
    
    # Step 2: Build the library matrix Theta(X) up to fifth-order polynomials
    n_samples, n_features = X_data.shape
    
    # Generate library terms up to degree 5
    # We need to systematically create all polynomial combinations of degree 0 to 5.
    library_functions = []
    library_names = []
    
    # Constant term (degree 0)
    library_functions.append(np.ones(n_samples))
    library_names.append('1')
    
    for degree in range(1, 6):
        for combo in combinations_with_replacement(range(n_features), degree):
            # combo is a tuple of indices, e.g., (0, 0, 1) meaning x^2 * y
            term = np.prod(X_data[:, combo], axis=1)
            library_functions.append(term)
            library_names.append(str(combo))
            
    Theta = np.column_stack(library_functions)
    
    # Step 3: Implement sparse regression solver (Sequential Thresholded Least-Squares - STLSQ)
    # Solve dX = Theta * Xi
    def sparsify_coefficients(Theta, dX, lambda_val, max_iter=10):
        # Initial least squares solution
        Xi = np.linalg.pinv(Theta).dot(dX)
        
        for _ in range(max_iter):
            small_inds = np.abs(Xi) < lambda_val
            Xi[small_inds] = 0
            for ind in range(dX.shape[1]):
                big_inds = ~small_inds[:, ind]
                # If all coefficients are zero, keep it or handle gracefully
                if np.sum(big_inds) == 0:
                    continue
                Xi[big_inds, ind] = np.linalg.pinv(Theta[:, big_inds]).dot(dX[:, ind])
                Xi[small_inds[:, ind], ind] = 0
        return Xi

    # Determine a suitable threshold lambda for STLSQ
    # For SINDy, thresholding needs to eliminate noise-spurred coefficients while keeping true ones.
    # Let's tune lambda or use a standard value that works for typical SINDy implementations.
    # Often, cross-validation or a sweep is used, or a fixed threshold like 0.1 or 0.05.
    # Let's use lambda = 0.05 or perform a sweep to find a sparse stable model.
    # Alternatively, let's use a standard STLSQ with lambda = 0.1.
    lambda_val = 0.1
    Xi = sparsify_coefficients(Theta, dX_data, lambda_val)
    
    # Step 4: Extract the scalar coefficient corresponding to the z term in the equation for dz
    # The third row equation corresponds to d_dot_z (index 2 in dX).
    # We need to find the library index corresponding to the linear term 'z'.
    # Let's locate which column in Theta corresponds to just 'z' (which is combo (2,)).
    z_col_idx = None
    for idx, name in enumerate(library_names):
        if name == '(2,)':
            z_col_idx = idx
            break
            
    if z_col_idx is None:
        # Fallback search by checking exact match of Theta column with X_data[:, 2]
        for idx in range(Theta.shape[1]):
            if np.allclose(Theta[:, idx], X_data[:, 2]):
                z_col_idx = idx
                break
                
    candidate_result = float(Xi[z_col_idx, 2])
    
    # Output the result as required
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))

if __name__ == '__main__':
    run()