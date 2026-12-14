import json
import numpy as np
import pandas as pd
from itertools import combinations_with_replacement

def run():
    # Step 1: Data Ingestion Module
    df = pd.read_csv('data.csv')
    X = df[['x', 'y', 'z']].values
    X_dot = df[['dx', 'dy', 'dz']].values

    # Step 2: Feature Library Constructor (polynomial terms up to degree 5)
    n_samples, n_features = X.shape
    
    # Generate all polynomial combinations up to degree 5
    library_terms = [np.ones(n_samples)]
    feature_names = ['1']
    
    for degree in range(1, 6):
        for combo in combinations_with_replacement(range(n_features), degree):
            term = np.prod(X[:, combo], axis=1)
            library_terms.append(term)
            
    Theta = np.column_stack(library_terms)

    # Step 3: Sparse Regression Solver (STLSQ)
    # Using lambda = 0.05 as standard operating value for SINDy
    lambda_param = 0.05
    max_iter = 10
    
    m, n_lib = Theta.shape
    Xi = np.zeros((n_lib, X_dot.shape[1]))
    
    for i in range(X_dot.shape[1]):
        y = X_dot[:, i]
        # Initial least-squares solution
        xi = np.linalg.lstsq(Theta, y, rcond=None)[0]
        
        for _ in range(max_iter):
            small_inds = np.abs(xi) < lambda_param
            xi[small_inds] = 0
            
            big_inds = ~small_inds
            if np.sum(big_inds) == 0:
                break
                
            xi[big_inds] = np.linalg.lstsq(Theta[:, big_inds], y, rcond=None)[0]
            
        Xi[:, i] = xi

    # Step 4: Target Extraction
    # We need the coefficient corresponding to the 'xz' term in the equation for \dot{y} (second row equation, index 1)
    # Let's find which column in the library corresponds to 'xz'.
    # Variables: x (col 0), y (col 1), z (col 2). 'xz' is x^1 * z^1 (degree 2).
    
    xz_index = None
    idx_counter = 0
    # degree 0: '1'
    idx_counter += 1
    # degree 1: x, y, z
    idx_counter += 3
    # degree 2: x^2, xy, xz, y^2, yz, z^2
    # Let's generate them in the exact same order as combinations_with_replacement(range(3), 2)
    deg2_combos = list(combinations_with_replacement(range(3), 2))
    # deg2_combos for 0,1,2: (0,0)=x^2, (0,1)=xy, (0,2)=xz, (1,1)=y^2, (1,2)=yz, (2,2)=z^2
    for idx, combo in enumerate(deg2_combos):
        if combo == (0, 2):
            xz_index = idx_counter + idx
            break
            
    candidate_result = float(Xi[xz_index, 1])

    # Write output
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))

if __name__ == "__main__":
    run()