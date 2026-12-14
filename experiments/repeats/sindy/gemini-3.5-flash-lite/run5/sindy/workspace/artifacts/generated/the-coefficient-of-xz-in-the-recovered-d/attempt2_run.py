import json
import numpy as np
from itertools import combinations_with_replacement

def run():
    # Step 1: Data Ingestion Module (using built-in csv module to avoid pandas dependency)
    import csv
    t, x, y, z, dx, dy, dz = [], [], [], [], [], [], []
    with open('data.csv', mode='r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            t.append(float(row['t']))
            x.append(float(row['x']))
            y.append(float(row['y']))
            z.append(float(row['z']))
            dx.append(float(row['dx']))
            dy.append(float(row['dy']))
            dz.append(float(row['dz']))

    X = np.column_stack([x, y, z])
    X_dot = np.column_stack([dx, dy, dz])

    # Step 2: Feature Library Constructor (polynomial terms up to degree 5)
    n_samples, n_features = X.shape
    
    library_terms = [np.ones(n_samples)]
    
    for degree in range(1, 6):
        for combo in combinations_with_replacement(range(n_features), degree):
            term = np.prod(X[:, combo], axis=1)
            library_terms.append(term)
            
    Theta = np.column_stack(library_terms)

    # Step 3: Sparse Regression Solver (STLSQ)
    lambda_param = 0.05
    max_iter = 10
    
    m, n_lib = Theta.shape
    Xi = np.zeros((n_lib, X_dot.shape[1]))
    
    for i in range(X_dot.shape[1]):
        y_col = X_dot[:, i]
        # Initial least-squares solution
        xi = np.linalg.lstsq(Theta, y_col, rcond=None)[0]
        
        for _ in range(max_iter):
            small_inds = np.abs(xi) < lambda_param
            xi[small_inds] = 0
            
            big_inds = ~small_inds
            if np.sum(big_inds) == 0:
                break
                
            xi[big_inds] = np.linalg.lstsq(Theta[:, big_inds], y_col, rcond=None)[0]
            
        Xi[:, i] = xi

    # Step 4: Target Extraction
    # We need the coefficient corresponding to the 'xz' term in the equation for \dot{y} (second row equation, index 1)
    xz_index = None
    idx_counter = 1  # degree 0: '1'
    idx_counter += 3 # degree 1: x, y, z
    
    deg2_combos = list(combinations_with_replacement(range(3), 2))
    for idx, combo in enumerate(deg2_combos):
        if combo == (0, 2):
            xz_index = idx_counter + idx
            break
            
    candidate_result = float(Xi[xz_index, 1])

    # Write output
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))

if __name__ == "__main__":
    run()