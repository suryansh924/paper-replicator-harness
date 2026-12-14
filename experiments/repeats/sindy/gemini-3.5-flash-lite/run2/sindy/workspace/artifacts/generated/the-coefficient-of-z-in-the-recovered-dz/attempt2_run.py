import json
import numpy as np
import csv
from itertools import combinations_with_replacement

def run():
    # Step 1: Load data.csv into memory using pure Python csv module (no pandas)
    t_list, x_list, y_list, z_list, dx_list, dy_list, dz_list = [], [], [], [], [], [], []
    
    with open('data.csv', mode='r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_list.append(float(row['t']))
            x_list.append(float(row['x']))
            y_list.append(float(row['y']))
            z_list.append(float(row['z']))
            dx_list.append(float(row['dx']))
            dy_list.append(float(row['dy']))
            dz_list.append(float(row['dz']))
            
    X_data = np.column_stack([
        np.array(x_list),
        np.array(y_list),
        np.array(z_list)
    ])
    dX_data = np.column_stack([
        np.array(dx_list),
        np.array(dy_list),
        np.array(dz_list)
    ])
    
    # Step 2: Build the library matrix Theta(X) up to fifth-order polynomials
    n_samples, n_features = X_data.shape
    
    library_functions = []
    library_names = []
    
    # Constant term (degree 0)
    library_functions.append(np.ones(n_samples))
    library_names.append('1')
    
    for degree in range(1, 6):
        for combo in combinations_with_replacement(range(n_features), degree):
            term = np.prod(X_data[:, combo], axis=1)
            library_functions.append(term)
            library_names.append(str(combo))
            
    Theta = np.column_stack(library_functions)
    
    # Step 3: Implement sparse regression solver (Sequential Thresholded Least-Squares - STLSQ)
    def sparsify_coefficients(Theta, dX, lambda_val, max_iter=10):
        Xi = np.linalg.pinv(Theta).dot(dX)
        
        for _ in range(max_iter):
            small_inds = np.abs(Xi) < lambda_val
            Xi[small_inds] = 0
            for ind in range(dX.shape[1]):
                big_inds = ~small_inds[:, ind]
                if np.sum(big_inds) == 0:
                    continue
                Xi[big_inds, ind] = np.linalg.pinv(Theta[:, big_inds]).dot(dX[:, ind])
                Xi[small_inds[:, ind], ind] = 0
        return Xi

    lambda_val = 0.1
    Xi = sparsify_coefficients(Theta, dX_data, lambda_val)
    
    # Step 4: Extract the scalar coefficient corresponding to the z term in the equation for dz
    z_col_idx = None
    for idx, name in enumerate(library_names):
        if name == '(2,)':
            z_col_idx = idx
            break
            
    if z_col_idx is None:
        for idx in range(Theta.shape[1]):
            if np.allclose(Theta[:, idx], X_data[:, 2]):
                z_col_idx = idx
                break
                
    candidate_result = float(Xi[z_col_idx, 2])
    
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))

if __name__ == '__main__':
    run()