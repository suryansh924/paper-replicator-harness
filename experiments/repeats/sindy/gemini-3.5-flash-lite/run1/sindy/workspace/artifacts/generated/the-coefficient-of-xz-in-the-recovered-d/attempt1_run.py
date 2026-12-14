import json
import numpy as np
from itertools import combinations_with_replacement

def compute_candidate():
    # Step 1: Load data.csv
    data = np.genfromtxt('data.csv', delimiter=',', names=True)
    x = data['x']
    y = data['y']
    z = data['z']
    dy = data['dy']

    # Step 2: Construct the high-dimensional library matrix Theta(X) up to 5th order
    X = np.column_stack([x, y, z])
    n_samples, n_features = X.shape
    
    # Generate polynomial library up to degree 5
    library_functions = [lambda X: np.ones((X.shape[0], 1))]
    feature_names = ['1']
    
    for degree in range(1, 6):
        for c in combinations_with_replacement(range(n_features), degree):
            library_functions.append(lambda X, c=c: np.prod(X[:, c], axis=1, keepdims=True))
            # Create feature name for identification
            names = ['x', 'y', 'z']
            feat_name = '*'.join([names[i] for i in c])
            feature_names.append(feat_name)
            
    Theta = np.hstack([func(X) for func in library_functions])

    # Step 3: Isolate target derivative column corresponding to dy
    # dy is already loaded

    # Step 4: Perform sparse regression (STLSQ) on Theta(X) against dy
    # Solve via STLSQ (Sequential Thresholded Least-Squares)
    lam = 0.1  # sparsity threshold typical for SINDy
    max_iter = 10
    xi = np.linalg.lstsq(Theta, dy, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(xi) < lam
        xi[small_inds] = 0
        for ind in range(Theta.shape[1]):
            if not small_inds[ind]:
                # Regress only on active terms
                active_inds = ~small_inds
                xi[active_inds] = np.linalg.lstsq(Theta[:, active_inds], dy, rcond=None)[0]

    # Step 5: Extract the numeric value of the coefficient corresponding specifically to the xz term
    # Find index where feature name corresponds to x*z or z*x
    xz_index = None
    for idx, name in enumerate(feature_names):
        # Sort characters in product to match regardless of order (e.g., 'x*z' vs 'z*x')
        parts = sorted(name.split('*'))
        if len(parts) == 2 and parts == ['x', 'z']:
            xz_index = idx
            break

    if xz_index is not None:
        candidate_result = float(xi[xz_index])
    else:
        # Fallback search by string matching just in case
        try:
            xz_index = feature_names.index('x*z')
            candidate_result = float(xi[xz_index])
        except ValueError:
            try:
                xz_index = feature_names.index('z*x')
                candidate_result = float(xi[xz_index])
            except ValueError:
                candidate_result = 0.0

    return candidate_result

if __name__ == '__main__':
    result = compute_candidate()
    json.dump({"candidate_result": result}, open("candidate.json", "w"))