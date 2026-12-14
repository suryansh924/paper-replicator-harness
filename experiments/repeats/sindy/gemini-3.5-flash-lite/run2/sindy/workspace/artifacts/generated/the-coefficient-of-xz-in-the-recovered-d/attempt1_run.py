import numpy as np
import json
import csv

# Step 1: Data loading module
def load_data(filename='data.csv'):
    t = []
    X = []
    dX = []
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            t.append(float(row['t']))
            X.append([float(row['x']), float(row['y']), float(row['z'])])
            dX.append([float(row['dx']), float(row['dy']), float(row['dz'])])
    return np.array(t), np.array(X), np.array(dX)

# Step 2: Library construction function (polynomial up to 5th order)
def build_library(X):
    n_samples, n_features = X.shape
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    
    library = [np.ones(n_samples)]
    feature_names = ['1']
    
    # Linear
    for i in range(n_features):
        library.append(X[:, i])
    feature_names.extend(['x', 'y', 'z'])
    
    # Quadratic
    for i in range(n_features):
        for j in range(i, n_features):
            library.append(X[:, i] * X[:, j])
            feature_names.append(f"{['x','y','z'][i]}{['x','y','z'][j]}")
            
    # Cubic
    for i in range(n_features):
        for j in range(i, n_features):
            for k in range(j, n_features):
                library.append(X[:, i] * X[:, j] * X[:, k])
                feature_names.append(f"{['x','y','z'][i]}{['x','y','z'][j]}{['x','y','z'][k]}")
                
    # Quartic
    for i in range(n_features):
        for j in range(i, n_features):
            for k in range(j, n_features):
                for l in range(k, n_features):
                    library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l])
                    feature_names.append(f"{['x','y','z'][i]}{['x','y','z'][j]}{['x','y','z'][k]}{['x','y','z'][l]}")
                    
    # Quintic
    for i in range(n_features):
        for j in range(i, n_features):
            for k in range(j, n_features):
                for l in range(k, n_features):
                    for m in range(l, n_features):
                        library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l] * X[:, m])
                        feature_names.append(f"{['x','y','z'][i]}{['x','y','z'][j]}{['x','y','z'][k]}{['x','y','z'][l]}{['x','y','z'][m]}")
                        
    Theta = np.column_stack(library)
    return Theta, feature_names

# Step 3: Sequential thresholded least-squares sparse regression solver
def sparsify_dynamics(Theta, dX, lambda_val=0.1, max_iter=10, tol=1e-5):
    n_samples, n_terms = Theta.shape
    n_states = dX.shape[1]
    
    Xi = np.linalg.lstsq(Theta, dX, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        
        for ind in range(n_states):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], dX[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

# Step 4: Extract and output the coefficient corresponding to the xz term in the recovered dy/dt equation
def main():
    t, X, dX = load_data('data.csv')
    Theta, feature_names = build_library(X)
    Xi = sparsify_dynamics(Theta, dX, lambda_val=0.1)
    
    # Find the index of 'xz' in feature_names
    try:
        xz_index = feature_names.index('xz')
    except ValueError:
        # Depending on sorting/generation order, check alternative string representation
        try:
            xz_index = feature_names.index('zx')
        except ValueError:
            raise RuntimeError("Term 'xz' not found in library feature names.")
            
    # dy/dt is the second row of dX (index 1), so second column of Xi (index 1)
    dy_Xi = Xi[:, 1]
    xz_coef = float(dy_Xi[xz_index])
    
    output = {"candidate_result": xz_coef}
    with open("candidate.json", "w") as f:
        json.dump(output, f)

if __name__ == '__main__':
    main()