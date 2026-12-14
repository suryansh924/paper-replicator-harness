import numpy as np
import csv
import json

def load_data():
    t_list = []
    x_list = []
    y_list = []
    z_list = []
    dx_list = []
    dy_list = []
    dz_list = []
    
    with open('data.csv', 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_list.append(float(row['t']))
            x_list.append(float(row['x']))
            y_list.append(float(row['y']))
            z_list.append(float(row['z']))
            dx_list.append(float(row['dx']))
            dy_list.append(float(row['dy']))
            dz_list.append(float(row['dz']))
            
    X = np.column_stack([x_list, y_list, z_list])
    dX = np.column_stack([dx_list, dy_list, dz_list])
    return X, dX

def build_library(X):
    m, n = X.shape
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    
    library_columns = [np.ones(m)]
    
    # Degree 1
    for i in range(n):
        library_columns.append(X[:, i])
        
    # Degree 2
    for i in range(n):
        for j in range(i, n):
            library_columns.append(X[:, i] * X[:, j])
            
    # Degree 3
    for i in range(n):
        for j in range(i, n):
            for k in range(j, n):
                library_columns.append(X[:, i] * X[:, j] * X[:, k])
                
    # Degree 4
    for i in range(n):
        for j in range(i, n):
            for k in range(j, n):
                for l in range(k, n):
                    library_columns.append(X[:, i] * X[:, j] * X[:, k] * X[:, l])
                    
    # Degree 5
    for i in range(n):
        for j in range(i, n):
            for k in range(j, n):
                for l in range(k, n):
                    for p in range(l, n):
                        library_columns.append(X[:, i] * X[:, j] * X[:, k] * X[:, l] * X[:, p])
                        
    Theta = np.column_stack(library_columns)
    
    # Generate labels to identify the row corresponding to 'x'
    # Order of features matches the loop construction above:
    labels = ['1']
    for i in ['x', 'y', 'z']:
        labels.append(i)
    for i in ['x', 'y', 'z']:
        for j in ['x', 'y', 'z']:
            if 'xyz'.index(j) >= 'xyz'.index(i):
                labels.append(i + j)
    for i in ['x', 'y', 'z']:
        for j in ['x', 'y', 'z']:
            for k in ['x', 'y', 'z']:
                if 'xyz'.index(k) >= 'xyz'.index(j) >= 'xyz'.index(i):
                    labels.append(i + j + k)
    for i in ['x', 'y', 'z']:
        for j in ['x', 'y', 'z']:
            for k in ['x', 'y', 'z']:
                for l in ['x', 'y', 'z']:
                    if 'xyz'.index(l) >= 'xyz'.index(k) >= 'xyz'.index(j) >= 'xyz'.index(i):
                        labels.append(i + j + k + l)
    for i in ['x', 'y', 'z']:
        for j in ['x', 'y', 'z']:
            for k in ['x', 'y', 'z']:
                for l in ['x', 'y', 'z']:
                    for p in ['x', 'y', 'z']:
                        if 'xyz'.index(p) >= 'xyz'.index(l) >= 'xyz'.index(k) >= 'xyz'.index(j) >= 'xyz'.index(i):
                            labels.append(i + j + k + l + p)
                            
    return Theta, labels

def sparse_regression(Theta, dX, lambda_val=0.1, max_iter=10, tol=1e-5):
    n_samples, n_features = Theta.shape
    Xi = np.linalg.lstsq(Theta, dX, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        
        for ind in range(dX.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], dX[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

def extract_scalar(Xi, labels):
    x_idx = labels.index('x')
    val = Xi[x_idx, 0]
    return float(val)

def main():
    X, dX = load_data()
    Theta, labels = build_library(X)
    Xi = sparse_regression(Theta, dX, lambda_val=0.05)
    candidate_result = extract_scalar(Xi, labels)
    
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))

if __name__ == "__main__":
    main()