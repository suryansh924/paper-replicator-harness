import json
import numpy as np
from scipy.integrate import solve_ivp

sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0 = np.array([-8.0, 7.0, 27.0])

t_start = 0.0
t_end = 25.0
dt = 0.001
t_eval = np.arange(t_start, t_end, dt)

def lorenz_rhs(t, state):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sol = solve_ivp(lorenz_rhs, [t_start, t_end], x0, t_eval=t_eval, method='RK45')
X_traj = sol.y.T 

m = X_traj.shape[0]
X_dt = np.zeros_like(X_traj)
for i in range(m):
    X_dt[i] = lorenz_rhs(t_eval[i], X_traj[i])

X = X_traj
X_dot = X_dt

def polynomial_library(X, max_degree=5):
    n_samples, n_features = X.shape
    lib = [np.ones((n_samples, 1))]
    
    for degree in range(1, max_degree + 1):
        def get_combinations(n, d):
            if d == 0:
                yield (0,) * n
            elif n == 1:
                yield (d,)
            else:
                for i in range(d + 1):
                    for rest in get_combinations(n - 1, d - i):
                        yield (i,) + rest
                        
        for combo in get_combinations(n_features, degree):
            term = np.prod(X ** combo, axis=1, keepdims=True)
            lib.append(term)
            
    return np.hstack(lib)

Theta = polynomial_library(X, max_degree=5)

def sparsify_dynamics(Theta, X_dot, lambda_val):
    n_states = X_dot.shape[1]
    n_terms = Theta.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for iter in range(10):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0.0
        for ind in range(n_states):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
    return Xi

lambda_val = 0.05
Xi = sparsify_dynamics(Theta, X_dot, lambda_val)

feature_names = ['1']
n_features = 3
def get_feature_names(n, d_max):
    names = ['1']
    for deg in range(1, d_max + 1):
        def get_combos(n, d):
            if d == 0:
                yield (0,) * n
            elif n == 1:
                yield (d,)
            else:
                for i in range(d + 1):
                    for rest in get_combos(n - 1, d - i):
                        yield (i,) + rest
        for combo in get_combos(n, deg):
            s = []
            vars_list = ['x', 'y', 'z']
            for v_idx, power in enumerate(combo):
                if power == 1:
                    s.append(vars_list[v_idx])
                elif power > 1:
                    s.append(f"{vars_list[v_idx]}^{power}")
            names.append("*".join(s))
    return names

all_names = get_feature_names(3, 5)

y_coeff_idx = all_names.index('y')
candidate_result = float(Xi[y_coeff_idx, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))