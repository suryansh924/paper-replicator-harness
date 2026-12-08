import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
from numpy.polynomial.legendre import leggauss
import json
import time

torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# Step 1: Data Generation - Solve Burgers' equation numerically
# ============================================================
nu = 0.01 / np.pi
Nx = 512
x_grid = np.linspace(-1, 1, Nx, endpoint=False)
dx = 2.0 / Nx

def u0(x):
    return -np.sin(np.pi * x)

def rhs(t, u):
    u_p = np.roll(u, -1)
    u_m = np.roll(u, 1)
    u_x = (u_p - u_m) / (2.0 * dx)
    u_xx = (u_p - 2.0 * u + u_m) / (dx * dx)
    return -u * u_x + nu * u_xx

u_init = u0(x_grid)
sol = solve_ivp(rhs, [0, 1.0], u_init, method='RK45',
                rtol=1e-10, atol=1e-12, t_eval=[0.1, 0.9],
                max_step=0.005)
u_exact_01 = sol.y[:, 0]
u_exact_09 = sol.y[:, 1]

# Sample Nn = 250 initial data points at t = 0.1
Nn = 250
idx = np.random.choice(Nx, Nn, replace=False)
x_data = x_grid[idx]
u_data = u_exact_01[idx]

# ============================================================
# Step 2: Runge-Kutta & Butcher Tableau Setup (q=500 Gauss-Legendre)
# ============================================================
q = 500
dt = 0.8

nodes_ref, weights_ref = leggauss(q)
c_rk = 0.5 * (nodes_ref + 1.0)
w_rk = 0.5 * weights_ref

# Compute barycentric weights for Gauss-Legendre nodes
bary_w = np.ones(q)
for j in range(q):
    diffs = c_rk[j] - np.delete(c_rk, j)
    bary_w[j] = 1.0 / np.prod(diffs)

# Compute A matrix using Gauss-Legendre quadrature on [0, c_i]
n_quad = q + 10
nodes_q, weights_q = leggauss(n_quad)

A_rk = np.zeros((q, q))
for i in range(q):
    s_pts = 0.5 * c_rk[i] * (nodes_q + 1.0)
    w_pts = 0.5 * c_rk[i] * weights_q
    diff_mat = s_pts[:, None] - c_rk[None, :]
    bary_terms = bary_w[None, :] / diff_mat
    bary_sum = np.sum(bary_terms, axis=1, keepdims=True)
    L_vals = bary_terms / bary_sum
    A_rk[i, :] = np.sum(w_pts[:, None] * L_vals, axis=0)

b_rk = w_rk.copy()

# Convert to torch tensors
A_rk_t = torch.tensor(A_rk, dtype=torch.float64)
b_rk_t = torch.tensor(dt * b_rk, dtype=torch.float64).reshape(-1, 1)

# Data tensors
x_data_t = torch.tensor(x_data, dtype=torch.float64).reshape(-1, 1)
u_data_t = torch.tensor(u_data, dtype=torch.float64).reshape(-1, 1)
x_bc_t = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)

# ============================================================
# Step 3: Neural Network Construction
# ============================================================
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.Linear(1, 50), nn.Tanh()]
        for _ in range(3):
            layers.append(nn.Linear(50, 50))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(50, q + 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

model = PINN().double()

# Initialize last layer to approximate initial condition
with torch.no_grad():
    last_layer = model.net[-1]
    last_layer.weight.zero_()
    last_layer.bias.copy_(torch.tensor(u_data.mean(), dtype=torch.float64).expand(q + 1))

# ============================================================
# Step 4: Physics-Informed Loss Function
# ============================================================
def compute_loss():
    x_in = x_data_t.clone().requires_grad_(True)
    out = model(x_in)  # (Nn, q+1)

    # First spatial derivative
    grad_out = torch.autograd.grad(out, x_in,
        grad_outputs=torch.ones_like(out),
        create_graph=True, retain_graph=True)[0]

    # Second spatial derivative
    grad2_out = torch.autograd.grad(grad_out, x_in,
        grad_outputs=torch.ones_like(grad_out),
        create_graph=True, retain_graph=True)[0]

    u_stages = out[:, :q]       # (Nn, q)
    u_final = out[:, q:q+1]     # (Nn, 1)
    ux_stages = grad_out[:, :q]
    uxx_stages = grad2_out[:, :q]

    # Nonlinear operator: N[u] = u*u_x - nu*u_xx
    N_stages = u_stages * ux_stages - nu * uxx_stages  # (Nn, q)

    # RK residuals: u_i^n = u^{n+c_i} + dt * sum_j a_ij * N[u^{n+c_j}]
    # So: u^{n+c_i} = u_i^n - dt * sum_j a_ij * N[u^{n+c_j}]
    # The residual u_i^n should equal u_data (initial condition)
    res_stages = u_stages - dt * (N_stages @ A_rk_t.T)  # (Nn, q)
    res_final = u_final - (N_stages @ b_rk_t)  # (Nn, 1)

    # SSE_n: all residuals should match u_data
    diff = torch.cat([res_stages, res_final], dim=1) - u_data_t  # (Nn, q+1)
    SSE_n = torch.sum(diff ** 2)

    # SSE_b: boundary conditions (u=0 at x=-1 and x=1)
    out_bc = model(x_bc_t)  # (2, q+1)
    SSE_b = torch.sum(out_bc ** 2)

    return SSE_n + SSE_b

# ============================================================
# Step 5: Optimizer & Training Loop
# ============================================================
t_global_start = time.time()

# Adam warm-start: 5000 steps at lr=1e-3
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(5000):
    optimizer_adam.zero_grad()
    loss = compute_loss()
    loss.backward()
    optimizer_adam.step()
    if step % 1000 == 0:
        print(f"Adam step {step}, loss = {loss.item():.6e}")

# L-BFGS with more aggressive settings
optimizer_lbfgs = torch.optim.LBFGS(model.parameters(),
    lr=1.0, max_iter=20, max_eval=25,
    history_size=20, tolerance_grad=1e-9,
    tolerance_change=1e-11, line_search_fn="strong_wolfe")

lbfgs_steps = [0]
def closure():
    optimizer_lbfgs.zero_grad()
    loss = compute_loss()
    loss.backward()
    lbfgs_steps[0] += 1
    return loss

prev_loss = float('inf')
stagnation_count = 0

for it in range(2000):
    elapsed = time.time() - t_global_start
    if elapsed > 170:
        print(f"Time limit approaching ({elapsed:.1f}s), stopping L-BFGS.")
        break
    if lbfgs_steps[0] >= 50000:
        break
    
    optimizer_lbfgs.step(closure)
    
    if it % 20 == 0:
        elapsed = time.time() - t_global_start
        with torch.enable_grad():
            loss_val = compute_loss()
        cur_loss = loss_val.item()
        print(f"L-BFGS outer iter {it}, total steps {lbfgs_steps[0]}, loss = {cur_loss:.6e}, time = {elapsed:.1f}s")
        
        if cur_loss < 1e-10:
            print("Converged!")
            break
        
        # Check stagnation and restart if needed
        if abs(prev_loss - cur_loss) / max(prev_loss, 1e-15) < 1e-6:
            stagnation_count += 1
        else:
            stagnation_count = 0
        
        if stagnation_count > 5:
            print("Stagnation detected, restarting L-BFGS with smaller lr")
            optimizer_lbfgs = torch.optim.LBFGS(model.parameters(),
                lr=0.5, max_iter=20, max_eval=25,
                history_size=20, tolerance_grad=1e-9,
                tolerance_change=1e-11, line_search_fn="strong_wolfe")
            stagnation_count = 0
        
        prev_loss = cur_loss

# ============================================================
# Step 6: Evaluation
# ============================================================
x_eval = torch.tensor(x_grid, dtype=torch.float64).reshape(-1, 1)
with torch.no_grad():
    out_eval = model(x_eval)
    u_pred_09 = out_eval[:, q].numpy()

rel_l2 = np.sqrt(np.sum((u_pred_09 - u_exact_09) ** 2) / np.sum(u_exact_09 ** 2))
print(f"Relative L2 error: {rel_l2:.8e}")

candidate_result = float(rel_l2)
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))