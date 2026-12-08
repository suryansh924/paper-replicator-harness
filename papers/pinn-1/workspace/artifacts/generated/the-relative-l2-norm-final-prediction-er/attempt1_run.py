import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
from scipy.linalg import solve
import json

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

# Gauss-Legendre nodes and weights on [0,1]
from numpy.polynomial.legendre import leggauss
nodes_ref, weights_ref = leggauss(q)
c_rk = 0.5 * (nodes_ref + 1.0)
w_rk = 0.5 * weights_ref

# Vandermonde system for a_ij: sum_j a_ij c_j^{k-1} = c_i^k / k
V = np.vander(c_rk, N=q, increasing=True).T  # shape (q, q)
rhs_mat = np.zeros((q, q))
for k in range(1, q + 1):
    rhs_mat[k - 1, :] = c_rk ** k / k
A_rk = solve(V, rhs_mat)
b_rk = w_rk.copy()

# Precompute weighted A: dt * diag(b) @ A
bA = dt * (b_rk[:, None] * A_rk)  # shape (q, q)

# Convert to torch tensors
c_t = torch.tensor(c_rk, dtype=torch.float64)
bA_t = torch.tensor(bA, dtype=torch.float64)
b_t = torch.tensor(dt * b_rk, dtype=torch.float64)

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

    # RK residuals
    # res_i = u_i - dt*sum_j a_ij N_j  (for i=1..q)
    res_stages = u_stages - dt * (N_stages @ A_rk.T)  # (Nn, q)
    # res_{q+1} = u_{q+1} - dt*sum_j b_j N_j
    res_final = u_final - (N_stages @ (dt * b_rk).reshape(-1, 1))  # (Nn, 1)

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
# Adam warm-start: 5000 steps at lr=1e-3
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(5000):
    optimizer_adam.zero_grad()
    loss = compute_loss()
    loss.backward()
    optimizer_adam.step()
    if step % 1000 == 0:
        print(f"Adam step {step}, loss = {loss.item():.6e}")

# L-BFGS
optimizer_lbfgs = torch.optim.LBFGS(model.parameters(),
    lr=1.0, max_iter=50, max_eval=60,
    history_size=50, tolerance_grad=1e-8,
    tolerance_change=1e-10, line_search_fn="strong_wolfe")

lbfgs_steps = [0]
def closure():
    optimizer_lbfgs.zero_grad()
    loss = compute_loss()
    loss.backward()
    lbfgs_steps[0] += 1
    return loss

for it in range(1000):
    optimizer_lbfgs.step(closure)
    if lbfgs_steps[0] >= 50000:
        break
    if it % 50 == 0:
        with torch.no_grad():
            loss_val = compute_loss()
        print(f"L-BFGS outer iter {it}, total steps {lbfgs_steps[0]}, loss = {loss_val.item():.6e}")
        if loss_val.item() < 1e-12:
            break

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