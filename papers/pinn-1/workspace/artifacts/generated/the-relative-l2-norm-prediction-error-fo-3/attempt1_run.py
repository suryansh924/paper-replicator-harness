import numpy as np
import torch
import torch.nn as nn
from scipy.special import roots_legendre
from scipy.integrate import solve_ivp
import json

torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# Step 1: Reference Data Pipeline
# Spectral Fourier method with 512 modes for Allen-Cahn
# ============================================================
N_modes = 512
L = 2.0  # domain length [-1, 1]
x_grid = np.linspace(-1, 1, N_modes, endpoint=False)
dx = L / N_modes
k = np.fft.fftfreq(N_modes, d=dx) * 2 * np.pi

def allen_cahn_rhs(t, u_hat):
    u = np.fft.ifft(u_hat).real
    u_xx_hat = -(k**2) * u_hat
    u_xx = np.fft.ifft(u_xx_hat).real
    nonlinear = -0.0001 * u_xx + 5.0 * u**3 - 5.0 * u
    return np.fft.fft(nonlinear)

u0 = x_grid**2 * np.cos(np.pi * x_grid)
u0_hat = np.fft.fft(u0)

# Integrate to t=0.1
sol1 = solve_ivp(allen_cahn_rhs, [0, 0.1], u0_hat, method='RK45',
                 rtol=1e-10, atol=1e-12, max_step=1e-4)
u_01_hat = sol1.y[:, -1]
u_01 = np.fft.ifft(u_01_hat).real

# Integrate to t=0.9
sol2 = solve_ivp(allen_cahn_rhs, [0.1, 0.9], u_01_hat, method='RK45',
                 rtol=1e-10, atol=1e-12, max_step=1e-4)
u_09_hat = sol2.y[:, -1]
u_09 = np.fft.ifft(u_09_hat).real

print("Step 1 done: reference solutions at t=0.1 and t=0.9")

# ============================================================
# Step 2: Collocation & Training Data Sampling
# Sub-sample Nn=200 points from exact solution at t=0.1
# ============================================================
Nn = 200
idx = np.random.choice(N_modes, Nn, replace=False)
x_train = x_grid[idx].copy()
u_train = u_01[idx].copy()

print("Step 2 done: sampled", Nn, "training points")

# ============================================================
# Step 3: Implicit Runge-Kutta Weights (Gauss-Legendre, q=100)
# ============================================================
q = 100
nodes, weights = roots_legendre(q)
c_gl = 0.5 * (nodes + 1.0)  # shift to [0,1]
w_gl = 0.5 * weights

# Compute A matrix via Legendre polynomial integration
# A[i,j] = integral from 0 to c_i of l_j(s) ds
# where l_j(s) = prod_{m!=j} (s - c_m)/(c_j - c_m)
# Use barycentric-like approach with polynomial evaluation

# Build A matrix using numerical quadrature on fine grid
n_quad = 2000
s_quad = np.linspace(0, 1, n_quad + 1)
ds_quad = s_quad[1] - s_quad[0]
s_mid = 0.5 * (s_quad[:-1] + s_quad[1:])

# Evaluate Lagrange basis at quadrature points
# l_j(s) = prod_{m!=j} (s - c_m) / (c_j - c_m)
# Use log-space for stability
A = np.zeros((q, q))
for j in range(q):
    # Compute l_j at all quadrature points
    log_lj = np.zeros(n_quad)
    sign_lj = np.ones(n_quad)
    for m in range(q):
        if m != j:
            diff = s_mid - c_gl[m]
            denom = c_gl[j] - c_gl[m]
            sign_lj *= np.sign(diff / denom)
            log_lj += np.log(np.abs(diff / denom) + 1e-300)
    lj_vals = sign_lj * np.exp(log_lj)
    # A[i,j] = integral from 0 to c_i of l_j(s) ds
    cumsum_lj = np.cumsum(lj_vals) * ds_quad
    for i in range(q):
        # Find how many quad points are <= c_i
        n_pts = int(c_gl[i] / ds_quad)
        n_pts = min(n_pts, n_quad)
        if n_pts > 0:
            A[i, j] = cumsum_lj[n_pts - 1]
        else:
            A[i, j] = 0.0

b_rk = w_gl.copy()
c_rk = c_gl.copy()

print("Step 3 done: computed RK tableau for q =", q)

# ============================================================
# Step 4: Neural Network Architecture
# 4 hidden layers, 200 neurons, tanh activation, q+1 outputs
# ============================================================
class PINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers):
        super(PINN, self).__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.Tanh())
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

model = PINN(1, q + 1, 200, 4)
print("Step 4 done: network created with", sum(p.numel() for p in model.parameters()), "parameters")

# ============================================================
# Step 5: Loss Function
# ============================================================
A_torch = torch.tensor(A, dtype=torch.float64)
b_torch = torch.tensor(b_rk, dtype=torch.float64)
c_torch = torch.tensor(c_rk, dtype=torch.float64)
dt = 0.8

x_train_t = torch.tensor(x_train, dtype=torch.float64).unsqueeze(1)
u_train_t = torch.tensor(u_train, dtype=torch.float64)

def compute_loss(model):
    # Interior loss: SSE_n
    x_in = x_train_t.clone().requires_grad_(True)
    out = model(x_in)  # shape: [Nn, q+1]

    # Compute u_xx for each output using autograd
    u_x = torch.autograd.grad(out, x_in, grad_outputs=torch.ones_like(out),
                              create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x_in, grad_outputs=torch.ones_like(u_x),
                               create_graph=True)[0]

    # N[u] = -0.0001*u_xx + 5*u^3 - 5*u for each of q+1 outputs
    N_u = -0.0001 * u_xx + 5.0 * out**3 - 5.0 * out  # [Nn, q+1]

    # Stage residuals: u_i^n = u^{n+c_i} + dt * sum_j a_ij * N[u^{n+c_j}]
    # For stages 1..q: residual_i = out[:, i] + dt * sum_j A[i,j] * N_u[:, j] - u_train
    # For output q+1 (u^{n+1}): residual = out[:, q] + dt * sum_j b_j * N_u[:, j] - u_train

    # Stage residuals
    # A is [q, q], N_u[:, :q] is [Nn, q]
    stage_pred = out[:, :q] + dt * (N_u[:, :q] @ A_torch.T)  # [Nn, q]
    # Note: u_i^n = u^{n+c_i} + dt * sum_j a_ij * N[u^{n+c_j}]
    # This should equal u^n (the known data)
    sse_stages = torch.sum((stage_pred - u_train_t.unsqueeze(1))**2)

    # Final output residual
    final_pred = out[:, q] + dt * (N_u[:, :q] @ b_torch)  # [Nn]
    sse_final = torch.sum((final_pred - u_train_t)**2)

    sse_n = sse_stages + sse_final

    # Boundary loss: SSE_b (periodic BC)
    x_left = torch.tensor([[-1.0]], dtype=torch.float64, requires_grad=True)
    x_right = torch.tensor([[1.0]], dtype=torch.float64, requires_grad=True)

    out_left = model(x_left)   # [1, q+1]
    out_right = model(x_right) # [1, q+1]

    # u_x at boundaries
    u_x_left = torch.autograd.grad(out_left, x_left, grad_outputs=torch.ones_like(out_left),
                                   create_graph=True)[0]
    u_x_right = torch.autograd.grad(out_right, x_right, grad_outputs=torch.ones_like(out_right),
                                    create_graph=True)[0]

    # Periodic BC for all q+1 outputs
    sse_b = torch.sum((out_left - out_right)**2) + torch.sum((u_x_left - u_x_right)**2)

    return sse_n + sse_b

print("Step 5 done: loss function defined")

# ============================================================
# Step 6: Optimizer & Training Routine
# Phase 1: Adam warm-start (5000 steps, lr=1e-3)
# Phase 2: L-BFGS-B to convergence
# ============================================================
model = model.double()

# Phase 1: Adam
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(5000):
    optimizer_adam.zero_grad()
    loss = compute_loss(model)
    loss.backward()
    optimizer_adam.step()
    if step % 1000 == 0:
        print(f"  Adam step {step}, loss = {loss.item():.6e}")

print("Adam warm-start done")

# Phase 2: L-BFGS
optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=50000,
                                     tolerance_grad=1e-16, tolerance_change=1e-16,
                                     history_size=50, line_search_fn='strong_wolfe')

def closure():
    optimizer_lbfgs.zero_grad()
    loss = compute_loss(model)
    loss.backward()
    return loss

# Run L-BFGS in chunks to stay within time budget
for lbfgs_iter in range(5):
    loss = optimizer_lbfgs.step(closure)
    print(f"  L-BFGS iter {lbfgs_iter}, loss = {loss.item():.6e}")
    if loss.item() < 1e-12:
        break

print("Step 6 done: training complete")

# ============================================================
# Step 7: Error Evaluation
# Relative L2-norm error between predicted u^{n+1} and exact at t=0.9
# ============================================================
model.eval()
with torch.no_grad():
    x_eval = torch.tensor(x_grid, dtype=torch.float64).unsqueeze(1)
    out_eval = model(x_eval)
    u_pred = out_eval[:, q].numpy()  # u^{n+1} prediction

u_exact = u_09
rel_l2_error = np.sqrt(np.sum((u_pred - u_exact)**2) / np.sum(u_exact**2))

print(f"Step 7 done: relative L2 error = {rel_l2_error:.6f}")
print(f"Target: 0.00699")

candidate_result = float(rel_l2_error)
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
print(f"Written candidate.json with value {candidate_result}")