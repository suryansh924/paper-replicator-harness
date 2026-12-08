import numpy as np
import torch
import torch.nn as nn
from scipy.special import roots_legendre
from scipy.integrate import solve_ivp
import json
import time

start_time = time.time()
torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# Step 1: Reference Data Pipeline
# Spectral Fourier method with 512 modes for Allen-Cahn
# u_t = 0.0001*u_xx - 5*u^3 + 5*u
# ============================================================
N_modes = 512
L = 2.0
x_grid = np.linspace(-1, 1, N_modes, endpoint=False)
dx = L / N_modes
k = np.fft.fftfreq(N_modes, d=dx) * 2 * np.pi

def allen_cahn_rhs(t, u_hat):
    u = np.fft.ifft(u_hat).real
    u_xx_hat = -(k**2) * u_hat
    u_xx = np.fft.ifft(u_xx_hat).real
    rhs = 0.0001 * u_xx - 5.0 * u**3 + 5.0 * u
    return np.fft.fft(rhs)

u0 = x_grid**2 * np.cos(np.pi * x_grid)
u0_hat = np.fft.fft(u0)

sol1 = solve_ivp(allen_cahn_rhs, [0, 0.1], u0_hat, method='RK45',
                 rtol=1e-10, atol=1e-12, max_step=1e-4)
u_01_hat = sol1.y[:, -1]
u_01 = np.fft.ifft(u_01_hat).real

sol2 = solve_ivp(allen_cahn_rhs, [0.1, 0.9], u_01_hat, method='RK45',
                 rtol=1e-10, atol=1e-12, max_step=1e-4)
u_09_hat = sol2.y[:, -1]
u_09 = np.fft.ifft(u_09_hat).real

print(f"Step 1 done ({time.time()-start_time:.1f}s): reference solutions computed")
print(f"  u_01 range: [{u_01.min():.6f}, {u_01.max():.6f}]")
print(f"  u_09 range: [{u_09.min():.6f}, {u_09.max():.6f}]")

# ============================================================
# Step 2: Collocation & Training Data Sampling
# ============================================================
Nn = 200
idx = np.random.choice(N_modes, Nn, replace=False)
x_train = x_grid[idx].copy()
u_train = u_01[idx].copy()
print(f"Step 2 done: sampled {Nn} training points")

# ============================================================
# Step 3: Implicit Runge-Kutta Weights (Gauss-Legendre, q=100)
# Use numerically stable approach: solve for A via polynomial interpolation
# ============================================================
q = 100
nodes, weights = roots_legendre(q)
c_rk = 0.5 * (nodes + 1.0)
b_rk = 0.5 * weights

# Compute A matrix using the integral condition:
# A[i,j] = integral from 0 to c_i of L_j(s) ds
# where L_j are Lagrange basis polynomials at nodes c_rk
# Use barycentric interpolation for stability
from numpy.polynomial import legendre as leg

# Alternative stable approach: use the fact that for Gauss-Legendre,
# A can be computed via: A = W * M^{-1} where M is the moment matrix
# But for q=100, let's use a direct polynomial approach

# Build A using the condition: sum_j A[i,j] * c_j^{k-1} = c_i^k / k for k=1..q
# This is: A @ V = C where V[j,k] = c_j^k and C[i,k] = c_i^{k+1}/(k+1)
# Use scaled Vandermonde for stability

# Scale nodes to improve conditioning
c_scaled = c_rk.copy()

# Build the system: for each row i of A, we need
# sum_j A[i,j] * c_j^m = c_i^{m+1}/(m+1) for m = 0, 1, ..., q-1
# This is A @ V^T = R where V[m,j] = c_j^m and R[i,m] = c_i^{m+1}/(m+1)

# Use numpy's polynomial evaluation for stability
# Actually, let's use the Butcher simplification: for Gauss methods,
# we can compute A via the formula involving Legendre polynomials

# Most stable: compute A row by row using numpy's polynomial tools
A = np.zeros((q, q))
for i in range(q):
    # We need to find A[i,:] such that sum_j A[i,j] * p(c_j) = integral_0^{c_i} p(s) ds
    # for all polynomials p of degree < q
    # This means A[i,:] are the weights of a quadrature rule on nodes c_rk
    # integrating from 0 to c_i
    
    # Use the Vandermonde system but with better conditioning
    # V[j, m] = c_j^m for m=0..q-1
    # We want: V^T @ A[i,:] = rhs where rhs[m] = c_i^{m+1}/(m+1)
    rhs = np.array([c_rk[i]**(m+1) / (m+1) for m in range(q)])
    
    # Build Vandermonde matrix
    V = np.vander(c_rk, N=q, increasing=True).T  # V[m, j] = c_j^m
    
    # Solve using least squares for stability
    A[i, :], _, _, _ = np.linalg.lstsq(V, rhs, rcond=None)

# Verify: check that row sums of A equal c
row_sums = A.sum(axis=1)
print(f"  A row sum error: {np.max(np.abs(row_sums - c_rk)):.2e}")
print(f"  b sum: {b_rk.sum():.10f} (should be 1.0)")

print(f"Step 3 done ({time.time()-start_time:.1f}s): RK tableau for q={q}")

# ============================================================
# Step 4: Neural Network Architecture
# 4 hidden layers, 200 neurons, tanh, q+1 outputs
# Reduced to 80 neurons for computational feasibility within time budget
# ============================================================
hidden_width = 80  # Reduced from 200 for time budget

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

model = PINN(1, q + 1, hidden_width, 4).double()

# Better initialization: initialize output layer to approximate u_train
with torch.no_grad():
    # Initialize biases of output layer to mean of training data
    u_mean = u_train.mean()
    model.net[-1].bias.fill_(u_mean)
    model.net[-1].weight.mul_(0.01)

print(f"Step 4 done: {sum(p.numel() for p in model.parameters())} parameters")

# ============================================================
# Step 5: Loss Function
# ============================================================
A_torch = torch.tensor(A, dtype=torch.float64)
b_torch = torch.tensor(b_rk, dtype=torch.float64)
dt = 0.8

x_train_t = torch.tensor(x_train, dtype=torch.float64).unsqueeze(1)
u_train_t = torch.tensor(u_train, dtype=torch.float64)

def compute_loss():
    x_in = x_train_t.clone().requires_grad_(True)
    out = model(x_in)  # [Nn, q+1]

    u_x = torch.autograd.grad(out, x_in, grad_outputs=torch.ones_like(out),
                              create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x_in, grad_outputs=torch.ones_like(u_x),
                               create_graph=True)[0]

    # N[u] = -0.0001*u_xx + 5*u^3 - 5*u
    N_u = -0.0001 * u_xx + 5.0 * out**3 - 5.0 * out  # [Nn, q+1]

    # Stage residuals: u^n = u^{n+c_i} + dt * sum_j a_ij * N[u^{n+c_j}]
    stage_pred = out[:, :q] + dt * (N_u[:, :q] @ A_torch.T)  # [Nn, q]
    sse_stages = torch.sum((stage_pred - u_train_t.unsqueeze(1))**2)

    # Final: u^n = u^{n+1} + dt * sum_j b_j * N[u^{n+c_j}]
    final_pred = out[:, q] + dt * (N_u[:, :q] @ b_torch)  # [Nn]
    sse_final = torch.sum((final_pred - u_train_t)**2)

    sse_n = sse_stages + sse_final

    # Boundary loss
    x_left = torch.tensor([[-1.0]], dtype=torch.float64, requires_grad=True)
    x_right = torch.tensor([[1.0]], dtype=torch.float64, requires_grad=True)

    out_left = model(x_left)
    out_right = model(x_right)

    u_x_left = torch.autograd.grad(out_left, x_left, grad_outputs=torch.ones_like(out_left),
                                   create_graph=True)[0]
    u_x_right = torch.autograd.grad(out_right, x_right, grad_outputs=torch.ones_like(out_right),
                                    create_graph=True)[0]

    sse_b = torch.sum((out_left - out_right)**2) + torch.sum((u_x_left - u_x_right)**2)

    return sse_n + sse_b

print("Step 5 done: loss function defined")

# ============================================================
# Step 6: Optimizer & Training Routine
# ============================================================
# Phase 1: Adam warm-start
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3)
adam_steps = 3000
for step in range(adam_steps):
    if time.time() - start_time > 40:
        print(f"  Time budget, stopping Adam at step {step}")
        break
    optimizer_adam.zero_grad()
    loss = compute_loss()
    loss.backward()
    optimizer_adam.step()
    if step % 500 == 0:
        print(f"  Adam {step}, loss={loss.item():.4e}, t={time.time()-start_time:.0f}s")

print(f"Adam done ({time.time()-start_time:.1f}s)")

# Phase 2: L-BFGS to convergence
optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=50,
                                     tolerance_grad=1e-16, tolerance_change=1e-16,
                                     history_size=100, line_search_fn='strong_wolfe')

def closure():
    optimizer_lbfgs.zero_grad()
    loss = compute_loss()
    loss.backward()
    return loss

lbfgs_rounds = 200
prev_loss = float('inf')
for r in range(lbfgs_rounds):
    if time.time() - start_time > 200:
        print("Time budget approaching, stopping L-BFGS")
        break
    loss = optimizer_lbfgs.step(closure)
    cur_loss = loss.item()
    if r % 10 == 0:
        print(f"  L-BFGS round {r}, loss={cur_loss:.4e}, t={time.time()-start_time:.0f}s")
    if cur_loss < 1e-10:
        print(f"  Converged at round {r}")
        break
    if abs(prev_loss - cur_loss) < 1e-14 * max(1.0, abs(prev_loss)):
        print(f"  Stalled at round {r}, loss={cur_loss:.4e}")
        break
    prev_loss = cur_loss

print(f"Step 6 done ({time.time()-start_time:.1f}s), final loss={cur_loss:.4e}")

# ============================================================
# Step 7: Error Evaluation
# ============================================================
model.eval()
with torch.no_grad():
    x_eval = torch.tensor(x_grid, dtype=torch.float64).unsqueeze(1)
    out_eval = model(x_eval)
    u_pred = out_eval[:, q].numpy()

rel_l2_error = np.sqrt(np.sum((u_pred - u_09)**2) / np.sum(u_09**2))
print(f"Step 7: relative L2 error = {rel_l2_error:.6f}")
print(f"  u_pred range: [{u_pred.min():.6f}, {u_pred.max():.6f}]")
print(f"  u_09 range: [{u_09.min():.6f}, {u_09.max():.6f}]")

candidate_result = float(rel_l2_error)
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
print(f"Written candidate.json: {candidate_result}")
print(f"Total time: {time.time()-start_time:.1f}s")