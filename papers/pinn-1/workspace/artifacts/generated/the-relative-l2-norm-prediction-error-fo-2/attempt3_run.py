import numpy as np
import torch
import torch.nn as nn
import json
import time

torch.manual_seed(1234)
np.random.seed(1234)

start_time = time.time()

# ============================================================
# Step 1: High-Resolution Reference Data Generation
# Fourier spectral solver for NLS: i h_t + 0.5 h_xx + |h|^2 h = 0
# x in [-5,5], t in [0, pi/2], h(0,x) = 2 sech(x)
# Using Strang splitting: linear part exact in Fourier, nonlinear via RK4
# 256 Fourier modes, dt = (pi/2)*1e-6
# ============================================================
N_modes = 256
L = 10.0
x = np.linspace(-5, 5, N_modes, endpoint=False)
dx = L / N_modes
T_end = np.pi / 2.0
dt_ref = T_end * 1e-6
N_steps = int(round(T_end / dt_ref))

h0 = 2.0 / np.cosh(x)
h_hat = np.fft.fft(h0)

k = np.fft.fftfreq(N_modes, d=dx) * 2 * np.pi
k2 = k ** 2

# Linear propagator for half step (Strang splitting)
lin_half = np.exp(-0.25j * k2 * dt_ref)

def nonlinear_rhs(h_hat_in):
    """Compute FFT of i*|h|^2*h in Fourier space"""
    h_phys = np.fft.ifft(h_hat_in)
    nl = 1j * np.abs(h_phys) ** 2 * h_phys
    return np.fft.fft(nl)

# Store snapshots at evenly spaced times
N_t_test = 50
N_x_test = 256
snap_indices = np.unique(np.linspace(0, N_steps, N_t_test, dtype=int))
snap_set = set(snap_indices.tolist())
snapshots = {}

# Save initial condition
if 0 in snap_set:
    snapshots[0] = np.fft.ifft(h_hat).copy()

# Strang splitting with RK4 for nonlinear part
for step in range(1, N_steps + 1):
    # Half linear step
    h_hat = h_hat * lin_half
    # Full nonlinear step via RK4
    k1 = nonlinear_rhs(h_hat)
    k2 = nonlinear_rhs(h_hat + 0.5 * dt_ref * k1)
    k3 = nonlinear_rhs(h_hat + 0.5 * dt_ref * k2)
    k4 = nonlinear_rhs(h_hat + dt_ref * k3)
    h_hat = h_hat + (dt_ref / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    # Half linear step
    h_hat = h_hat * lin_half

    if step in snap_set:
        snapshots[step] = np.fft.ifft(h_hat).copy()

# Build reference array
t_test = np.linspace(0, T_end, N_t_test)
x_test = np.linspace(-5, 5, N_x_test, endpoint=False)
h_ref = np.zeros((N_t_test, N_x_test), dtype=complex)
for i, si in enumerate(snap_indices):
    h_ref[i, :] = snapshots[si]

print(f"Reference solution generated. Max |h| = {np.max(np.abs(h_ref)):.4f}")
print(f"Time elapsed: {time.time()-start_time:.1f}s")

# ============================================================
# Step 2: Sampling Datasets
# ============================================================
N0 = 50
Nb = 50
Nf = 20000

# Initial condition points: x0 sampled from [-5, 5]
x0_pts = np.random.uniform(-5, 5, (N0, 1))
t0_pts = np.zeros((N0, 1))
h0_vals = 2.0 / np.cosh(x0_pts)  # real-valued initial condition

# Boundary points: tb sampled from [0, pi/2]
tb_pts = np.random.uniform(0, T_end, (Nb, 1))

# Interior collocation points via LHS
def lhs_2d(n, bounds):
    """Latin Hypercube Sampling in 2D"""
    result = np.zeros((n, 2))
    for d in range(2):
        perm = np.random.permutation(n)
        u = np.random.uniform(0, 1, n)
        result[:, d] = (perm + u) / n
        result[:, d] = bounds[d][0] + result[:, d] * (bounds[d][1] - bounds[d][0])
    return result

tf_xf = lhs_2d(Nf, [(0, T_end), (-5, 5)])
tf_pts = tf_xf[:, 0:1]
xf_pts = tf_xf[:, 1:2]

# Convert to torch tensors
t0_t = torch.tensor(t0_pts, dtype=torch.float32)
x0_t = torch.tensor(x0_pts, dtype=torch.float32)
h0_u = torch.tensor(h0_vals.real, dtype=torch.float32)
h0_v = torch.tensor(h0_vals.imag, dtype=torch.float32)

tb_t = torch.tensor(tb_pts, dtype=torch.float32)

tf_t = torch.tensor(tf_pts, dtype=torch.float32)
xf_t = torch.tensor(xf_pts, dtype=torch.float32)

# ============================================================
# Step 3: Neural Network Construction
# 5 hidden layers, 100 neurons each, tanh activation
# Input: (t, x), Output: (u, v)
# ============================================================
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        layers = []
        layers.append(nn.Linear(2, 100))
        layers.append(nn.Tanh())
        for _ in range(4):
            layers.append(nn.Linear(100, 100))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(100, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, t, x):
        inp = torch.cat([t, x], dim=1)
        out = self.net(inp)
        return out[:, 0:1], out[:, 1:2]

model = PINN()

# ============================================================
# Step 4: Automatic Differentiation & Loss Function
# ============================================================
def compute_loss(model, t0_t, x0_t, h0_u, h0_v, tb_t, tf_t, xf_t):
    # MSE_0: initial condition
    u0, v0 = model(t0_t, x0_t)
    mse0 = torch.mean((u0 - h0_u)**2 + (v0 - h0_v)**2)

    # MSE_b: periodic boundary conditions
    x_lb = torch.full_like(tb_t, -5.0)
    x_ub = torch.full_like(tb_t, 5.0)

    # h(t, -5) and h(t, 5)
    u_lb, v_lb = model(tb_t, x_lb)
    u_ub, v_ub = model(tb_t, x_ub)

    # h_x(t, -5) and h_x(t, 5)
    x_lb_g = x_lb.clone().requires_grad_(True)
    x_ub_g = x_ub.clone().requires_grad_(True)
    t_lb_g = tb_t.clone().requires_grad_(True)
    t_ub_g = tb_t.clone().requires_grad_(True)

    u_lb_g, v_lb_g = model(t_lb_g, x_lb_g)
    u_ub_g, v_ub_g = model(t_ub_g, x_ub_g)

    du_lb = torch.autograd.grad(u_lb_g, x_lb_g, grad_outputs=torch.ones_like(u_lb_g), create_graph=True)[0]
    dv_lb = torch.autograd.grad(v_lb_g, x_lb_g, grad_outputs=torch.ones_like(v_lb_g), create_graph=True)[0]
    du_ub = torch.autograd.grad(u_ub_g, x_ub_g, grad_outputs=torch.ones_like(u_ub_g), create_graph=True)[0]
    dv_ub = torch.autograd.grad(v_ub_g, x_ub_g, grad_outputs=torch.ones_like(v_ub_g), create_graph=True)[0]

    mse_b = torch.mean((u_lb - u_ub)**2 + (v_lb - v_ub)**2 +
                       (du_lb - du_ub)**2 + (dv_lb - dv_ub)**2)

    # MSE_f: PDE residual
    tf_g = tf_t.clone().requires_grad_(True)
    xf_g = xf_t.clone().requires_grad_(True)

    u_f, v_f = model(tf_g, xf_g)

    # First derivatives
    u_t = torch.autograd.grad(u_f, tf_g, grad_outputs=torch.ones_like(u_f), create_graph=True)[0]
    v_t = torch.autograd.grad(v_f, tf_g, grad_outputs=torch.ones_like(v_f), create_graph=True)[0]
    u_x = torch.autograd.grad(u_f, xf_g, grad_outputs=torch.ones_like(u_f), create_graph=True)[0]
    v_x = torch.autograd.grad(v_f, xf_g, grad_outputs=torch.ones_like(v_f), create_graph=True)[0]

    # Second derivatives
    u_xx = torch.autograd.grad(u_x, xf_g, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, xf_g, grad_outputs=torch.ones_like(v_x), create_graph=True)[0]

    # f = i h_t + 0.5 h_xx + |h|^2 h
    # h = u + iv, h_t = u_t + i v_t, h_xx = u_xx + i v_xx
    # i h_t = i(u_t + i v_t) = -v_t + i u_t
    # |h|^2 h = (u^2+v^2)(u + iv)
    u2v2 = u_f**2 + v_f**2

    f_real = -v_t + 0.5 * u_xx + u2v2 * u_f
    f_imag = u_t + 0.5 * v_xx + u2v2 * v_f

    mse_f = torch.mean(f_real**2 + f_imag**2)

    return mse0 + mse_b + mse_f

# ============================================================
# Step 5: Optimization Routine
# Adam warm-start (5000 steps, lr=1e-3) then L-BFGS
# ============================================================
# Adam phase
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3)
for i in range(5000):
    optimizer_adam.zero_grad()
    loss = compute_loss(model, t0_t, x0_t, h0_u, h0_v, tb_t, tf_t, xf_t)
    loss.backward()
    optimizer_adam.step()
    if i % 1000 == 0:
        print(f"Adam step {i}, loss: {loss.item():.6e}, time: {time.time()-start_time:.1f}s")

# L-BFGS phase
optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0,
                                     max_iter=20000, max_eval=25000,
                                     history_size=50,
                                     tolerance_grad=1e-9,
                                     tolerance_change=1e-11,
                                     line_search_fn="strong_wolfe")

def closure():
    optimizer_lbfgs.zero_grad()
    loss = compute_loss(model, t0_t, x0_t, h0_u, h0_v, tb_t, tf_t, xf_t)
    loss.backward()
    return loss

# Run L-BFGS in chunks to stay within time budget
for i in range(10):
    elapsed = time.time() - start_time
    if elapsed > 180:
        print(f"Time budget reached at L-BFGS iter {i}, stopping.")
        break
    loss = optimizer_lbfgs.step(closure)
    print(f"L-BFGS iter {i}, loss: {loss.item():.6e}, time: {time.time()-start_time:.1f}s")
    if loss.item() < 1e-10:
        break

# ============================================================
# Step 6: Relative L2 Error Calculation
# ============================================================
model.eval()
with torch.no_grad():
    # Create test grid tensors
    T_grid, X_grid = np.meshgrid(t_test, x_test, indexing='ij')
    T_flat = torch.tensor(T_grid.flatten()[:, None], dtype=torch.float32)
    X_flat = torch.tensor(X_grid.flatten()[:, None], dtype=torch.float32)

    u_pred, v_pred = model(T_flat, X_flat)
    h_pred = u_pred.numpy().flatten() + 1j * v_pred.numpy().flatten()
    h_pred = h_pred.reshape(N_t_test, N_x_test)

h_ref_flat = h_ref.flatten()
h_pred_flat = h_pred.flatten()

error = np.sqrt(np.sum(np.abs(h_ref_flat - h_pred_flat)**2) / np.sum(np.abs(h_ref_flat)**2))
print(f"Relative L2 error: {error:.6e}")

candidate_result = float(error)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))