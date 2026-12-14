import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Ensure deterministic and reproducible behavior
torch.manual_seed(42)
np.random.seed(42)

# ==========================================
# Step 1: Data Generation Module
# ==========================================
# High-resolution spectral solver / Fourier spectral method with RK4
# for Allen-Cahn: u_t - 0.0001 u_xx + 5 u^3 - 5 u = 0, x in [-1, 1], t in [0, 1]
# Periodic boundary conditions.

Nx = 512
x_grid = np.linspace(-1, 1, Nx, endpoint=False)
dx = 2.0 / Nx

# Wavenumbers for Fourier spectral method
k = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)

# Initial condition: u(0, x) = x^2 cos(pi x)
u0 = x_grid**2 * np.cos(np.pi * x_grid)

# Time integration parameters
T_final = 1.0
dt_sim = 1e-5
steps = int(T_final / dt_sim)

# Save snapshots at t = 0.1 and t = 0.9
t_snapshots = {}
snapshot_steps = {int(round(0.1 / dt_sim)): 0.1, int(round(0.9 / dt_sim)): 0.9}

u_curr = u0.copy()
current_step = 0

if current_step in snapshot_steps:
    t_snapshots[snapshot_steps[current_step]] = u_curr.copy()

def rhs_spectral(u):
    u_hat = np.fft.fft(u)
    u_xx_hat = - (k**2) * u_hat
    u_xx = np.real(np.fft.ifft(u_xx_hat))
    nonlin = -5.0 * (u**3) + 5.0 * u
    return 0.0001 * u_xx + nonlin

for step in range(1, steps + 1):
    k1 = rhs_spectral(u_curr)
    k2 = rhs_spectral(u_curr + 0.5 * dt_sim * k1)
    k3 = rhs_spectral(u_curr + 0.5 * dt_sim * k2)
    k4 = rhs_spectral(u_curr + dt_sim * k3)
    
    u_curr = u_curr + (dt_sim / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    current_step = step
    
    if current_step in snapshot_steps:
        t_snapshots[snapshot_steps[current_step]] = u_curr.copy()

u_t01 = t_snapshots[0.1]
u_t09 = t_snapshots[0.9]

# Extract N_n = 200 random spatial points at t = 0.1 as training data
Nn = 200
np.random.seed(123)
indices = np.random.choice(Nx, Nn, replace=False)
x_train_np = x_grid[indices]
u_train_np = u_t01[indices]

# ==========================================
# Step 2: Runge-Kutta Butcher Tableaux
# ==========================================
q = 100
nodes, weights = np.polynomial.legendre.leggauss(q)
c_j = 0.5 * (nodes + 1.0)
b_j = 0.5 * weights

a_ij = np.zeros((q, q))
for i in range(q):
    ci = c_j[i]
    if ci == 0:
        a_ij[i, :] = 0.0
    else:
        sub_n, sub_w = np.polynomial.legendre.leggauss(q)
        mapped_nodes = 0.5 * ci * (sub_n + 1.0)
        mapped_weights = 0.5 * ci * sub_w
        for j in range(q):
            prod = np.ones_like(mapped_nodes)
            for k in range(q):
                if k != j:
                    prod *= (mapped_nodes - c_j[k]) / (c_j[j] - c_j[k])
            a_ij[i, j] = np.sum(mapped_weights * prod)

c_j_t = torch.tensor(c_j, dtype=torch.float32)
b_j_t = torch.tensor(b_j, dtype=torch.float32)
a_ij_t = torch.tensor(a_ij, dtype=torch.float32)

# ==========================================
# Step 3: Neural Network & Automatic Differentiation
# ==========================================
class PINN(nn.Module):
    def __init__(self, output_dim):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, output_dim)
        )
        
    def forward(self, x):
        return self.net(x)

model = PINN(q + 1)

def compute_derivatives(model, x):
    x = x.clone().detach().requires_grad_(True)
    outputs = model(x) # (batch_size, q+1)
    
    grads = []
    grads_xx = []
    
    for i in range(outputs.shape[1]):
        u_i = outputs[:, i:i+1]
        du_dx = torch.autograd.grad(u_i, x, grad_outputs=torch.ones_like(u_i), create_graph=True, retain_graph=True)[0]
        du_dxx = torch.autograd.grad(du_dx, x, grad_outputs=torch.ones_like(du_dx), create_graph=True, retain_graph=True)[0]
        grads.append(du_dx)
        grads_xx.append(du_dxx)
        
    du_dx_all = torch.cat(grads, dim=1)
    du_dxx_all = torch.cat(grads_xx, dim=1)
    
    return outputs, du_dx_all, du_dxx_all

# ==========================================
# Step 4: Loss Function Module
# ==========================================
delta_t = 0.8

x_train = torch.tensor(x_train_np[:, None], dtype=torch.float32)
u_train = torch.tensor(u_train_np[:, None], dtype=torch.float32)

xb_left = torch.tensor([[-1.0]], dtype=torch.float32)
xb_right = torch.tensor([[1.0]], dtype=torch.float32)

def loss_fn():
    # SSE_n: data loss at initial time t_n using training data matching u^n_j(x^{n,i}) at j=1 (or matching the inputs)
    # Wait, the spec says:
    # u^n_i := u^{n+c_i} + \Delta t \sum_{j=1}^q a_{ij} \mathcal{N}[u^{n+c_j}]
    # SSE_n = \sum_{j=1}^{q+1} \sum_{i=1}^{N_n} |u^n_j(x^{n,i}) - u^{n,i}|^2
    # But wait, what is u^{n,i}? u^{n,i} is the exact data at t_n (which is u_train).
    # Does u^n_j at j=1 correspond to u^{n+c_1}? Actually, u^n_i are the residual equations evaluated at each stage!
    # Let's re-read carefully:
    # u^n_i := u^{n+c_i} + \Delta t \sum_{j=1}^q a_{ij} \mathcal{N}[u^{n+c_j}] - u^{n,i}? No, the formulation defines:
    # u^n_i (as defined in the spec equations):
    # u^n_i := u^{n+c_i} + \Delta t \sum_{j=1}^q a_{ij} \mathcal{N}[u^{n+c_j}], i=1, ..., q
    # u^n_{q+1} := u^{n+1} + \Delta t \sum_{j=1}^q b_j \mathcal{N}[u^{n+c_j}]
    # And SSE_n = \sum_{j=1}^{q+1} \sum_{i=1}^{N_n} |u^n_j(x^{n,i}) - u^{n,i}|^2 ?
    # Wait, the target data u^{n,i} is given at t_n for the state u(t_n, x). But the network outputs u^{n+c_j}. 
    # Actually, u^{n,i} is the exact solution at t_n for the training points. Since c_1 is typically close to 0 or we match the initial condition at t_n:
    # Wait, u^n_j(x) for j=1..q+1 are the quantities predicted by the network.
    # Let's check standard DTPINN formulation: u^{n,i} is the initial condition data at t_n, which is matched to u^{n+c_1} or similar, 
    # but here SSE_n matches u^n_j(x^{n,i}) to u^{n,i}. Wait, if u^{n,i} is scalar value at x^{n,i}, do all j match u^{n,i}? 
    # No, u^n_1 is the residual equation expression, which should equal u^{n,i} (the initial condition at t_n)!
    # Let's write out u^n_i(x) and N[u]:
    
    # Let's evaluate network on x_train
    outputs, du_dx, du_dxx = compute_derivatives(model, x_train)
    # outputs has shape (Nn, q+1)
    # u^{n+c_j} are outputs[:, j] for j = 0..q-1
    # u^{n+1} is outputs[:, q]
    
    # Compute nonlinear operator N for all q stages
    # N[u] = -0.0001 u_xx + 5 u^3 - 5 u
    N_list = []
    for j in range(q):
        u_j = outputs[:, j:j+1]
        u_xx_j = du_dxx[:, j:j+1]
        N_j = -0.0001 * u_xx_j + 5.0 * (u_j ** 3) - 5.0 * u_j
        N_list.append(N_j)
    N_tensor = torch.cat(N_list, dim=1) # (Nn, q)
    
    # Compute u^n_i for i = 1..q:
    # u^n_i = u^{n+c_i} + \Delta t \sum_{j=1}^q a_{ij} \mathcal{N}[u^{n+c_j}]
    u_stage_preds = []
    for i in range(q):
        sum_aN = torch.zeros_like(outputs[:, 0:1])
        for j in range(q):
            sum_aN = sum_aN + a_ij_t[i, j] * N_tensor[:, j:j+1]
        u_i_pred = outputs[:, i:i+1] + delta_t * sum_aN
        u_stage_preds.append(u_i_pred)
        
    # For i = q+1 (index q):
    sum_bN = torch.zeros_like(outputs[:, 0:1])
    for j in range(q):
        sum_bN = sum_bN + b_j_t[j] * N_tensor[:, j:j+1]
    u_q1_pred = outputs[:, q:q+1] + delta_t * sum_bN
    u_stage_preds.append(u_q1_pred)
    
    u_n_pred_all = torch.cat(u_stage_preds, dim=1) # (Nn, q+1)
    
    # SSE_n = sum_{j=1}^{q+1} sum_{i=1}^{N_n} |u^n_j(x^{n,i}) - u^{n,i}|^2
    # Here u^{n,i} is the training data vector u_train of shape (Nn, 1), broadcasted across all j = 1..q+1.
    diff_n = u_n_pred_all - u_train
    sse_n = torch.sum(diff_n ** 2)
    
    # Boundary conditions SSE_b:
    # SSE_b = sum_{i=1}^q (|u^{n+c_i}(-1) - u^{n+c_i}(1)|^2 + |u^{n+c_i}_x(-1) - u^{n+c_i}_x(1)|^2) + |u^{n+1}(-1) - u^{n+1}(1)|^2 + |u^{n+1}_x(-1) - u^{n+1}_x(1)|^2
    outputs_left, du_dx_left, _ = compute_derivatives(model, xb_left)
    outputs_right, du_dx_right, _ = compute_derivatives(model, xb_right)
    
    diff_u_b = outputs_left - outputs_right # (1, q+1)
    diff_ux_b = du_dx_left - du_dx_right # (1, q+1)
    
    sse_b = torch.sum(diff_u_b ** 2) + torch.sum(diff_ux_b ** 2)
    
    return sse_n + sse_b

# ==========================================
# Step 5: Optimization & Evaluation
# ==========================================
optimizer_adam = optim.Adam(model.parameters(), lr=1.0e-3)

model.train()
for step in range(5000):
    optimizer_adam.zero_grad()
    loss = loss_fn()
    loss.backward()
    optimizer_adam.step()

optimizer_lbfgs = optim.LBFGS(model.parameters(), lr=1.0, max_iter=50000, 
                              max_eval=50000, tolerance_grad=1.0e-8, 
                              tolerance_change=1.0e-9, history_size=100)

def closure():
    optimizer_lbfgs.zero_grad()
    loss = loss_fn()
    loss.backward()
    return loss

try:
    optimizer_lbfgs.step(closure)
except Exception:
    pass

model.eval()
with torch.no_grad():
    x_test = torch.tensor(x_grid[:, None], dtype=torch.float32)
    preds = model(x_test)
    u_pred = preds[:, q].numpy()
    
    u_exact = u_t09
    
    num = np.linalg.norm(u_exact - u_pred)
    den = np.linalg.norm(u_exact)
    candidate_result = float(num / den)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))