import json
import time
import numpy as np
import scipy.integrate
from scipy.stats import qmc
import torch
import torch.nn as nn

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Data Generation Module
# For Burgers' equation, we use Cole-Hopf transformation to get the exact solution.
# u_t + u u_x - (0.01/pi) u_xx = 0
# on x in [-1, 1], t in [0, 1]
# u(0, x) = -sin(pi * x)
# u(t, -1) = u(t, 1) = 0

def exact_burgers_solution(t, x):
    nu = 0.01 / np.pi
    
    def integrand(zeta, t_val, x_val):
        return np.sin(np.pi * zeta) * np.exp(-np.cos(np.pi * zeta) / (2.0 * np.pi * nu * np.pi) - (x_val - zeta)**2 / (4.0 * nu * t_val))

    def integrand_denom(zeta, t_val, x_val):
        return np.exp(-np.cos(np.pi * zeta) / (2.0 * np.pi * nu * np.pi) - (x_val - zeta)**2 / (4.0 * nu * t_val))

    u_vals = np.zeros_like(x)
    t_zero = (t == 0)
    if np.any(t_zero):
        u_vals[t_zero] = -np.sin(np.pi * x[t_zero])
    
    t_nonzero = ~t_zero
    if np.any(t_nonzero):
        for i in np.where(t_nonzero)[0]:
            tv = t[i]
            xv = x[i]
            num, _ = scipy.integrate.quad(integrand, -1, 1, args=(tv, xv), limit=100)
            den, _ = scipy.integrate.quad(integrand_denom, -1, 1, args=(tv, xv), limit=100)
            if abs(den) < 1e-15:
                u_vals[i] = 0.0
            else:
                u_vals[i] = -num / den
    return u_vals

# Generate Nu = 100 initial and boundary training points exactly as specified
n_u_ic = 50
n_u_bc = 50

x_ic = np.linspace(-1, 1, n_u_ic)
t_ic = np.zeros_like(x_ic)
u_ic = -np.sin(np.pi * x_ic)

t_bc = np.linspace(0, 1, n_u_bc // 2)
x_bc_minus = -np.ones_like(t_bc)
x_bc_plus = np.ones_like(t_bc)
u_bc = np.zeros_like(t_bc)

t_u = np.concatenate([t_ic, t_bc, t_bc])
x_u = np.concatenate([x_ic, x_bc_minus, x_bc_plus])
u_u = np.concatenate([u_ic, u_bc, u_bc])

# Step 2: Collocation Point Sampler (Latin Hypercube Sampling for Nf = 10,000)
Nf = 10000
sampler = qmc.LatinHypercube(d=2, seed=42)
sample_pts = sampler.random(n=Nf)
t_f = sample_pts[:, 0:1] # shape (Nf, 1)
x_f = sample_pts[:, 1:2] * 2.0 - 1.0 # shape (Nf, 1)

# Step 3: Neural Network Architecture
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        layers = []
        layers.append(nn.Linear(2, 20))
        layers.append(nn.Tanh())
        for _ in range(6):
            layers.append(nn.Linear(20, 20))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(20, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, t, x):
        inputs = torch.cat([t, x], dim=1)
        return self.network(inputs)

model = PINN()

# Step 4: Automatic Differentiation Residual Graph
def compute_residual(model, t, x):
    u = model(t, x)
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True, retain_graph=True)[0]
    
    f = u_t + u * u_x - (0.01 / np.pi) * u_xx
    return f

# Step 5: Loss Function Module
t_u_torch = torch.tensor(t_u, dtype=torch.float32).unsqueeze(1)
x_u_torch = torch.tensor(x_u, dtype=torch.float32).unsqueeze(1)
u_u_torch = torch.tensor(u_u, dtype=torch.float32).unsqueeze(1)

t_f_torch = torch.tensor(t_f, dtype=torch.float32).clone().detach().requires_grad_(True)
x_f_torch = torch.tensor(x_f, dtype=torch.float32).clone().detach().requires_grad_(True)

def loss_fn():
    u_pred = model(t_u_torch, x_u_torch)
    mse_u = torch.mean((u_pred - u_u_torch)**2)
    
    f_pred = compute_residual(model, t_f_torch, x_f_torch)
    mse_f = torch.mean(f_pred**2)
    
    return mse_u + mse_f

# Step 6: Optimizer and Training Loop
# Stage 1: Warm-start with Adam (reduced steps to 2000 for robust wall-clock execution under 240s)
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3)

model.train()
for epoch in range(2000):
    optimizer_adam.zero_grad()
    loss = loss_fn()
    loss.backward()
    optimizer_adam.step()

# Stage 2: Second-order optimization with L-BFGS via PyTorch's optim.LBFGS with strict iteration limits
optimizer_lbfgs = torch.optim.LBFGS(
    model.parameters(),
    lr=1.0,
    max_iter=5000,
    max_eval=5000,
    tolerance_grad=1e-8,
    tolerance_change=np.finfo(float).eps,
    history_size=50
)

def closure():
    optimizer_lbfgs.zero_grad()
    loss = loss_fn()
    loss.backward()
    return loss

optimizer_lbfgs.step(closure)

# Step 7: Final Evaluation and Output
nx_eval = 100
nt_eval = 100
t_eval_lin = np.linspace(0, 1, nt_eval)
x_eval_lin = np.linspace(-1, 1, nx_eval)
T_grid, X_grid = np.meshgrid(t_eval_lin, x_eval_lin, indexing='ij')

t_flat = T_grid.flatten()
x_flat = X_grid.flatten()

u_exact_flat = exact_burgers_solution(t_flat, x_flat)

model.eval()
with torch.no_grad():
    t_eval_torch = torch.tensor(t_flat, dtype=torch.float32).unsqueeze(1)
    x_eval_torch = torch.tensor(x_flat, dtype=torch.float32).unsqueeze(1)
    u_pred_torch = model(t_eval_torch, x_eval_torch)
    u_pred_flat = u_pred_torch.squeeze().numpy()

numerator = np.sqrt(np.sum((u_exact_flat - u_pred_flat)**2))
denominator = np.sqrt(np.sum(u_exact_flat**2))
candidate_result = float(numerator / denominator)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))