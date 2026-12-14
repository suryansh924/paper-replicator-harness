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
# For Burgers' equation, we use a robust numerical solver (method of lines / solve_ivp) 
# instead of Cole-Hopf quadrature which can experience overflow/underflow issues.
def exact_burgers_solution(t_eval, x_eval):
    # Solve 1D Burgers using scipy.integrate.solve_ivp on a fine spatial grid
    nx = 500
    x_spatial = np.linspace(-1, 1, nx)
    dx = x_spatial[1] - x_spatial[0]
    nu = 0.01 / np.pi

    def burgers_ode(t, u):
        # u is vector of length nx
        # Boundaries: u(-1) = 0, u(1) = 0
        dudt = np.zeros_like(u)
        # Upwind / centered differences for convection and diffusion
        # u_x using central difference
        ux = np.zeros_like(u)
        ux[1:-1] = (u[2:] - u[:-2]) / (2 * dx)
        ux[0] = (u[1] - u[0]) / dx
        ux[-1] = (u[-1] - u[-2]) / dx

        uxx = np.zeros_like(u)
        uxx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / (dx**2)
        uxx[0] = (u[2] - 2*u[1] + u[0]) / (dx**2) # approximation for bnd
        uxx[-1] = (u[-1] - 2*u[-2] + u[-3]) / (dx**2)

        dudt = -u * ux + nu * uxx
        dudt[0] = 0.0
        dudt[-1] = 0.0
        return dudt

    u0 = -np.sin(np.pi * x_spatial)
    t_span = (0.0, 1.0)
    # Solve over dense t to interpolate
    sol = scipy.integrate.solve_ivp(burgers_ode, t_span, u0, t_eval=np.unique(t_eval), method='Radau', rtol=1e-6, atol=1e-8)
    
    # sol.y has shape (nx, n_times)
    # We need to interpolate for each (t_eval, x_eval) pair
    # To make it simple and fast, we can build a 2D regular grid interpolator
    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((sol.t, x_spatial), sol.y.T, method='linear', bounds_error=False, fill_value=0.0)
    
    pts = np.column_stack([t_eval, x_eval])
    return interp(pts)

# Generate Nu = 100 initial and boundary training points exactly as specified
# 50 initial points, 50 boundary points (25 left, 25 right)
n_u_ic = 50
n_u_bc_each = 25

x_ic = np.linspace(-1, 1, n_u_ic)
t_ic = np.zeros_like(x_ic)
u_ic = -np.sin(np.pi * x_ic)

t_bc = np.linspace(0, 1, n_u_bc_each)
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
# Stage 1: Warm-start with Adam (3000 steps for robust convergence within time limit)
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3)

model.train()
for epoch in range(3000):
    optimizer_adam.zero_grad()
    loss = loss_fn()
    loss.backward()
    optimizer_adam.step()

# Stage 2: Second-order optimization with L-BFGS via PyTorch's optim.LBFGS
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