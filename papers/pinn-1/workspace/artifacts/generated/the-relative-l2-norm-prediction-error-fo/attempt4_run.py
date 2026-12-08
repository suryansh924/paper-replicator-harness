import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.integrate import solve_ivp
import json

# Set random seed
np.random.seed(42)
torch.manual_seed(42)

# ============================================================
# Step 1: Data & Collocation Generator
# ============================================================

# Generate reference solution using finite differences + solve_ivp
def generate_reference_solution(Nx=512, Nt_eval=256):
    """Solve Burgers' equation using method of lines with finite differences."""
    nu = 0.01 / np.pi
    x = np.linspace(-1, 1, Nx)
    dx = x[1] - x[0]
    
    # Initial condition
    u0 = -np.sin(np.pi * x)
    # Enforce boundary conditions
    u0[0] = 0.0
    u0[-1] = 0.0
    
    def rhs(t, u):
        dudt = np.zeros_like(u)
        # Interior points
        # u_x: central difference
        ux = np.zeros(Nx)
        uxx = np.zeros(Nx)
        ux[1:-1] = (u[2:] - u[:-2]) / (2 * dx)
        uxx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / (dx**2)
        # Boundary conditions
        ux[0] = (u[1] - u[0]) / dx
        ux[-1] = (u[-1] - u[-2]) / dx
        uxx[0] = 0.0
        uxx[-1] = 0.0
        
        dudt[1:-1] = -u[1:-1] * ux[1:-1] + nu * uxx[1:-1]
        dudt[0] = 0.0
        dudt[-1] = 0.0
        return dudt
    
    t_eval = np.linspace(0, 1, Nt_eval)
    sol = solve_ivp(rhs, [0, 1], u0, method='RK45', t_eval=t_eval, 
                    rtol=1e-10, atol=1e-10, max_step=0.01)
    
    # sol.y shape: (Nx, Nt_eval)
    # Create grid
    T, X = np.meshgrid(t_eval, x, indexing='ij')  # shape (Nt_eval, Nx)
    U = sol.y.T  # shape (Nt_eval, Nx)
    
    return T, X, U, t_eval, x

T_ref, X_ref, U_ref, t_eval_ref, x_ref = generate_reference_solution(Nx=512, Nt_eval=256)

# Latin Hypercube Sampling for collocation points
def latin_hypercube_sampling(n_samples, bounds):
    """Generate LHS samples in given bounds."""
    n_dims = len(bounds)
    samples = np.zeros((n_samples, n_dims))
    for d in range(n_dims):
        perm = np.random.permutation(n_samples)
        for i in range(n_samples):
            samples[i, d] = (perm[i] + np.random.uniform()) / n_samples
        # Scale to bounds
        samples[:, d] = samples[:, d] * (bounds[d][1] - bounds[d][0]) + bounds[d][0]
    return samples

# N_f = 10000 collocation points in [-1,1] x [0,1]
Nf = 10000
collocation_points = latin_hypercube_sampling(Nf, [(-1, 1), (0, 1)])  # (x, t)
x_f = collocation_points[:, 0:1]
t_f = collocation_points[:, 1:2]

# N_u = 100 initial and boundary data points
Nu = 100
# Sample from initial condition (t=0) and boundaries (x=-1, x=1)
# Split: ~50 initial, ~25 left boundary, ~25 right boundary
n_init = 50
n_left = 25
n_right = 25

# Initial condition points
x_init = np.random.uniform(-1, 1, (n_init, 1))
t_init = np.zeros((n_init, 1))
u_init = -np.sin(np.pi * x_init)

# Left boundary
t_left = np.random.uniform(0, 1, (n_left, 1))
x_left = -np.ones((n_left, 1))
u_left = np.zeros((n_left, 1))

# Right boundary
t_right = np.random.uniform(0, 1, (n_right, 1))
x_right = np.ones((n_right, 1))
u_right = np.zeros((n_right, 1))

# Combine
x_u = np.vstack([x_init, x_left, x_right])
t_u = np.vstack([t_init, t_left, t_right])
u_u = np.vstack([u_init, u_left, u_right])

# Convert to torch tensors
x_u_t = torch.tensor(x_u, dtype=torch.float64)
t_u_t = torch.tensor(t_u, dtype=torch.float64)
u_u_t = torch.tensor(u_u, dtype=torch.float64)
x_f_t = torch.tensor(x_f, dtype=torch.float64)
t_f_t = torch.tensor(t_f, dtype=torch.float64)

# ============================================================
# Step 2: Neural Network Architecture
# ============================================================

class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        # Input: (t, x) -> 2 inputs
        # 7 hidden layers with 20 neurons each
        # Output: u -> 1 output
        layers = []
        layers.append(nn.Linear(2, 20))
        layers.append(nn.Tanh())
        for _ in range(6):
            layers.append(nn.Linear(20, 20))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(20, 1))
        self.net = nn.Sequential(*layers)
        
        # Initialize weights using Xavier/Glorot
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, t, x):
        inp = torch.cat([t, x], dim=1)
        return self.net(inp)

model = PINN().double()

# ============================================================
# Step 3: Automatic Differentiation & Loss Function
# ============================================================

nu = 0.01 / np.pi

def compute_pde_residual(model, t, x):
    """Compute f = u_t + u*u_x - nu*u_xx using autograd."""
    t.requires_grad_(True)
    x.requires_grad_(True)
    
    u = model(t, x)
    
    # u_x
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                               create_graph=True, retain_graph=True)[0]
    # u_t
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u),
                               create_graph=True, retain_graph=True)[0]
    # u_xx
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x),
                                create_graph=True, retain_graph=True)[0]
    
    f = u_t + u * u_x - nu * u_xx
    return f

def compute_loss(model, t_u, x_u, u_u, t_f, x_f):
    """Compute MSE_u + MSE_f."""
    # Data loss
    u_pred = model(t_u, x_u)
    mse_u = torch.mean((u_pred - u_u)**2)
    
    # PDE residual loss
    f = compute_pde_residual(model, t_f, x_f)
    mse_f = torch.mean(f**2)
    
    return mse_u + mse_f

# ============================================================
# Step 4: Optimization Pipeline
# ============================================================

# Phase 1: Adam warm-start (5000 steps, lr=1e-3)
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(5000):
    optimizer_adam.zero_grad()
    loss = compute_loss(model, t_u_t, x_u_t, u_u_t, t_f_t, x_f_t)
    loss.backward()
    optimizer_adam.step()
    
    if step % 1000 == 0:
        print(f"Adam step {step}, loss: {loss.item():.6e}")

# Phase 2: L-BFGS-B optimization
# Convert to scipy interface
def get_params():
    return torch.cat([p.flatten() for p in model.parameters()]).detach().numpy()

def set_params(params):
    idx = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(torch.tensor(params[idx:idx+numel]).reshape(p.shape))
        idx += numel

def closure_scipy(params):
    set_params(params)
    loss = compute_loss(model, t_u_t, x_u_t, u_u_t, t_f_t, x_f_t)
    loss.backward()
    
    grad = torch.cat([p.grad.flatten() for p in model.parameters()]).detach().numpy()
    return loss.item(), grad

params0 = get_params()

result = minimize(closure_scipy, params0, method='L-BFGS-B', jac=True,
                  options={'maxiter': 50000, 'ftol': 1e-15, 'gtol': 1e-8, 'maxfun': 50000})

set_params(result.x)
print(f"L-BFGS final loss: {result.fun:.6e}, iterations: {result.nit}")

# ============================================================
# Step 5: Evaluation & Metric Computation
# ============================================================

# Evaluate on the reference grid
model.eval()
with torch.no_grad():
    t_eval_flat = T_ref.flatten()
    x_eval_flat = X_ref.flatten()
    
    t_eval_t = torch.tensor(t_eval_flat.reshape(-1, 1), dtype=torch.float64)
    x_eval_t = torch.tensor(x_eval_flat.reshape(-1, 1), dtype=torch.float64)
    
    # Process in batches to avoid memory issues
    batch_size = 10000
    u_pred_list = []
    for i in range(0, len(t_eval_flat), batch_size):
        t_batch = t_eval_t[i:i+batch_size]
        x_batch = x_eval_t[i:i+batch_size]
        u_pred_batch = model(t_batch, x_batch)
        u_pred_list.append(u_pred_batch.numpy())
    
    u_pred = np.concatenate(u_pred_list, axis=0).flatten()

u_exact = U_ref.flatten()

# Relative L2 error
error = np.sqrt(np.sum((u_exact - u_pred)**2)) / np.sqrt(np.sum(u_exact**2))
print(f"Relative L2 error: {error:.6e}")

# Write result
candidate_result = float(error)
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))