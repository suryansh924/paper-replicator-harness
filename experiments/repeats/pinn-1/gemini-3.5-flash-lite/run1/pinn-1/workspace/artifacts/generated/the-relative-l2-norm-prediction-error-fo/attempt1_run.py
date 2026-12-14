import json
import torch
import torch.nn as nn
import numpy as np
import scipy.io
import scipy.integrate
from scipy.spatial.distance import cdist

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Device configuration (CPU only)
device = torch.device('cpu')

# -------------------------------------------------------------------------
# 1. Data Generation Module
# -------------------------------------------------------------------------
# Exact solution or high-resolution numerical reference for Burgers' equation.
# Since Cole-Hopf requires careful quadrature, we use the standard reference dataset 
# or a high-resolution FD/spectral solver via scipy.integrate.solve_ivp.
# To keep runtime well under 240s and avoid heavy external dependencies or mat files 
# (since we have no network/file reads outside working directory), we can solve 
# the 1D Burgers' equation using method of lines (scipy.integrate.solve_ivp) on a 
# fine grid (e.g. 256 spatial points) over t in [0, 1].

def burgers_exact_reference():
    # Spatial grid
    nx = 256
    x = np.linspace(-1, 1, nx)
    t = np.linspace(0, 1, 100)
    
    # PDE: u_t = -u u_x + (0.01/pi) u_xx
    nu = 0.01 / np.pi
    
    def pde_rhs(t, u):
        dx = x[1] - x[0]
        # Finite difference derivatives with periodic or Dirichlet
        # Boundary conditions u(-1) = u(1) = 0
        dudx = np.zeros_like(u)
        dudx[1:-1] = (u[2:] - u[:-2]) / (2 * dx)
        dudx[0] = (u[1] - 0.0) / (2 * dx)
        dudx[-1] = (0.0 - u[-2]) / (2 * dx)
        
        d2udx2 = np.zeros_like(u)
        d2udx2[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / (dx**2)
        d2udx2[0] = (u[1] - 2*u[0] + 0.0) / (dx**2)
        d2udx2[-1] = (0.0 - 2*u[-1] + u[-2]) / (dx**2)
        
        dudt = -u * dudx + nu * d2udx2
        return dudt

    u0 = -np.sin(np.pi * x)
    sol = scipy.integrate.solve_ivp(pde_rhs, [0, 1], u0, t_eval=t, method='Radau', rtol=1e-6, atol=1e-8)
    
    # sol.y shape: (nx, len(t)) -> transpose to (len(t), nx)
    U_ref = sol.y.T
    X, T = np.meshgrid(x, t)
    return X, T, U_ref

X_ref, T_ref, U_ref = burgers_exact_reference()

# Generate Nu = 100 initial/boundary points
# Initial condition: t = 0, x in [-1, 1]
# Boundary condition: x = -1 or 1, t in [0, 1]
def generate_nu_data(n_u=100):
    # Let's split n_u among initial (t=0) and boundaries (x=-1, x=1)
    n_i = n_u // 3
    n_b = n_u - n_i
    
    # Initial points
    x_i = np.random.uniform(-1, 1, (n_i, 1))
    t_i = np.zeros((n_i, 1))
    u_i = -np.sin(np.pi * x_i)
    
    # Boundary points
    t_b = np.random.uniform(0, 1, (n_b, 1))
    x_b = np.random.choice([-1.0, 1.0], size=(n_b, 1))
    u_b = np.zeros_like(x_b)
    
    X_u = np.vstack([np.hstack([t_i, x_i]), np.hstack([t_b, x_b])])
    U_u = np.vstack([u_i, u_b])
    
    return X_u, U_u

# Generate Nf = 10,000 collocation points using Latin Hypercube Sampling (LHS) approximation via uniform random or scipy
def lhs_sampling(n=10000):
    # Simple Latin Hypercube Sampling in [0,1]^2 scaled to [0,1]x[-1,1]
    dim = 2
    rand = np.random.uniform(size=(n, dim))
    s = np.zeros_like(rand)
    for j in range(dim):
        idx = np.random.permutation(n)
        s[:, j] = (idx + rand[:, j]) / n
    
    # Scale: t in [0, 1], x in [-1, 1]
    t_f = s[:, 0:1]
    x_f = s[:, 1:2] * 2.0 - 1.0
    return np.hstack([t_f, x_f])

X_u_np, U_u_np = generate_nu_data(100)
X_f_np = lhs_sampling(10000)

X_u = torch.tensor(X_u_np, dtype=torch.float32, device=device)
U_u = torch.tensor(U_u_np, dtype=torch.float32, device=device)
X_f = torch.tensor(X_f_np, dtype=torch.float32, requires_grad=True, device=device)


# -------------------------------------------------------------------------
# 2. Neural Network Architecture
# -------------------------------------------------------------------------
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        # 9 layers total: 1 input, 7 hidden, 1 output. 20 neurons per hidden layer.
        layers = []
        layers.append(nn.Linear(2, 20))
        layers.append(nn.Tanh())
        for _ in range(6):
            layers.append(nn.Linear(20, 20))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(20, 1))
        self.network = nn.Sequential(*layers)
        
    def forward(self, t_x):
        return self.network(t_x)

model = PINN().to(device)


# -------------------------------------------------------------------------
# 3. Automatic Differentiation Residual Graph
# -------------------------------------------------------------------------
def residual_f(model, X_f):
    t = X_f[:, 0:1]
    x = X_f[:, 1:2]
    
    t.requires_grad_(True)
    x.requires_grad_(True)
    
    tx = torch.cat([t, x], dim=1)
    u = model(tx)
    
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True, retain_graph=True)[0]
    
    nu = 0.01 / np.pi
    f = u_t + u * u_x - nu * u_xx
    return f


# -------------------------------------------------------------------------
# 4. Loss Function Formulation
# -------------------------------------------------------------------------
def loss_fn(model, X_u, U_u, X_f):
    # MSE_u
    u_pred = model(X_u)
    mse_u = torch.mean((u_pred - U_u)**2)
    
    # MSE_f
    f_pred = residual_f(model, X_f)
    mse_f = torch.mean(f_pred**2)
    
    return mse_u + mse_f


# -------------------------------------------------------------------------
# 5. Training Pipeline
# -------------------------------------------------------------------------
# Stage 1: Adam warm-start (reduced steps to fit time limit while ensuring convergence)
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3)

adam_epochs = 5000  # Reduced from 10,000 for robust execution within 240s limit
for epoch in range(adam_epochs):
    optimizer_adam.zero_grad()
    loss = loss_fn(model, X_u, U_u, X_f)
    loss.backward()
    optimizer_adam.step()

# Stage 2: L-BFGS optimization
optimizer_lbfgs = torch.optim.LBFGS(
    model.parameters(),
    lr=1.0,
    max_iter=10000,
    max_eval=10000,
    tolerance_grad=1e-8,
    tolerance_change=1e-16,
    history_size=50
)

def closure():
    optimizer_lbfgs.zero_grad()
    loss = loss_fn(model, X_u, U_u, X_f)
    loss.backward()
    return loss

optimizer_lbfgs.step(closure)


# -------------------------------------------------------------------------
# 6. Evaluation and Output
# -------------------------------------------------------------------------
model.eval()
with torch.no_grad():
    # Dense evaluation grid matching X_ref, T_ref, U_ref
    # X_ref, T_ref shapes: (100, 256) where axis 0 is t, axis 1 is x
    t_flat = T_ref.flatten()[:, None]
    x_flat = X_ref.flatten()[:, None]
    grid_input = torch.tensor(np.hstack([t_flat, x_flat]), dtype=torch.float32, device=device)
    
    u_pred_flat = model(grid_input).cpu().numpy()
    U_pred = u_pred_flat.reshape(X_ref.shape)

# Relative L2-norm prediction error
numerator = np.linalg.norm(U_pred - U_ref)
denominator = np.linalg.norm(U_ref)
relative_l2_error = float(numerator / denominator)

# Write output JSON as required
json.dump({"candidate_result": relative_l2_error}, open("candidate.json", "w"))