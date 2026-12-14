import json
import torch
import torch.nn as nn
import numpy as np
import scipy.integrate

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Device configuration (CPU only)
device = torch.device('cpu')

# -------------------------------------------------------------------------
# 1. Data Generation Module
# -------------------------------------------------------------------------
def burgers_exact_reference():
    nx = 256
    nt = 100
    x = np.linspace(-1, 1, nx)
    t = np.linspace(0, 1, nt)
    
    nu = 0.01 / np.pi
    
    def pde_rhs(t_val, u):
        dx = x[1] - x[0]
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
    
    # sol.y has shape (nx, len(t)). We want (nt, nx) i.e. (100, 256) matching t and x
    U_ref = sol.y.T 
    X, T = np.meshgrid(x, t) # Shape of X and T will be (nt, nx) when indexing='xy' (default)
    return X, T, U_ref

X_ref, T_ref, U_ref = burgers_exact_reference()

def generate_nu_data(n_u=100):
    n_i = n_u // 3
    n_b = n_u - n_i
    
    x_i = np.random.uniform(-1, 1, (n_i, 1))
    t_i = np.zeros((n_i, 1))
    u_i = -np.sin(np.pi * x_i)
    
    t_b = np.random.uniform(0, 1, (n_b, 1))
    x_b = np.random.choice([-1.0, 1.0], size=(n_b, 1))
    u_b = np.zeros_like(x_b)
    
    X_u = np.vstack([np.hstack([t_i, x_i]), np.hstack([t_b, x_b])])
    U_u = np.vstack([u_i, u_b])
    
    return X_u, U_u

def lhs_sampling(n=10000):
    dim = 2
    rand = np.random.uniform(size=(n, dim))
    s = np.zeros_like(rand)
    for j in range(dim):
        idx = np.random.permutation(n)
        s[:, j] = (idx + rand[:, j]) / n
    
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
    u_pred = model(X_u)
    mse_u = torch.mean((u_pred - U_u)**2)
    
    f_pred = residual_f(model, X_f)
    mse_f = torch.mean(f_pred**2)
    
    return mse_u + mse_f


# -------------------------------------------------------------------------
# 5. Training Pipeline
# -------------------------------------------------------------------------
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3)

adam_epochs = 3000
for epoch in range(adam_epochs):
    optimizer_adam.zero_grad()
    loss = loss_fn(model, X_u, U_u, X_f)
    loss.backward()
    optimizer_adam.step()

optimizer_lbfgs = torch.optim.LBFGS(
    model.parameters(),
    lr=1.0,
    max_iter=500,
    max_eval=500,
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
    t_flat = T_ref.flatten()[:, None]
    x_flat = X_ref.flatten()[:, None]
    grid_input = torch.tensor(np.hstack([t_flat, x_flat]), dtype=torch.float32, device=device)
    
    u_pred_flat = model(grid_input).cpu().numpy()
    U_pred = u_pred_flat.reshape(X_ref.shape)

numerator = np.linalg.norm(U_pred - U_ref)
denominator = np.linalg.norm(U_ref)
relative_l2_error = float(numerator / denominator)

json.dump({"candidate_result": relative_l2_error}, open("candidate.json", "w"))