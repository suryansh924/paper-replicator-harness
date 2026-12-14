import json
import numpy as np
import torch
import torch.nn as nn
import scipy.io
from scipy.spatial.distance import pdist, squareform

# Ensure reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Step 1: Data Generation Module (Reference solution via Fourier spectral method for NLS)
# i h_t + 0.5 h_{xx} + |h|^2 h = 0, x in [-5, 5], t in [0, pi/2]
# Exact initial condition: h(0, x) = 2 sech(x)
# We can solve this accurately using the split-step Fourier method or load/generate via high-res.
# To keep within time limits and self-contained, let's implement a high-resolution split-step Fourier spectral solver.

def run_nls_solver(nx=256, nt=2000):
    x = np.linspace(-5, 5, nx, endpoint=False)
    dx = x[1] - x[0]
    t = np.linspace(0, np.pi/2, nt)
    dt = t[1] - t[0]
    
    # Wavenumbers for periodic domain [-5, 5]
    # L = 10, k = 2 * pi * freq / L
    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    
    h = 2.0 / np.cosh(x)
    
    # Linear propagator in Fourier space: exp(-i * 0.5 * k^2 * dt / 2)
    # Actually equation is i h_t = -0.5 h_{xx} - |h|^2 h => h_t = i 0.5 h_{xx} + i |h|^2 h
    # Let's write carefully: i h_t + 0.5 h_{xx} + |h|^2 h = 0
    # => h_t = i 0.5 h_{xx} + i |h|^2 h
    # Linear part: h_t = i 0.5 h_{xx} => in Fourier: h_hat_t = -i 0.5 k^2 h_hat
    # Propagator for dt: exp(-i 0.5 k^2 dt)
    
    # Strang splitting:
    # 1. Half step nonlinear: h(t + dt/2) = h(t) * exp(i |h|^2 dt / 2) ? Wait:
    # i h_t = - |h|^2 h => h_t = i |h|^2 h => h(dt) = h(0) * exp(i |h|^2 dt)
    
    # Let's verify signs:
    # i h_t + 0.5 h_{xx} + |h|^2 h = 0  =>  h_t = i 0.5 h_{xx} + i |h|^2 h
    # Linear operator: L = i 0.5 d^2/dx^2  =>  exp(L dt) in Fourier is exp(-i 0.5 k^2 dt)
    # Nonlinear operator: N(h) = i |h|^2 h => exp(N dt) is multiplication by exp(i |h|^2 dt)
    
    exp_L = np.exp(-0.5j * (k**2) * dt)
    exp_L_half = np.exp(-0.5j * (k**2) * (dt/2))
    
    h_sol = np.zeros((nt, nx), dtype=complex)
    h_sol[0, :] = h
    
    for n in range(nt - 1):
        # Nonlinear half step
        h = h * np.exp(1j * (np.abs(h)**2) * (dt / 2.0))
        # Linear full step
        h_hat = np.fft.fft(h)
        h_hat = h_hat * exp_L
        h = np.fft.ifft(h_hat)
        # Nonlinear half step
        h = h * np.exp(1j * (np.abs(h)**2) * (dt / 2.0))
        h_sol[n+1, :] = h
        
    return t, x, h_sol

# Generate reference solution
t_ref, x_ref, h_ref = run_nls_solver(nx=256, nt=200)

# Step 2: Collocation Point Sampler (Latin Hypercube Sampling for N0, Nb, Nf)
def lhs(n, dim):
    bounds = np.array([[0, 1]] * dim)
    # Simple Latin Hypercube Sampling implementation without scipy.stats
    result = np.empty((n, dim))
    for d in range(dim):
        perm = np.random.permutation(n)
        result[:, d] = (perm + np.random.uniform(0, 1, n)) / n
    return result

N0 = 50
Nb = 50
Nf = 20000

# Initial points (t=0, x in [-5, 5])
l0 = lhs(N0, 1)
x0 = l0 * 10.0 - 5.0
t0 = np.zeros_like(x0)
h0_vals = 2.0 / np.cosh(x0)
u0_vals = np.real(h0_vals)
v0_vals = np.imag(h0_vals)

# Boundary points (t in [0, pi/2], x = -5 or 5)
lb = lhs(Nb, 1)
tb = lb * (np.pi / 2.0)
xb = np.random.choice([-5.0, 5.0], size=(Nb, 1))

# PDE collocation points (t in [0, pi/2], x in [-5, 5])
lf = lhs(Nf, 2)
tf = lf[:, 0:1] * (np.pi / 2.0)
xf = lf[:, 1:2] * 10.0 - 5.0

# Step 3: Neural Network Architecture
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        # 5 layers total: input (2) -> hidden (100) -> hidden (100) -> hidden (100) -> output (2)
        # Wait, spec says: "5-layer deep neural network with 100 neurons per layer" (3 hidden + input/output or 5 hidden? "specifically 3 hidden layers plus input/output infrastructure as standard in these implementations, or 5 hidden layers as noted in text")
        # Standard Raissi et al. NLS PINN uses 4 hidden layers of 100 neurons (5 layers total including output, or 5 hidden). Let's follow 4 hidden layers (or 3 hidden as mentioned: "3 hidden layers plus input/output infrastructure" = 5 layers total). Let's use 3 hidden layers (5 layers total: in, h1, h2, h3, out).
        self.net = nn.Sequential(
            nn.Linear(2, 100),
            nn.Tanh(),
            nn.Linear(100, 100),
            nn.Tanh(),
            nn.Linear(100, 100),
            nn.Tanh(),
            nn.Linear(100, 2)
        )
        
    def forward(self, t, x):
        inputs = torch.cat([t, x], dim=1)
        uv = self.net(inputs)
        u = uv[:, 0:1]
        v = uv[:, 1:1] # wait, uv[:, 1:2]
        v = uv[:, 1:2]
        return u, v

model = PINN()

# Step 4: Loss Function Module
def compute_loss(model, t0, x0, u0, v0, tb, xb, tf, xf):
    # Initial loss
    t0_t = torch.tensor(t0, dtype=torch.float32, requires_grad=True)
    x0_t = torch.tensor(x0, dtype=torch.float32, requires_grad=True)
    u0_t = torch.tensor(u0, dtype=torch.float32)
    v0_t = torch.tensor(v0, dtype=torch.float32)
    
    u_pred0, v_pred0 = model(t0_t, x0_t)
    loss_0 = torch.mean((u_pred0 - u0_t)**2) + torch.mean((v_pred0 - v0_t)**2)
    
    # Boundary loss
    tb_neg = torch.tensor(tb, dtype=torch.float32, requires_grad=True)
    xb_neg = torch.full_like(tb_neg, -5.0, requires_grad=True)
    tb_pos = tb_neg.clone()
    xb_pos = torch.full_like(tb_pos, 5.0, requires_grad=True)
    
    u_neg, v_neg = model(tb_neg, xb_neg)
    u_pos, v_pos = model(tb_pos, xb_pos)
    
    # Derivatives at boundaries for periodic BCs: h(-5) = h(5), h_x(-5) = h_x(5)
    u_neg_x = torch.autograd.grad(u_neg, xb_neg, torch.ones_like(u_neg), create_graph=True)[0]
    v_neg_x = torch.autograd.grad(v_neg, xb_neg, torch.ones_like(v_neg), create_graph=True)[0]
    u_pos_x = torch.autograd.grad(u_pos, xb_pos, torch.ones_like(u_pos), create_graph=True)[0]
    v_pos_x = torch.autograd.grad(v_pos, xb_pos, torch.ones_like(v_pos), create_graph=True)[0]
    
    loss_b = (torch.mean((u_neg - u_pos)**2) + torch.mean((v_neg - v_pos)**2) +
              torch.mean((u_neg_x - u_pos_x)**2) + torch.mean((v_neg_x - v_pos_x)**2))
              
    # PDE residual loss
    tf_t = torch.tensor(tf, dtype=torch.float32, requires_grad=True)
    xf_t = torch.tensor(xf, dtype=torch.float32, requires_grad=True)
    
    u, v = model(tf_t, xf_t)
    
    u_t = torch.autograd.grad(u, tf_t, torch.ones_like(u), create_graph=True)[0]
    v_t = torch.autograd.grad(v, tf_t, torch.ones_like(v), create_graph=True)[0]
    
    u_x = torch.autograd.grad(u, xf_t, torch.ones_like(u), create_graph=True)[0]
    v_x = torch.autograd.grad(v, xf_t, torch.ones_like(v), create_graph=True)[0]
    
    u_xx = torch.autograd.grad(u_x, xf_t, torch.ones_like(u_x), create_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, xf_t, torch.ones_like(v_x), create_graph=True)[0]
    
    # Equation: i h_t + 0.5 h_{xx} + |h|^2 h = 0
    # h = u + i v
    # h_t = u_t + i v_t
    # h_{xx} = u_{xx} + i v_{xx}
    # |h|^2 = u^2 + v^2
    # Real part of residual: -v_t + 0.5 u_{xx} + (u^2 + v^2)u = 0
    # Imag part of residual:  u_t + 0.5 v_{xx} + (u^2 + v^2)v = 0
    
    f_u = -v_t + 0.5 * u_xx + (u**2 + v**2) * u
    f_v = u_t + 0.5 * v_xx + (u**2 + v**2) * v
    
    loss_f = torch.mean(f_u**2) + torch.mean(f_v**2)
    
    return loss_0 + loss_b + loss_f

# Step 5: Optimizer & Training Script
# Warm-start phase: 5,000 steps of Adam optimizer with lr=1e-3
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

model.train()
for step in range(5000):
    optimizer.zero_grad()
    loss = compute_loss(model, t0, x0, u0_vals, v0_vals, tb, xb, tf, xf)
    loss.backward()
    optimizer.step()
    if step % 1000 == 0 or step == 4999:
        pass # Training progress silence

# Second-order phase: L-BFGS-B optimizer
# Since PyTorch's LBFGS requires closure, we wrap it
optimizer_lbfgs = torch.optim.LBFGS(
    model.parameters(),
    lr=1.0,
    max_iter=50000,
    max_eval=50000,
    tolerance_grad=1e-11,
    tolerance_change=1e-11,
    history_size=50
)

def closure():
    optimizer_lbfgs.zero_grad()
    loss = compute_loss(model, t0, x0, u0_vals, v0_vals, tb, xb, tf, xf)
    loss.backward()
    return loss

optimizer_lbfgs.step(closure)

# Step 6: Evaluation & Metric Computation
model.eval()
TT, XX = np.meshgrid(t_ref, x_ref, indexing='ij')
TT_t = torch.tensor(TT.flatten()[:, None], dtype=torch.float32)
XX_t = torch.tensor(XX.flatten()[:, None], dtype=torch.float32)

with torch.no_grad():
    u_pred, v_pred = model(TT_t, XX_t)
    
h_pred = (u_pred.numpy() + 1j * v_pred.numpy()).reshape(TT.shape)
h_pred_mag = np.abs(h_pred)
h_ref_mag = np.abs(h_ref)

# Relative L2-norm prediction error
error_numerator = np.linalg.norm(h_pred_mag - h_ref_mag)
error_denominator = np.linalg.norm(h_ref_mag)
relative_l2_error = float(error_numerator / error_denominator)

candidate_result = relative_l2_error

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))