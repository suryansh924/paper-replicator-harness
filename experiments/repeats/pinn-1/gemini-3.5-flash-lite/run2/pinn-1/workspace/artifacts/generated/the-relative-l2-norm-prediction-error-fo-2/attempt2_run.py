import json
import time
import numpy as np
import torch
import torch.nn as nn

# Ensure reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Step 1: Data Generation Module (Reference solution via Fourier spectral method for NLS)
def run_nls_solver(nx=256, nt=200):
    x = np.linspace(-5, 5, nx, endpoint=False)
    dx = x[1] - x[0]
    t = np.linspace(0, np.pi/2, nt)
    dt = t[1] - t[0]
    
    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    h = 2.0 / np.cosh(x)
    
    exp_L = np.exp(-0.5j * (k**2) * dt)
    
    h_sol = np.zeros((nt, nx), dtype=complex)
    h_sol[0, :] = h
    
    for n in range(nt - 1):
        h = h * np.exp(1j * (np.abs(h)**2) * (dt / 2.0))
        h_hat = np.fft.fft(h)
        h_hat = h_hat * exp_L
        h = np.fft.ifft(h_hat)
        h = h * np.exp(1j * (np.abs(h)**2) * (dt / 2.0))
        h_sol[n+1, :] = h
        
    return t, x, h_sol

t_ref, x_ref, h_ref = run_nls_solver(nx=256, nt=200)

# Step 2: Collocation Point Sampler (Latin Hypercube Sampling)
def lhs(n, dim):
    result = np.empty((n, dim))
    for d in range(dim):
        perm = np.random.permutation(n)
        result[:, d] = (perm + np.random.uniform(0, 1, n)) / n
    return result

N0 = 50
Nb = 50
Nf = 20000

l0 = lhs(N0, 1)
x0 = l0 * 10.0 - 5.0
t0 = np.zeros_like(x0)
h0_vals = 2.0 / np.cosh(x0)
u0_vals = np.real(h0_vals)
v0_vals = np.imag(h0_vals)

lb = lhs(Nb, 1)
tb = lb * (np.pi / 2.0)

lf = lhs(Nf, 2)
tf = lf[:, 0:1] * (np.pi / 2.0)
xf = lf[:, 1:2] * 10.0 - 5.0

# Step 3: Neural Network Architecture
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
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
        v = uv[:, 1:2]
        return u, v

model = PINN()

# Step 4: Loss Function Module
def compute_loss(model, t0_t, x0_t, u0_t, v0_t, tb_t, tf_t, xf_t):
    # Initial loss
    u_pred0, v_pred0 = model(t0_t, x0_t)
    loss_0 = torch.mean((u_pred0 - u0_t)**2) + torch.mean((v_pred0 - v0_t)**2)
    
    # Boundary loss (periodic BCs: h(-5) = h(5), h_x(-5) = h_x(5))
    xb_neg = torch.full_like(tb_t, -5.0, requires_grad=True)
    xb_pos = torch.full_like(tb_t, 5.0, requires_grad=True)
    tb_neg = tb_t.clone().detach().requires_grad_(True)
    tb_pos = tb_t.clone().detach().requires_grad_(True)
    
    u_neg, v_neg = model(tb_neg, xb_neg)
    u_pos, v_pos = model(tb_pos, xb_pos)
    
    u_neg_x = torch.autograd.grad(u_neg, xb_neg, torch.ones_like(u_neg), create_graph=True)[0]
    v_neg_x = torch.autograd.grad(v_neg, xb_neg, torch.ones_like(v_neg), create_graph=True)[0]
    u_pos_x = torch.autograd.grad(u_pos, xb_pos, torch.ones_like(u_pos), create_graph=True)[0]
    v_pos_x = torch.autograd.grad(v_pos, xb_pos, torch.ones_like(v_pos), create_graph=True)[0]
    
    loss_b = (torch.mean((u_neg - u_pos)**2) + torch.mean((v_neg - v_pos)**2) +
              torch.mean((u_neg_x - u_pos_x)**2) + torch.mean((v_neg_x - v_pos_x)**2))
              
    # PDE residual loss
    u, v = model(tf_t, xf_t)
    
    u_t = torch.autograd.grad(u, tf_t, torch.ones_like(u), create_graph=True)[0]
    v_t = torch.autograd.grad(v, tf_t, torch.ones_like(v), create_graph=True)[0]
    
    u_x = torch.autograd.grad(u, xf_t, torch.ones_like(u), create_graph=True)[0]
    v_x = torch.autograd.grad(v, xf_t, torch.ones_like(v), create_graph=True)[0]
    
    u_xx = torch.autograd.grad(u_x, xf_t, torch.ones_like(u_x), create_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, xf_t, torch.ones_like(v_x), create_graph=True)[0]
    
    f_u = -v_t + 0.5 * u_xx + (u**2 + v**2) * u
    f_v = u_t + 0.5 * v_xx + (u**2 + v**2) * v
    
    loss_f = torch.mean(f_u**2) + torch.mean(f_v**2)
    
    return loss_0 + loss_b + loss_f

# Prepare tensors
t0_t = torch.tensor(t0, dtype=torch.float32)
x0_t = torch.tensor(x0, dtype=torch.float32)
u0_t = torch.tensor(u0_vals, dtype=torch.float32)
v0_t = torch.tensor(v0_vals, dtype=torch.float32)

tb_t = torch.tensor(tb, dtype=torch.float32)

tf_t = torch.tensor(tf, dtype=torch.float32, requires_grad=True)
xf_t = torch.tensor(xf, dtype=torch.float32, requires_grad=True)

# Step 5: Optimizer & Training Script
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

model.train()
start_time = time.time()
for step in range(5000):
    optimizer.zero_grad()
    loss = compute_loss(model, t0_t, x0_t, u0_t, v0_t, tb_t, tf_t, xf_t)
    loss.backward()
    optimizer.step()

# Second-order phase: L-BFGS-B optimizer with controlled maxiter to fit wall-clock limits
optimizer_lbfgs = torch.optim.LBFGS(
    model.parameters(),
    lr=1.0,
    max_iter=5000,
    max_eval=5000,
    tolerance_grad=1e-11,
    tolerance_change=1e-11,
    history_size=50
)

def closure():
    optimizer_lbfgs.zero_grad()
    loss = compute_loss(model, t0_t, x0_t, u0_t, v0_t, tb_t, tf_t, xf_t)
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

error_numerator = np.linalg.norm(h_pred_mag - h_ref_mag)
error_denominator = np.linalg.norm(h_ref_mag)
relative_l2_error = float(error_numerator / error_denominator)

candidate_result = relative_l2_error

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))