import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import json

# ============================================================
# Step 1: Implement the pendulum ODE and data generator
# ============================================================

def hamiltonian(q, p, m=1.0, l=1.0, g=3.0):
    """H(q,p) = 2mgl(1 - cos q) + l^2 p^2 / (2m)"""
    return 2.0 * m * g * l * (1.0 - np.cos(q)) + (l**2 * p**2) / (2.0 * m)

def pendulum_ode(t, y):
    """dq/dt = p, dp/dt = -6 sin(q)"""
    q, p = y
    return [p, -6.0 * np.sin(q)]

def sample_initial_conditions(n_traj, E_low=1.3, E_high=2.3, rng=None):
    """Sample initial conditions with energy uniformly in [E_low, E_high]."""
    if rng is None:
        rng = np.random.default_rng()
    ics = []
    while len(ics) < n_traj:
        E = rng.uniform(E_low, E_high)
        # H(q,p) = 6(1-cos q) + p^2/2 = E
        # For a given E, q ranges where 6(1-cos q) <= E
        # 1-cos q <= E/6 => cos q >= 1 - E/6
        # q_max = arccos(1 - E/6) if E/6 <= 2, else q can be anything
        cos_q_min = 1.0 - E / 6.0
        if cos_q_min < -1.0:
            # Energy high enough for full rotation
            q = rng.uniform(-np.pi, np.pi)
        else:
            q_max = np.arccos(cos_q_min)
            q = rng.uniform(-q_max, q_max)
        # p^2/2 = E - 6(1-cos q)
        p_sq = 2.0 * (E - 6.0 * (1.0 - np.cos(q)))
        if p_sq < 0:
            continue
        p = np.sqrt(p_sq) * rng.choice([-1.0, 1.0])
        ics.append((q, p))
    return ics

def generate_trajectories(n_traj, n_obs=30, t_total=2.0, noise_std=0.1, seed=None):
    """Generate trajectories by integrating the pendulum ODE."""
    rng = np.random.default_rng(seed)
    ics = sample_initial_conditions(n_traj, rng=rng)
    
    t_eval = np.linspace(0, t_total, n_obs)
    
    all_q = []
    all_p = []
    all_dqdt = []
    all_dpdt = []
    
    for q0, p0 in ics:
        sol = solve_ivp(pendulum_ode, [0, t_total], [q0, p0],
                        method='RK45', t_eval=t_eval, rtol=1e-9, atol=1e-9)
        q_clean = sol.y[0]
        p_clean = sol.y[1]
        
        # Compute analytic derivatives at clean coordinates
        dqdt_clean = p_clean.copy()
        dpdt_clean = -6.0 * np.sin(q_clean)
        
        # Add noise
        q_noisy = q_clean + rng.normal(0, noise_std, size=n_obs)
        p_noisy = p_clean + rng.normal(0, noise_std, size=n_obs)
        
        all_q.append(q_noisy)
        all_p.append(p_noisy)
        all_dqdt.append(dqdt_clean)
        all_dpdt.append(dpdt_clean)
    
    all_q = np.concatenate(all_q)
    all_p = np.concatenate(all_p)
    all_dqdt = np.concatenate(all_dqdt)
    all_dpdt = np.concatenate(all_dpdt)
    
    return all_q, all_p, all_dqdt, all_dpdt

# Generate training and test data
train_q, train_p, train_dqdt, train_dpdt = generate_trajectories(25, n_obs=30, t_total=2.0, noise_std=0.1, seed=42)
test_q, test_p, test_dqdt, test_dpdt = generate_trajectories(25, n_obs=30, t_total=2.0, noise_std=0.1, seed=123)

# Convert to torch tensors
train_x = torch.tensor(np.stack([train_q, train_p], axis=1), dtype=torch.float32)
train_targets = torch.tensor(np.stack([train_dqdt, train_dpdt], axis=1), dtype=torch.float32)

# ============================================================
# Step 2: Build the HNN model
# ============================================================

class HNN(nn.Module):
    def __init__(self):
        super(HNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 1)
        )
    
    def forward(self, x):
        return self.net(x)

model = HNN()

# ============================================================
# Step 3: Implement the HNN loss
# ============================================================

def hnn_loss(model, x, targets, weight_decay=0.0):
    """
    x: (N, 2) tensor of (q, p)
    targets: (N, 2) tensor of (dq/dt, dp/dt)
    """
    x.requires_grad_(True)
    H = model(x)  # (N, 1)
    
    # Compute gradients
    grad_H = torch.autograd.grad(H.sum(), x, create_graph=True)[0]  # (N, 2)
    dH_dq = grad_H[:, 0]  # (N,)
    dH_dp = grad_H[:, 1]  # (N,)
    
    dqdt_target = targets[:, 0]
    dpdt_target = targets[:, 1]
    
    # HNN loss: ||dH/dp - dq/dt||^2 + ||dH/dq + dp/dt||^2
    loss = torch.mean((dH_dp - dqdt_target)**2 + (dH_dq + dpdt_target)**2)
    
    # Weight decay
    if weight_decay > 0:
        l2_reg = torch.tensor(0.0)
        for param in model.parameters():
            l2_reg = l2_reg + torch.sum(param**2)
        loss = loss + weight_decay * l2_reg
    
    return loss

# ============================================================
# Step 4: Train the HNN
# ============================================================

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

n_steps = 2000
for step in range(n_steps):
    optimizer.zero_grad()
    loss = hnn_loss(model, train_x, train_targets, weight_decay=0.0)
    # Add weight decay manually through optimizer's weight_decay parameter
    # Actually, Adam with weight_decay=1e-4 handles L2 reg internally
    # But let's use the optimizer's built-in weight_decay
    loss.backward()
    optimizer.step()

# ============================================================
# Step 5: Evaluate and extract the final scalar
# ============================================================

model.eval()
with torch.enable_grad():
    train_x_eval = train_x.clone().detach().requires_grad_(True)
    H = model(train_x_eval)
    grad_H = torch.autograd.grad(H.sum(), train_x_eval, create_graph=False)[0]
    dH_dq = grad_H[:, 0]
    dH_dp = grad_H[:, 1]
    
    dqdt_target = train_targets[:, 0]
    dpdt_target = train_targets[:, 1]
    
    # Data-fit loss only (no weight decay)
    final_loss = torch.mean((dH_dp - dqdt_target)**2 + (dH_dq + dpdt_target)**2)

candidate_result = float(final_loss.item() * 1000.0)

print(f"HNN Train Loss x 10^3 = {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))