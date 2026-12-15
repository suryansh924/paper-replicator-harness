import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json

# Step 1: Implement the three-body ODE system
def three_body_rhs(t, state):
    q = state[:12]
    p = state[12:]
    m = 1.0
    g = 1.0
    
    dqdt = p / m
    
    dpdt = np.zeros(12)
    positions = q.reshape(3, 2)
    
    for i in range(3):
        for j in range(i+1, 3):
            rij = positions[i] - positions[j]
            dist_sq = np.sum(rij**2)
            dist = np.sqrt(dist_sq)
            if dist < 1e-10:
                dist = 1e-10
            force = -g * m * m * rij / (dist**3)
            dpdt[2*i:2*i+2] += force
            dpdt[2*j:2*j+2] -= force
    
    return np.concatenate([dqdt, dpdt])

# Step 2: Generate initial conditions
np.random.seed(42)
torch.manual_seed(42)

def generate_initial_conditions(n_configs=1000):
    configs = []
    for k in range(n_configs):
        # Near-circular configuration: 3 bodies at 120 degrees apart
        r = 1.0 + 0.05 * np.random.randn()
        r = max(r, 0.5)
        angles = np.array([0, 2*np.pi/3, 4*np.pi/3]) + 0.05 * np.random.randn(3)
        
        positions = np.zeros((3, 2))
        for i in range(3):
            positions[i, 0] = r * np.cos(angles[i])
            positions[i, 1] = r * np.sin(angles[i])
        
        # Center of mass at origin
        positions -= positions.mean(axis=0)
        
        # Circular orbital velocity for equilateral triangle config
        # For 3 equal masses at vertices of equilateral triangle with circumradius r:
        # side s = r*sqrt(3), net force toward center = g*m^2*sqrt(3)/s^2 = g*m/(3*r^2)*sqrt(3)
        # Centripetal: m*v^2/r = g*m^2*sqrt(3)/(3*r^2)
        # v^2 = g*m*sqrt(3)/(3*r)
        v_circ = np.sqrt(1.0 * np.sqrt(3) / (3.0 * r))
        
        velocities = np.zeros((3, 2))
        for i in range(3):
            velocities[i, 0] = -v_circ * np.sin(angles[i])
            velocities[i, 1] = v_circ * np.cos(angles[i])
        
        # Add Gaussian noise to velocities (sigma^2 = 0.05 scaling)
        sigma = np.sqrt(0.05)
        velocities += sigma * np.random.randn(3, 2)
        
        # Total momentum zero
        velocities -= velocities.mean(axis=0)
        
        # Momenta (m=1, so p = v)
        momenta = velocities.copy()
        
        q = positions.flatten()
        p = momenta.flatten()
        configs.append(np.concatenate([q, p]))
    
    return configs

configs = generate_initial_conditions(1000)

# Step 3: Integrate trajectories - select 200 stable ones
n_traj = 200
n_obs = 50
t_span = (0, 1.0)
t_eval = np.linspace(0, 1.0, n_obs)

trajectories = []

for cfg in configs:
    if len(trajectories) >= n_traj:
        break
    
    try:
        sol = solve_ivp(three_body_rhs, t_span, cfg, method='RK45', 
                       rtol=1e-9, atol=1e-12, t_eval=t_eval, dense_output=False)
        
        if sol.success and sol.y.shape[1] == n_obs:
            if np.all(np.isfinite(sol.y)) and np.max(np.abs(sol.y)) < 100:
                trajectories.append(sol.y)
    except Exception:
        continue

print(f"Generated {len(trajectories)} stable trajectories")

if len(trajectories) < n_traj:
    # If we didn't get enough, use what we have
    n_traj = len(trajectories)
    if n_traj < 5:
        print("CANNOT_REPRODUCE: Could not generate enough stable trajectories")
        import sys
        sys.exit(1)

# Compute derivatives analytically for each trajectory point
all_q = []
all_p = []
all_dqdt = []
all_dpdt = []

for traj in trajectories:
    for t_idx in range(n_obs):
        state = traj[:, t_idx]
        q = state[:12]
        p = state[12:]
        
        deriv = three_body_rhs(0, state)
        dqdt = deriv[:12]
        dpdt = deriv[12:]
        
        all_q.append(q)
        all_p.append(p)
        all_dqdt.append(dqdt)
        all_dpdt.append(dpdt)

all_q = np.array(all_q)
all_p = np.array(all_p)
all_dqdt = np.array(all_dqdt)
all_dpdt = np.array(all_dpdt)

# Step 4: Split data 80/20 over trajectories
n_train_traj = int(0.8 * n_traj)
n_test_traj = n_traj - n_train_traj

train_indices = np.arange(n_train_traj * n_obs)
test_indices = np.arange(n_train_traj * n_obs, n_traj * n_obs)

train_q = torch.tensor(all_q[train_indices], dtype=torch.float32)
train_p = torch.tensor(all_p[train_indices], dtype=torch.float32)
train_dqdt = torch.tensor(all_dqdt[train_indices], dtype=torch.float32)
train_dpdt = torch.tensor(all_dpdt[train_indices], dtype=torch.float32)

print(f"Train samples: {len(train_q)}, Test samples: {len(test_indices)}")

# Step 5: Build the HNN model
class HNN(nn.Module):
    def __init__(self):
        super(HNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 1)
        )
    
    def forward(self, q, p):
        x = torch.cat([q, p], dim=-1)
        return self.net(x)

model = HNN()

# Step 6: Implement the HNN loss
def hnn_loss(model, q, p, dqdt, dpdt):
    q = q.clone().requires_grad_(True)
    p = p.clone().requires_grad_(True)
    
    H = model(q, p)  # (N, 1)
    
    grad_H = torch.autograd.grad(H.sum(), [q, p], create_graph=True)
    dH_dq = grad_H[0]  # (N, 6)
    dH_dp = grad_H[1]  # (N, 6)
    
    loss_q = torch.sum((dH_dp - dqdt)**2, dim=-1)  # (N,)
    loss_p = torch.sum((dH_dq + dpdt)**2, dim=-1)  # (N,)
    
    loss = torch.mean(loss_q + loss_p)
    return loss

# Step 7: Train the HNN
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
batch_size = 200
n_steps = 10000
n_train = len(train_q)

for step in range(n_steps):
    indices = torch.randint(0, n_train, (batch_size,))
    batch_q = train_q[indices]
    batch_p = train_p[indices]
    batch_dqdt = train_dqdt[indices]
    batch_dpdt = train_dpdt[indices]
    
    optimizer.zero_grad()
    loss = hnn_loss(model, batch_q, batch_p, batch_dqdt, batch_dpdt)
    loss.backward()
    optimizer.step()
    
    if (step + 1) % 2000 == 0:
        print(f"Step {step+1}/{n_steps}, Loss: {loss.item():.6f}")

# Step 8: Compute the final train loss over entire training set
model.eval()

q_full = train_q.clone().requires_grad_(True)
p_full = train_p.clone().requires_grad_(True)

H = model(q_full, p_full)
grad_H = torch.autograd.grad(H.sum(), [q_full, p_full], create_graph=False)
dH_dq = grad_H[0]
dH_dp = grad_H[1]

loss_q = torch.sum((dH_dp - train_dqdt)**2, dim=-1)
loss_p = torch.sum((dH_dq + train_dpdt)**2, dim=-1)

train_loss = torch.mean(loss_q + loss_p).item()

# Multiply by 10^2
candidate_result = train_loss * 100.0

print(f"Train loss (raw): {train_loss:.8f}")
print(f"Train loss * 10^2: {candidate_result:.8f}")

json.dump({"candidate_result": float(candidate_result)}, open("candidate.json", "w"))