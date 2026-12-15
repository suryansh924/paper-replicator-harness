import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.integrate import solve_ivp

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Data Simulator
# Hamiltonian: H = |p_CM|^2 / (m1+m2) + (|p1|^2 + |p2|^2)/(2mu) + g * m1 * m2 / |q1 - q2|^2
# m1 = m2 = g = 1
# q1, q2, p1, p2 are 2D vectors -> state is 8-dimensional [q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y]
m1 = 1.0
m2 = 1.0
g = 1.0
mu = (m1 * m2) / (m1 + m2)

def two_body_ode(t, state):
    q1 = state[0:2]
    q2 = state[2:4]
    p1 = state[4:6]
    p2 = state[6:8]
    
    q_diff = q1 - q2
    dist_sq = np.sum(q_diff**2)
    dist = np.sqrt(dist_sq)
    
    # Potential V = g * m1 * m2 / |q1 - q2|^2
    # dV/dq1 = -2 * g * m1 * m2 * (q1 - q2) / |q1 - q2|^4
    # dq1/dt = dH/dp1 = p1 / mu
    # dq2/dt = dH/dp2 = p2 / mu
    # dp1/dt = -dH/dq1 = -dV/dq1
    # dp2/dt = -dH/dq2 = -dV/dq2 = dV/dq1
    
    force_factor = 2.0 * g * m1 * m2 / (dist_sq**2)
    dq1_dt = p1 / mu
    dq2_dt = p2 / mu
    dp1_dt = -force_factor * q_diff
    dp2_dt = force_factor * q_diff
    
    return np.concatenate([dq1_dt, dq2_dt, dp1_dt, dp2_dt])

# Generate 200 trajectories of 50 observations each
n_trajectories = 200
n_steps = 50
t_span = (0.0, 5.0)
t_eval = np.linspace(t_span[0], t_span[1], n_steps)

trajectories_q = []
trajectories_p = []

for i in range(n_trajectories):
    # Radius r in [0.5, 1.5]
    r = np.random.uniform(0.5, 1.5)
    # Angle for position
    theta = np.random.uniform(0, 2 * np.pi)
    
    q1 = np.array([0.5 * r * np.cos(theta), 0.5 * r * np.sin(theta)])
    q2 = np.array([-0.5 * r * np.cos(theta), -0.5 * r * np.sin(theta)])
    
    # Circular orbit velocity: F = g * m1 * m2 / dist^2 = mu * v^2 / r_orbit ...
    # Let's use the exact circular orbit velocity for this potential:
    # V = g * m1 * m2 / r^2 => dV/dr = -2 g m1 m2 / r^3 = -|p|^2 / (mu r^3) ...
    # Specifically, |p| = sqrt(2 * g * m1 * m2 * mu / r) for this V(r) = A / r^2.
    dist = np.linalg.norm(q1 - q2)
    p_mag = np.sqrt(2.0 * g * m1 * m2 * mu / dist)
    
    # Tangent vector to position difference
    q_dir = (q2 - q1) / dist
    tan_dir = np.array([-q_dir[1], q_dir[0]])
    
    p1 = 0.5 * p_mag * tan_dir
    p2 = -0.5 * p_mag * tan_dir
    
    # Add Gaussian noise scaled by sigma^2 = 0.05 to initial velocities/momenta
    p1 += np.random.normal(0, np.sqrt(0.05), size=2)
    p2 += np.random.normal(0, np.sqrt(0.05), size=2)
    
    # Center of mass zero, total momentum zero is already satisfied by construction
    initial_state = np.concatenate([q1, q2, p1, p2])
    
    sol = solve_ivp(two_body_ode, t_span, initial_state, t_eval=t_eval, rtol=1e-9, atol=1e-9)
    
    # sol.y shape: (8, 50) -> transpose to (50, 8)
    traj = sol.y.T
    trajectories_q.append(traj[:, 0:4])
    trajectories_p.append(traj[:, 4:8])

trajectories_q = np.array(trajectories_q) # (200, 50, 4)
trajectories_p = np.array(trajectories_p) # (200, 50, 4)

# Compute analytic derivatives for all points in trajectories
all_states = np.concatenate([trajectories_q, trajectories_p], axis=2) # (200, 50, 8)
all_derivatives = np.zeros_like(all_states)
for i in range(n_trajectories):
    for j in range(n_steps):
        all_derivatives[i, j] = two_body_ode(0, all_states[i, j])

# Step 2: Dataset Splitting
# 80/20 train/test split over trajectories (160 train trajectories, 40 test trajectories)
split_idx = int(0.8 * n_trajectories)
train_states = all_states[:split_idx] # (160, 50, 8)
train_derivs = all_derivatives[:split_idx] # (160, 50, 8)

train_inputs = train_states.reshape(-1, 8) # (8000, 8)
train_targets = train_derivs.reshape(-1, 8) # (8000, 8)

X_train = torch.tensor(train_inputs, dtype=torch.float32)
y_train = torch.tensor(train_targets, dtype=torch.float32)

# Step 3: Baseline Network Architecture
# 3 layers, 200 hidden units per layer, tanh activations, 8-dim input, 8-dim output
class BaselineNN(nn.Module):
    def __init__(self):
        super(BaselineNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 8)
        )
        
    def forward(self, x):
        return self.net(x)

model = BaselineNN()

# Step 4: Training Loop
# Adam optimizer, learning rate 10^-3, batch size 200, trained for 10,000 gradient steps
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

batch_size = 200
n_samples = X_train.shape[0]
n_steps_train = 10000

model.train()
for step in range(n_steps_train):
    indices = np.random.choice(n_samples, batch_size, replace=True)
    batch_x = X_train[indices]
    batch_y = y_train[indices]
    
    optimizer.zero_grad()
    pred = model(batch_x)
    loss = criterion(pred, batch_y)
    loss.backward()
    optimizer.step()

# Step 5: Evaluation Metric (Train Loss)
model.eval()
with torch.no_grad():
    full_pred = model(X_train)
    train_loss = criterion(full_pred, y_train).item()

candidate_result = float(train_loss * 1e9)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))