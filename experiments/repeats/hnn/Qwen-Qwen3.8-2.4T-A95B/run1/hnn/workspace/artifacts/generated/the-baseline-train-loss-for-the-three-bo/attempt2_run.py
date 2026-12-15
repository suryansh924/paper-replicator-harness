import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import json

# Step 1: Three-body Hamiltonian equations of motion
def three_body_rhs(t, state):
    """Given 12-dim state (q1x,q1y,q2x,q2y,q3x,q3y,p1x,p1y,p2x,p2y,p3x,p3y),
    return 12-dim time derivative."""
    q = state[:6].reshape(3, 2)
    p = state[6:].reshape(3, 2)
    
    dq = p.copy()
    
    dp = np.zeros((3, 2))
    for i in range(3):
        for j in range(3):
            if i != j:
                r_ij = q[i] - q[j]
                dist_sq = np.dot(r_ij, r_ij)
                dist = np.sqrt(dist_sq)
                dp[i] -= r_ij / (dist_sq * dist)
    
    return np.concatenate([dq.flatten(), dp.flatten()])

# Step 2: Generate dataset
np.random.seed(42)

n_init = 1000
sigma_sq = 0.05
sigma = np.sqrt(sigma_sq)

initial_configs = []
for k in range(n_init):
    scale = 1.0 + 0.05 * np.random.randn()
    angle_offset = np.random.uniform(0, 2 * np.pi)
    
    angles = [angle_offset + 2 * np.pi * i / 3 for i in range(3)]
    R = scale
    q = np.array([[R * np.cos(a), R * np.sin(a)] for a in angles])
    
    # Circular orbit velocity for equilateral triangle
    v_mag = np.sqrt(np.sqrt(3) / (3 * R))
    
    p = np.zeros((3, 2))
    for i in range(3):
        p[i, 0] = -v_mag * np.sin(angles[i])
        p[i, 1] = v_mag * np.cos(angles[i])
    
    # Add Gaussian noise to velocities
    p += sigma * np.random.randn(3, 2)
    
    # Ensure center of mass at origin and total momentum zero
    q -= q.mean(axis=0)
    p -= p.mean(axis=0)
    
    state = np.concatenate([q.flatten(), p.flatten()])
    initial_configs.append(state)

# Integrate to get 200 trajectories of 50 observations each
n_traj = 200
n_obs = 50
t_span = (0, 2.0)  # shorter integration time to avoid close encounters

trajectories = []
idx = 0
while len(trajectories) < n_traj and idx < n_init:
    t_eval = np.linspace(t_span[0], t_span[1], n_obs)
    sol = solve_ivp(three_body_rhs, t_span, initial_configs[idx], method='DOP853',
                    rtol=1e-9, atol=1e-9, t_eval=t_eval)
    if sol.success and np.all(np.isfinite(sol.y)):
        # Check minimum pairwise distance to avoid singularities
        traj = sol.y.T
        min_dist = np.inf
        for t_idx in range(n_obs):
            q_t = traj[t_idx, :6].reshape(3, 2)
            for i in range(3):
                for j in range(i+1, 3):
                    d = np.linalg.norm(q_t[i] - q_t[j])
                    min_dist = min(min_dist, d)
        if min_dist > 0.1:  # reject trajectories with close encounters
            trajectories.append(traj)
    idx += 1

assert len(trajectories) >= n_traj, f"Only generated {len(trajectories)} trajectories"
trajectories = trajectories[:n_traj]

# Compute analytic derivatives for each observation
all_states = []
all_derivs = []
for traj in trajectories:
    for obs in traj:
        all_states.append(obs)
        all_derivs.append(three_body_rhs(0, obs))

all_states = np.array(all_states)
all_derivs = np.array(all_derivs)

# 80/20 train/test split over trajectories
n_train_traj = 160
train_indices = np.arange(n_train_traj * n_obs)

train_states = all_states[train_indices]
train_derivs = all_derivs[train_indices]

print(f"Training set size: {train_states.shape[0]}")
print(f"State range: [{train_states.min():.3f}, {train_states.max():.3f}]")
print(f"Deriv range: [{train_derivs.min():.3f}, {train_derivs.max():.3f}]")

# Step 3: Build baseline neural network
torch.manual_seed(0)

class BaselineNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 12)
        )
    
    def forward(self, x):
        return self.net(x)

model = BaselineNet()

# Step 4: Train the baseline network
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

X_train = torch.tensor(train_states, dtype=torch.float32)
Y_train = torch.tensor(train_derivs, dtype=torch.float32)

batch_size = 200
n_steps = 10000
n_samples = X_train.shape[0]

model.train()
for step in range(n_steps):
    perm = torch.randperm(n_samples)
    batch_idx = perm[:batch_size]
    
    x_batch = X_train[batch_idx]
    y_batch = Y_train[batch_idx]
    
    optimizer.zero_grad()
    pred = model(x_batch)
    # MSE loss: mean over all elements (samples * dimensions)
    loss = torch.mean((pred - y_batch) ** 2)
    loss.backward()
    
    # Gradient clipping for stability
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    optimizer.step()
    
    if (step + 1) % 2000 == 0:
        print(f"Step {step+1}, Batch Loss: {loss.item():.6f}")

# Step 5: Compute final train loss
model.eval()
with torch.no_grad():
    pred_all = model(X_train)
    # MSE over all samples and all 12 dimensions (mean over all elements)
    train_loss = torch.mean((pred_all - Y_train) ** 2).item()

# The reported value is train_loss * 10^2
candidate_result = train_loss * 100.0
print(f"Train MSE Loss: {train_loss:.8f}")
print(f"Reported Train Loss (x100): {candidate_result:.8f}")

# Write result
json.dump({"candidate_result": float(candidate_result)}, open("candidate.json", "w"))