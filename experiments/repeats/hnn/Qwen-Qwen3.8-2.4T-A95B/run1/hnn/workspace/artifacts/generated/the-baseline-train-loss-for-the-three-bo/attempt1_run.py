import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import json

# Step 1: Three-body Hamiltonian equations of motion
def three_body_rhs(t, state):
    """Given 12-dim state (q1x,q1y,q2x,q2y,q3x,q3y,p1x,p1y,p2x,p2y,p3x,p3y),
    return 12-dim time derivative."""
    q = state[:6].reshape(3, 2)  # positions
    p = state[6:].reshape(3, 2)  # momenta
    
    # dq/dt = p/m = p (since m=1)
    dq = p.copy()
    
    # dp/dt = -dH/dq = gravitational forces
    dp = np.zeros((3, 2))
    for i in range(3):
        for j in range(3):
            if i != j:
                r_ij = q[i] - q[j]
                dist_sq = np.dot(r_ij, r_ij)
                dist = np.sqrt(dist_sq)
                # Force on i due to j: -g * m_i * m_j * (q_i - q_j) / |q_i - q_j|^3
                dp[i] -= r_ij / (dist_sq * dist)
    
    deriv = np.concatenate([dq.flatten(), dp.flatten()])
    return deriv

# Step 2: Generate dataset
np.random.seed(42)

def generate_three_body_trajectory(init_state, t_span, n_obs):
    """Integrate a three-body trajectory."""
    t_eval = np.linspace(t_span[0], t_span[1], n_obs)
    sol = solve_ivp(three_body_rhs, t_span, init_state, method='DOP853',
                    rtol=1e-9, atol=1e-9, t_eval=t_eval)
    if sol.success:
        return sol.y.T  # shape (n_obs, 12)
    return None

# Generate 1000 near-circular three-body configurations
# Equilateral triangle configuration with circular orbit
# For equal masses in equilateral triangle, each mass orbits the center
# Side length a, distance from center to vertex R = a/sqrt(3)
# For circular orbit: v = sqrt(G*M_eff/R) where M_eff accounts for other two masses

n_init = 1000
sigma_sq = 0.05
sigma = np.sqrt(sigma_sq)

initial_configs = []
for k in range(n_init):
    # Equilateral triangle with slight random rotation and scale variation
    scale = 1.0 + 0.1 * np.random.randn()
    angle_offset = np.random.uniform(0, 2 * np.pi)
    
    # Positions: equilateral triangle centered at origin
    angles = [angle_offset + 2 * np.pi * i / 3 for i in range(3)]
    R = scale  # distance from center
    q = np.array([[R * np.cos(a), R * np.sin(a)] for a in angles])
    
    # For circular orbit in equilateral triangle with equal masses:
    # Each mass feels force from other two. Net force points toward center.
    # F = 2 * G*m^2 / a^2 * cos(30°) = 2*1/(a^2) * (sqrt(3)/2) = sqrt(3)/a^2
    # where a = R*sqrt(3) is the side length
    # Centripetal: m*v^2/R = sqrt(3)/a^2 = sqrt(3)/(3*R^2)
    # v^2 = sqrt(3)/(3*R) => v = sqrt(sqrt(3)/(3*R))
    a_side = R * np.sqrt(3)
    v_mag = np.sqrt(np.sqrt(3) / (3 * R))
    
    # Velocities perpendicular to radius (tangential for circular orbit)
    p = np.zeros((3, 2))
    for i in range(3):
        # Tangential direction (perpendicular to radial, counterclockwise)
        p[i, 0] = -v_mag * np.sin(angles[i])
        p[i, 1] = v_mag * np.cos(angles[i])
    
    # Add Gaussian noise to velocities (momenta since m=1)
    p += sigma * np.random.randn(3, 2)
    
    # Ensure center of mass at origin and total momentum zero
    q -= q.mean(axis=0)
    p -= p.mean(axis=0)
    
    state = np.concatenate([q.flatten(), p.flatten()])
    initial_configs.append(state)

# Integrate to get 200 trajectories of 50 observations each
n_traj = 200
n_obs = 50
t_span = (0, 5.0)  # integration time

trajectories = []
idx = 0
while len(trajectories) < n_traj and idx < n_init:
    traj = generate_three_body_trajectory(initial_configs[idx], t_span, n_obs)
    if traj is not None:
        # Check for NaN or inf
        if np.all(np.isfinite(traj)):
            trajectories.append(traj)
    idx += 1

# If we didn't get enough, extend time or use what we have
assert len(trajectories) >= n_traj, f"Only generated {len(trajectories)} trajectories"
trajectories = trajectories[:n_traj]

# Compute analytic derivatives for each observation
all_states = []
all_derivs = []
for traj in trajectories:
    for obs in traj:
        all_states.append(obs)
        all_derivs.append(three_body_rhs(0, obs))

all_states = np.array(all_states)  # (10000, 12)
all_derivs = np.array(all_derivs)  # (10000, 12)

# 80/20 train/test split over trajectories
n_train_traj = 160
n_test_traj = 40

train_indices = np.arange(n_train_traj * n_obs)
test_indices = np.arange(n_train_traj * n_obs, n_traj * n_obs)

train_states = all_states[train_indices]
train_derivs = all_derivs[train_indices]

print(f"Training set size: {train_states.shape[0]}")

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
criterion = nn.MSELoss()

# Convert to torch tensors
X_train = torch.tensor(train_states, dtype=torch.float32)
Y_train = torch.tensor(train_derivs, dtype=torch.float32)

batch_size = 200
n_steps = 10000
n_samples = X_train.shape[0]

model.train()
for step in range(n_steps):
    # Random batch
    perm = torch.randperm(n_samples)
    batch_idx = perm[:batch_size]
    
    x_batch = X_train[batch_idx]
    y_batch = Y_train[batch_idx]
    
    optimizer.zero_grad()
    pred = model(x_batch)
    loss = criterion(pred, y_batch)
    loss.backward()
    optimizer.step()
    
    if (step + 1) % 2000 == 0:
        print(f"Step {step+1}, Batch Loss: {loss.item():.6f}")

# Step 5: Compute final train loss
model.eval()
with torch.no_grad():
    pred_all = model(X_train)
    # MSE over all samples and all 12 dimensions
    train_loss = criterion(pred_all, Y_train).item()

# The reported value is train_loss * 10^2
candidate_result = train_loss * 100.0
print(f"Train MSE Loss: {train_loss:.8f}")
print(f"Reported Train Loss (x100): {candidate_result:.8f}")

# Write result
json.dump({"candidate_result": float(candidate_result)}, open("candidate.json", "w"))