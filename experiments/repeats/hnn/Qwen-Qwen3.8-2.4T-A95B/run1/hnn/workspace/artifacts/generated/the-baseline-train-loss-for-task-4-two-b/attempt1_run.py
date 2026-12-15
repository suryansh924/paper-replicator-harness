import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import json

# ============================================================
# Step 1: Implement the two-body ODE system
# ============================================================
# H = |p1|^2/(2*m1) + |p2|^2/(2*m2) + g*m1*m2/|q1-q2|
# With m1=m2=g=1, p_CM=0
# Equations of motion:
# dq1/dt = p1/m1 = p1
# dq2/dt = p2/m2 = p2
# dp1/dt = -dH/dq1 = -g*m1*m2 * d(1/|q1-q2|)/dq1
#        = -g*m1*m2 * (q1-q2)/|q1-q2|^3  ... wait, let me be careful
# d(1/r)/dq1 where r = |q1-q2|:
# d(1/r)/dq1 = -(q1-q2)/r^3
# So dp1/dt = -g*m1*m2 * (-(q1-q2)/r^3) = g*m1*m2*(q1-q2)/r^3
# Wait, let me redo: H_potential = g*m1*m2/r where r=|q1-q2|
# dp1/dt = -dH/dq1 = -g*m1*m2 * d(1/r)/dq1
# d(1/r)/dq1 = -(q1-q2)/r^3
# So dp1/dt = -g*m1*m2 * (-(q1-q2)/r^3) = g*m1*m2*(q1-q2)/r^3
# Hmm, but that's repulsive. Let me check sign convention.
# Actually for gravitational attraction: F = -G*m1*m2*(q1-q2)/|q1-q2|^3
# The potential is V = -G*m1*m2/r (negative for attraction)
# But the spec says H includes +g*m1*m2/|q1-q2|
# So dp1/dt = -dV/dq1 = -g*m1*m2 * d(1/r)/dq1 = -g*m1*m2 * (-(q1-q2)/r^3) = g*m1*m2*(q1-q2)/r^3
# Wait no. Let me be very careful.
# r = |q1 - q2|, so 1/r = 1/|q1-q2|
# d(1/r)/d(q1_x) = -(q1_x - q2_x)/r^3
# dp1_x/dt = -dH/d(q1_x) = -g*m1*m2 * d(1/r)/d(q1_x) = -g*m1*m2 * (-(q1_x-q2_x)/r^3) = g*m1*m2*(q1_x-q2_x)/r^3
# Similarly for dp2:
# d(1/r)/d(q2_x) = (q1_x - q2_x)/r^3
# dp2_x/dt = -dH/d(q2_x) = -g*m1*m2 * (q1_x-q2_x)/r^3 = -g*m1*m2*(q1_x-q2_x)/r^3
# With m1=m2=g=1:
# dp1/dt = (q1-q2)/r^3
# dp2/dt = -(q1-q2)/r^3 = (q2-q1)/r^3

def two_body_rhs(t, state):
    x1, y1, x2, y2, px1, py1, px2, py2 = state
    dx = x1 - x2
    dy = y1 - y2
    r = np.sqrt(dx**2 + dy**2)
    r3 = r**3
    # dq/dt = p (since m=1)
    dx1dt = px1
    dy1dt = py1
    dx2dt = px2
    dy2dt = py2
    # dp/dt
    dpx1dt = dx / r3
    dpy1dt = dy / r3
    dpx2dt = -dx / r3
    dpy2dt = -dy / r3
    return [dx1dt, dy1dt, dx2dt, dy2dt, dpx1dt, dpy1dt, dpx2dt, dpy2dt]

# ============================================================
# Step 2: Generate the dataset
# ============================================================
np.random.seed(42)
torch.manual_seed(42)

num_trajectories = 200
num_obs = 50
sigma2 = 0.05
sigma = np.sqrt(sigma2)

all_states = []  # will hold (200, 50, 8)
all_targets = [] # will hold (200, 50, 8)

for i in range(num_trajectories):
    # Sample radius uniform in [0.5, 1.5]
    r = np.random.uniform(0.5, 1.5)
    
    # Center of mass at origin, total momentum zero
    # q1 = (r/2, 0), q2 = (-r/2, 0) so q1-q2 = (r, 0)
    # For circular orbit: v = sqrt(g*m/r) for each body (reduced mass system)
    # With m1=m2=1, g=1:
    # Each body orbits CM at distance r/2
    # Centripetal: m*v^2/(r/2) = g*m1*m2/r^2 => v^2 = g*m/(2*r) * (r/2)/(r/2)
    # Actually: force on body 1 = g*m1*m2/r^2 = 1/r^2 (toward body 2)
    # Circular orbit: m1*v1^2/(r/2) = g*m1*m2/r^2
    # v1^2 = g*m2/(2*r) = 1/(2*r)
    # v1 = 1/sqrt(2*r)
    
    v_circ = 1.0 / np.sqrt(2.0 * r)
    
    # q1 = (r/2, 0), q2 = (-r/2, 0)
    # p1 = (0, v_circ), p2 = (0, -v_circ) for circular orbit (perpendicular to radius)
    # Actually velocity perpendicular to position vector
    # q1 at (r/2, 0), velocity in y direction: p1 = (0, m1*v_circ) = (0, v_circ)
    # q2 at (-r/2, 0), velocity in -y direction: p2 = (0, -v_circ)
    
    x1, y1 = r/2, 0.0
    x2, y2 = -r/2, 0.0
    px1, py1 = 0.0, v_circ
    px2, py2 = 0.0, -v_circ
    
    # Perturb velocities with Gaussian noise scaled by sigma^2 = 0.05
    # "perturbed with Gaussian noise scaled by σ² = 0.05"
    # This means std = sigma = sqrt(0.05)
    px1 += sigma * np.random.randn()
    py1 += sigma * np.random.randn()
    px2 += sigma * np.random.randn()
    py2 += sigma * np.random.randn()
    
    state0 = np.array([x1, y1, x2, y2, px1, py1, px2, py2])
    
    # Integrate using solve_ivp with RK45 (or DOP853), rtol=1e-9
    # 50 observations: we need to pick a time span
    # For circular orbit, period T = 2*pi*r/v = 2*pi*r*sqrt(2*r) = 2*pi*sqrt(2)*r^(3/2)
    # Let's integrate for a reasonable time to get 50 points
    # Use t_eval to get exactly 50 points
    T_period = 2 * np.pi * np.sqrt(2) * r**1.5
    t_end = T_period  # one period
    t_eval = np.linspace(0, t_end, num_obs)
    
    sol = solve_ivp(two_body_rhs, [0, t_end], state0, method='RK45',
                    rtol=1e-9, atol=1e-12, t_eval=t_eval)
    
    if sol.status != 0 or sol.y.shape[1] < num_obs:
        # Retry with different seed for this trajectory
        # Just use what we have or reinitialize
        # For robustness, try DOP853
        sol = solve_ivp(two_body_rhs, [0, t_end], state0, method='DOP853',
                        rtol=1e-9, atol=1e-12, t_eval=t_eval)
    
    states = sol.y.T  # (50, 8)
    
    # Compute analytic targets at each observation
    targets = np.zeros_like(states)
    for j in range(states.shape[0]):
        targets[j] = two_body_rhs(0, states[j])
    
    all_states.append(states)
    all_targets.append(targets)

all_states = np.array(all_states)   # (200, 50, 8)
all_targets = np.array(all_targets) # (200, 50, 8)

# ============================================================
# Step 3: Split into train/test (80/20 over trajectories)
# ============================================================
num_train_traj = 160
num_test_traj = 40

# Shuffle trajectory indices
perm = np.random.permutation(num_trajectories)
train_idx = perm[:num_train_traj]
test_idx = perm[num_train_traj:]

train_states = all_states[train_idx].reshape(-1, 8)   # (8000, 8)
train_targets = all_targets[train_idx].reshape(-1, 8) # (8000, 8)
test_states = all_states[test_idx].reshape(-1, 8)
test_targets = all_targets[test_idx].reshape(-1, 8)

# Convert to torch tensors
X_train = torch.tensor(train_states, dtype=torch.float32)
Y_train = torch.tensor(train_targets, dtype=torch.float32)
X_test = torch.tensor(test_states, dtype=torch.float32)
Y_test = torch.tensor(test_targets, dtype=torch.float32)

# ============================================================
# Step 4: Build and train the baseline NN
# ============================================================
# 3 fully-connected layers: 8 -> 200 -> 200 -> 8, tanh activations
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
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

batch_size = 200
num_steps = 10000
N_train = X_train.shape[0]  # 8000

model.train()
for step in range(num_steps):
    # Sample a batch
    idx = torch.randint(0, N_train, (batch_size,))
    x_batch = X_train[idx]
    y_batch = Y_train[idx]
    
    pred = model(x_batch)
    loss = criterion(pred, y_batch)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# ============================================================
# Step 5: Compute and report the final scalar
# ============================================================
model.eval()
with torch.no_grad():
    pred_all = model(X_train)
    # MSE over all training observations: mean of squared Euclidean norms
    # nn.MSELoss with default reduction='mean' averages over all elements (8000*8)
    # But the spec says (1/N) * sum_i ||f(x_i) - y_i||^2
    # ||f(x_i) - y_i||^2 is sum over 8 dimensions
    # So it's (1/8000) * sum_i sum_j (f_j - y_j)^2
    # nn.MSELoss(reduction='mean') gives (1/(8000*8)) * sum
    # We need (1/8000) * sum = 8 * MSELoss_mean
    # Actually let me re-read: "L_baseline = (1/N) Σᵢ ‖ f_θ(qᵢ, pᵢ) − (∂q/∂t, ∂p/∂t)ᵢ ‖²"
    # ‖·‖² is squared Euclidean norm in R^8, so it's sum of 8 squared components
    # (1/N) * sum_i (sum_j (pred_ij - target_ij)^2)
    # This equals 8 * MSE_mean (where MSE_mean averages over all N*8 elements)
    
    residuals = pred_all - Y_train
    # Squared Euclidean norm per sample, then average over samples
    sq_norms = torch.sum(residuals**2, dim=1)  # (8000,)
    raw_loss = torch.mean(sq_norms).item()     # scalar
    
    candidate_result = raw_loss * 1e6

print(f"Raw train loss: {raw_loss}")
print(f"Candidate result (×10^6): {candidate_result}")

json.dump({"candidate_result": float(candidate_result)}, open("candidate.json", "w"))