import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import json

# ============================================================
# Step 1: Implement the two-body ODE system
# ============================================================
# H = |p1|^2/(2*m1) + |p2|^2/(2*m2) + g*m1*m2/|q1-q2|
# With m1=m2=g=1:
# dq1/dt = p1, dq2/dt = p2
# dp1/dt = -dH/dq1 = (q1-q2)/|q1-q2|^3
# dp2/dt = -dH/dq2 = -(q1-q2)/|q1-q2|^3

def two_body_rhs(t, state):
    x1, y1, x2, y2, px1, py1, px2, py2 = state
    dx = x1 - x2
    dy = y1 - y2
    r = np.sqrt(dx**2 + dy**2)
    r3 = r**3
    return np.array([px1, py1, px2, py2, dx/r3, dy/r3, -dx/r3, -dy/r3])

# ============================================================
# Step 2: Generate the dataset
# ============================================================
np.random.seed(42)
torch.manual_seed(42)

num_trajectories = 200
num_obs = 50
sigma = np.sqrt(0.05)  # sigma^2 = 0.05

all_states = []
all_targets = []

for i in range(num_trajectories):
    r = np.random.uniform(0.5, 1.5)
    
    # Circular orbit: each body at distance r/2 from COM
    # Centripetal: v^2/(r/2) = G*M_other/r^2 = 1/r^2
    # v = 1/sqrt(2r), p = m*v = 1/sqrt(2r)
    v_circ = 1.0 / np.sqrt(2.0 * r)
    
    # Positions: q1=(r/2,0), q2=(-r/2,0); momenta perpendicular
    x1, y1 = r/2, 0.0
    x2, y2 = -r/2, 0.0
    px1, py1 = 0.0, v_circ
    px2, py2 = 0.0, -v_circ
    
    # Perturb velocities with Gaussian noise (std = sqrt(0.05))
    px1 += sigma * np.random.randn()
    py1 += sigma * np.random.randn()
    px2 += sigma * np.random.randn()
    py2 += sigma * np.random.randn()
    
    state0 = np.array([x1, y1, x2, y2, px1, py1, px2, py2])
    
    # Integrate for one orbital period
    # omega = v/(r/2) = sqrt(2)/r^{3/2}, T = 2*pi/omega
    T_period = 2 * np.pi * r**1.5 / np.sqrt(2.0)
    t_eval = np.linspace(0, T_period, num_obs)
    
    sol = solve_ivp(two_body_rhs, [0, T_period], state0, method='RK45',
                    rtol=1e-9, atol=1e-12, t_eval=t_eval)
    
    if sol.status != 0 or sol.y.shape[1] < num_obs:
        sol = solve_ivp(two_body_rhs, [0, T_period], state0, method='DOP853',
                        rtol=1e-9, atol=1e-12, t_eval=t_eval)
    
    states = sol.y.T  # (50, 8)
    
    # Compute analytic targets at every observation
    targets = np.array([two_body_rhs(0, states[j]) for j in range(states.shape[0])])
    
    all_states.append(states)
    all_targets.append(targets)

all_states = np.array(all_states)   # (200, 50, 8)
all_targets = np.array(all_targets) # (200, 50, 8)

# ============================================================
# Step 3: Split into train/test (80/20 over trajectories)
# ============================================================
perm = np.random.permutation(num_trajectories)
train_idx = perm[:160]
test_idx = perm[160:]

train_states = all_states[train_idx].reshape(-1, 8)   # (8000, 8)
train_targets = all_targets[train_idx].reshape(-1, 8) # (8000, 8)

X_train = torch.tensor(train_states, dtype=torch.float32)
Y_train = torch.tensor(train_targets, dtype=torch.float32)

# ============================================================
# Step 4: Build and train the baseline NN
# ============================================================
# "3 fully-connected layers, 200 hidden units per layer, tanh activations"
# Interpretation: 3 hidden layers of 200 units each (8->200->200->200->8)
class BaselineNN(nn.Module):
    def __init__(self):
        super(BaselineNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 8)
        )
    def forward(self, x):
        return self.net(x)

model = BaselineNN()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

batch_size = 200
num_steps = 10000
N_train = X_train.shape[0]

model.train()
for step in range(num_steps):
    idx = torch.randint(0, N_train, (batch_size,))
    x_batch = X_train[idx]
    y_batch = Y_train[idx]
    
    pred = model(x_batch)
    # MSE: mean over batch of squared Euclidean norms in R^8
    loss = torch.mean(torch.sum((pred - y_batch)**2, dim=1))
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# ============================================================
# Step 5: Compute and report the final scalar
# ============================================================
model.eval()
with torch.no_grad():
    pred_all = model(X_train)
    residuals = pred_all - Y_train
    sq_norms = torch.sum(residuals**2, dim=1)
    raw_loss = torch.mean(sq_norms).item()

candidate_result = raw_loss * 1e6

print(f"Raw train loss: {raw_loss}")
print(f"Candidate result (x10^6): {candidate_result}")

json.dump({"candidate_result": float(candidate_result)}, open("candidate.json", "w"))