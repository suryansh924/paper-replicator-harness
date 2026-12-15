import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import json

# Step 1: Implement the two-body ODE system
def two_body_rhs(t, state):
    x1, y1, x2, y2, px1, py1, px2, py2 = state
    m1 = m2 = g = 1.0
    mu = 0.5
    
    # dq/dt = p/mu
    dx1 = px1 / mu
    dy1 = py1 / mu
    dx2 = px2 / mu
    dy2 = py2 / mu
    
    # Force: dp1/dt = -g*m1*m2*(q1-q2)/|q1-q2|^3
    r_vec = np.array([x1 - x2, y1 - y2])
    r = np.sqrt(np.sum(r_vec**2))
    r3 = r**3
    
    dpx1 = -g * m1 * m2 * r_vec[0] / r3
    dpy1 = -g * m1 * m2 * r_vec[1] / r3
    dpx2 = g * m1 * m2 * r_vec[0] / r3
    dpy2 = g * m1 * m2 * r_vec[1] / r3
    
    return np.array([dx1, dy1, dx2, dy2, dpx1, dpy1, dpx2, dpy2])

# Step 2: Data generation
np.random.seed(42)
n_initial = 1000
n_select = 200
n_obs = 50
T_total = 20.0
t_eval = np.linspace(0, T_total, n_obs)

all_trajectories = []

for i in range(n_initial):
    r = np.random.uniform(0.5, 1.5)
    theta = np.random.uniform(0, 2 * np.pi)
    
    # Positions: COM at origin, each body at distance r/2 from COM
    x1 = (r / 2) * np.cos(theta)
    y1 = (r / 2) * np.sin(theta)
    x2 = -(r / 2) * np.cos(theta)
    y2 = -(r / 2) * np.sin(theta)
    
    # Circular orbit velocity: v = sqrt(g/(2r)) per body, tangential
    v = np.sqrt(1.0 / (2.0 * r))
    
    # Tangential direction (perpendicular to radial)
    vx1 = -v * np.sin(theta)
    vy1 = v * np.cos(theta)
    vx2 = v * np.sin(theta)
    vy2 = -v * np.cos(theta)
    
    # Add Gaussian noise sigma=0.05
    sigma = 0.05
    vx1 += np.random.normal(0, sigma)
    vy1 += np.random.normal(0, sigma)
    vx2 += np.random.normal(0, sigma)
    vy2 += np.random.normal(0, sigma)
    
    # Momenta: p = mu * v
    mu = 0.5
    px1 = mu * vx1
    py1 = mu * vy1
    px2 = mu * vx2
    py2 = mu * vy2
    
    state0 = np.array([x1, y1, x2, y2, px1, py1, px2, py2])
    
    sol = solve_ivp(two_body_rhs, [0, T_total], state0, method='RK45',
                    rtol=1e-9, atol=1e-9, t_eval=t_eval)
    
    if sol.success and sol.y.shape[1] == n_obs:
        all_trajectories.append(sol.y.T)  # shape (50, 8)

# Select 200 trajectories
if len(all_trajectories) < n_select:
    n_select = len(all_trajectories)

indices = np.random.choice(len(all_trajectories), n_select, replace=False)
trajectories = [all_trajectories[idx] for idx in indices]

# Step 3: Compute analytic derivative targets
states = np.array(trajectories)  # shape (200, 50, 8)
derivatives = np.zeros_like(states)
for i in range(n_select):
    for j in range(n_obs):
        derivatives[i, j] = two_body_rhs(0, states[i, j])

# Step 4: Split into train/test (80/20 over trajectories)
n_train_traj = 160
n_test_traj = 40

train_states = states[:n_train_traj].reshape(-1, 8)
train_derivs = derivatives[:n_train_traj].reshape(-1, 8)
test_states = states[n_train_traj:].reshape(-1, 8)
test_derivs = derivatives[n_train_traj:].reshape(-1, 8)

# Step 5: Implement the baseline neural network
class BaselineNet(nn.Module):
    def __init__(self):
        super().__init__()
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

torch.manual_seed(0)
model = BaselineNet()

# Step 6: Train the baseline model
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

train_states_t = torch.tensor(train_states, dtype=torch.float64)
train_derivs_t = torch.tensor(train_derivs, dtype=torch.float64)
test_states_t = torch.tensor(test_states, dtype=torch.float64)
test_derivs_t = torch.tensor(test_derivs, dtype=torch.float64)

model = model.double()

batch_size = 200
n_steps = 10000
n_train = train_states_t.shape[0]

# Epoch-based training with shuffling
steps_done = 0
while steps_done < n_steps:
    perm = torch.randperm(n_train)
    for start in range(0, n_train, batch_size):
        if steps_done >= n_steps:
            break
        idx = perm[start:start+batch_size]
        batch_x = train_states_t[idx]
        batch_y = train_derivs_t[idx]
        
        pred = model(batch_x)
        loss = criterion(pred, batch_y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        steps_done += 1

# Step 7: Evaluate test loss
model.eval()
with torch.no_grad():
    test_pred = model(test_states_t)
    test_loss = criterion(test_pred, test_derivs_t)

test_mse = test_loss.item()

# Step 8: Write out candidate_result
candidate_result = float(test_mse * 1e9)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
print(f"Test MSE: {test_mse:.2e}")
print(f"candidate_result (x1e9): {candidate_result:.4f}")