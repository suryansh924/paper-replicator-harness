import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json

# Step 1: Implement the ODE integrator for data generation
def mass_spring_ode(t, y):
    q, p = y
    return [p, -q]

def integrate_trajectory(q0, p0, t_eval):
    sol = solve_ivp(mass_spring_ode, [t_eval[0], t_eval[-1]], [q0, p0],
                    method='RK45', rtol=1e-9, atol=1e-9, t_eval=t_eval)
    return sol.y  # shape (2, 30)

# Step 2: Sample initial conditions and generate the dataset
np.random.seed(42)
torch.manual_seed(42)

n_trajectories = 50
n_obs = 30
T = 2 * np.pi
t_eval = np.linspace(0, T, n_obs)

energies = np.random.uniform(0.2, 1.0, n_trajectories)
angles = np.random.uniform(0, 2 * np.pi, n_trajectories)

q0s = np.sqrt(2 * energies) * np.cos(angles)
p0s = np.sqrt(2 * energies) * np.sin(angles)

# Generate clean trajectories
all_q = np.zeros((n_trajectories, n_obs))
all_p = np.zeros((n_trajectories, n_obs))

for i in range(n_trajectories):
    traj = integrate_trajectory(q0s[i], p0s[i], t_eval)
    all_q[i] = traj[0]
    all_p[i] = traj[1]

# Add Gaussian noise with sigma = 0.1
sigma = 0.1
noisy_q = all_q + np.random.normal(0, sigma, all_q.shape)
noisy_p = all_p + np.random.normal(0, sigma, all_p.shape)

# Compute analytic derivative targets at noisy states
# dq/dt = p, dp/dt = -q (evaluated at noisy coordinates)
target_dq = noisy_p.copy()
target_dp = -noisy_q.copy()

# Split into train (first 25) and test (last 25)
train_q = noisy_q[:25].reshape(-1, 1)
train_p = noisy_p[:25].reshape(-1, 1)
train_target_dq = target_dq[:25].reshape(-1, 1)
train_target_dp = target_dp[:25].reshape(-1, 1)

test_q = noisy_q[25:].reshape(-1, 1)
test_p = noisy_p[25:].reshape(-1, 1)
test_target_dq = target_dq[25:].reshape(-1, 1)
test_target_dp = target_dp[25:].reshape(-1, 1)

# Concatenate inputs and targets
train_X = np.concatenate([train_q, train_p], axis=1)  # (750, 2)
train_Y = np.concatenate([train_target_dq, train_target_dp], axis=1)  # (750, 2)
test_X = np.concatenate([test_q, test_p], axis=1)  # (750, 2)
test_Y = np.concatenate([test_target_dq, test_target_dp], axis=1)  # (750, 2)

# Convert to torch tensors
train_X_t = torch.tensor(train_X, dtype=torch.float32)
train_Y_t = torch.tensor(train_Y, dtype=torch.float32)
test_X_t = torch.tensor(test_X, dtype=torch.float32)
test_Y_t = torch.tensor(test_Y, dtype=torch.float32)

# Step 3: Define the baseline neural network
class BaselineNet(nn.Module):
    def __init__(self):
        super(BaselineNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 2)
        )
    def forward(self, x):
        return self.net(x)

# Step 4 & 5: Training loop and evaluation, multiple runs
n_runs = 5
test_losses = []

for run in range(n_runs):
    torch.manual_seed(run * 100 + 7)
    np.random.seed(run * 100 + 7)
    
    # Regenerate noise for each run to get independent datasets
    if run > 0:
        noisy_q_run = all_q + np.random.normal(0, sigma, all_q.shape)
        noisy_p_run = all_p + np.random.normal(0, sigma, all_p.shape)
        target_dq_run = noisy_p_run.copy()
        target_dp_run = -noisy_q_run.copy()
        
        tr_q = noisy_q_run[:25].reshape(-1, 1)
        tr_p = noisy_p_run[:25].reshape(-1, 1)
        tr_tdq = target_dq_run[:25].reshape(-1, 1)
        tr_tdp = target_dp_run[:25].reshape(-1, 1)
        te_q = noisy_q_run[25:].reshape(-1, 1)
        te_p = noisy_p_run[25:].reshape(-1, 1)
        te_tdq = target_dq_run[25:].reshape(-1, 1)
        te_tdp = target_dp_run[25:].reshape(-1, 1)
        
        tr_X = torch.tensor(np.concatenate([tr_q, tr_p], axis=1), dtype=torch.float32)
        tr_Y = torch.tensor(np.concatenate([tr_tdq, tr_tdp], axis=1), dtype=torch.float32)
        te_X = torch.tensor(np.concatenate([te_q, te_p], axis=1), dtype=torch.float32)
        te_Y = torch.tensor(np.concatenate([te_tdq, te_tdp], axis=1), dtype=torch.float32)
    else:
        tr_X = train_X_t
        tr_Y = train_Y_t
        te_X = test_X_t
        te_Y = test_Y_t
    
    model = BaselineNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    # Step 4: Training loop - 2000 steps, full batch
    model.train()
    for step in range(2000):
        optimizer.zero_grad()
        pred = model(tr_X)
        loss = torch.mean(torch.sum((pred - tr_Y) ** 2, dim=1))
        loss.backward()
        optimizer.step()
    
    # Step 5: Evaluate on test set
    model.eval()
    with torch.no_grad():
        pred_test = model(te_X)
        test_loss = torch.mean(torch.sum((pred_test - te_Y) ** 2, dim=1)).item()
    
    test_losses.append(test_loss)

# Compute mean test loss * 10^3
mean_test_loss = np.mean(test_losses)
candidate_result = float(mean_test_loss * 1e3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))