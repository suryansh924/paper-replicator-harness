import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json

# ============================================================
# Step 1: Implement the ODE integrator for data generation
# ============================================================
def mass_spring_ode(t, y):
    q, p = y
    return [p, -q]

def integrate_trajectory(q0, p0, t_eval):
    sol = solve_ivp(mass_spring_ode, [t_eval[0], t_eval[-1]], [q0, p0],
                    method='RK45', rtol=1e-9, atol=1e-9, t_eval=t_eval)
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")
    return sol.y  # shape (2, 30)

# ============================================================
# Step 2: Sample initial conditions and generate the dataset
# ============================================================
n_trajectories = 50
n_obs = 30
T = 2 * np.pi
t_eval = np.linspace(0, T, n_obs)
sigma = 0.1

# Generate clean trajectories (shared across runs)
# Use a fixed seed for IC sampling
rng_ic = np.random.RandomState(42)
energies = rng_ic.uniform(0.2, 1.0, n_trajectories)
angles = rng_ic.uniform(0, 2 * np.pi, n_trajectories)

q0s = np.sqrt(2 * energies) * np.cos(angles)
p0s = np.sqrt(2 * energies) * np.sin(angles)

all_q = np.zeros((n_trajectories, n_obs))
all_p = np.zeros((n_trajectories, n_obs))

for i in range(n_trajectories):
    traj = integrate_trajectory(q0s[i], p0s[i], t_eval)
    all_q[i] = traj[0]
    all_p[i] = traj[1]

# ============================================================
# Step 3: Define the baseline neural network
# ============================================================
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

# ============================================================
# Steps 4 & 5: Training loop and evaluation, multiple runs
# ============================================================
n_runs = 5
test_losses = []

for run in range(n_runs):
    # Independent noise for each run
    rng_noise = np.random.RandomState(run * 1000 + 7)
    noisy_q = all_q + rng_noise.normal(0, sigma, all_q.shape)
    noisy_p = all_p + rng_noise.normal(0, sigma, all_p.shape)

    # Analytic derivative targets at noisy states
    target_dq = noisy_p.copy()
    target_dp = -noisy_q.copy()

    # Split: first 25 train, last 25 test
    train_X = np.stack([noisy_q[:25].ravel(), noisy_p[:25].ravel()], axis=1)
    train_Y = np.stack([target_dq[:25].ravel(), target_dp[:25].ravel()], axis=1)
    test_X = np.stack([noisy_q[25:].ravel(), noisy_p[25:].ravel()], axis=1)
    test_Y = np.stack([target_dq[25:].ravel(), target_dp[25:].ravel()], axis=1)

    tr_X = torch.tensor(train_X, dtype=torch.float64)
    tr_Y = torch.tensor(train_Y, dtype=torch.float64)
    te_X = torch.tensor(test_X, dtype=torch.float64)
    te_Y = torch.tensor(test_Y, dtype=torch.float64)

    # Set torch seed for weight initialization
    torch.manual_seed(run * 2000 + 13)

    model = BaselineNet().double()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Step 4: Training - 2000 full-batch Adam steps
    model.train()
    for step in range(2000):
        optimizer.zero_grad()
        pred = model(tr_X)
        # Loss: mean over examples of sum of squared errors across 2 dims
        loss = torch.mean(torch.sum((pred - tr_Y) ** 2, dim=1))
        loss.backward()
        optimizer.step()

    # Step 5: Evaluate on test set
    model.eval()
    with torch.no_grad():
        pred_test = model(te_X)
        test_loss = torch.mean(torch.sum((pred_test - te_Y) ** 2, dim=1)).item()

    test_losses.append(test_loss)
    print(f"Run {run+1}/{n_runs}: test_loss = {test_loss:.6f}, x1e3 = {test_loss*1e3:.4f}")

# Compute mean test loss * 10^3
mean_test_loss = float(np.mean(test_losses))
candidate_result = float(mean_test_loss * 1e3)
print(f"\nMean test loss x 10^3 = {candidate_result:.4f}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))