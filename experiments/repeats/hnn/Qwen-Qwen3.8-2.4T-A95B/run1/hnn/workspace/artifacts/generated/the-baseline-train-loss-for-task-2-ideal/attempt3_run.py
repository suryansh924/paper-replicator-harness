import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import json

# Step 1: Implement the pendulum ODE and trajectory generator
def pendulum_ode(t, y):
    q, p = y
    dqdt = p
    dpdt = -6.0 * np.sin(q)
    return [dqdt, dpdt]

def generate_trajectory(q0, p0, t_span=(0, 10), n_obs=30):
    t_eval = np.linspace(t_span[0], t_span[1], n_obs)
    sol = solve_ivp(pendulum_ode, t_span, [q0, p0], method='RK45',
                    t_eval=t_eval, rtol=1e-9, atol=1e-9)
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")
    q_vals = sol.y[0]
    p_vals = sol.y[1]
    # Analytic derivatives from noiseless trajectory
    dqdt_vals = p_vals.copy()
    dpdt_vals = -6.0 * np.sin(q_vals)
    return q_vals, p_vals, dqdt_vals, dpdt_vals

# Step 2: Energy-based initial-condition sampling
def hamiltonian(q, p):
    # H = 2*m*g*l*(1 - cos(q)) + l^2*p^2/(2*m) with m=1, l=1, g=3
    return 2.0 * 1.0 * 3.0 * (1.0 - np.cos(q)) + p**2 / 2.0

def sample_initial_conditions(n_samples, energy_range=(1.3, 2.3), rng=None):
    if rng is None:
        rng = np.random.default_rng()
    ics = []
    while len(ics) < n_samples:
        # Sample energy uniformly
        E = rng.uniform(energy_range[0], energy_range[1])
        # For a given energy E: 6*(1-cos(q)) + p^2/2 = E
        # Max potential energy is 12 (at q=pi), so E in [1.3, 2.3] means
        # the pendulum doesn't go over the top
        # 6*(1-cos(q)) <= E => cos(q) >= 1 - E/6
        # q_max = arccos(1 - E/6)
        cos_q_min = 1.0 - E / 6.0
        if cos_q_min < -1.0:
            cos_q_min = -1.0
        q_max = np.arccos(cos_q_min)
        # Sample q uniformly in [-q_max, q_max]
        q0 = rng.uniform(-q_max, q_max)
        # p^2/2 = E - 6*(1-cos(q0))
        p_sq = 2.0 * (E - 6.0 * (1.0 - np.cos(q0)))
        if p_sq < 0:
            continue
        p0 = np.sqrt(p_sq) * rng.choice([-1, 1])
        # Verify energy
        H_check = hamiltonian(q0, p0)
        if abs(H_check - E) < 1e-6:
            ics.append((q0, p0))
    return ics

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)
rng = np.random.default_rng(42)

# Generate initial conditions
train_ics = sample_initial_conditions(25, rng=rng)
test_ics = sample_initial_conditions(25, rng=rng)

# Generate trajectories
def generate_dataset(ics, n_obs=30):
    all_q = []
    all_p = []
    all_dqdt = []
    all_dpdt = []
    for (q0, p0) in ics:
        q_vals, p_vals, dqdt_vals, dpdt_vals = generate_trajectory(q0, p0, n_obs=n_obs)
        all_q.append(q_vals)
        all_p.append(p_vals)
        all_dqdt.append(dqdt_vals)
        all_dpdt.append(dpdt_vals)
    all_q = np.concatenate(all_q)
    all_p = np.concatenate(all_p)
    all_dqdt = np.concatenate(all_dqdt)
    all_dpdt = np.concatenate(all_dpdt)
    return all_q, all_p, all_dqdt, all_dpdt

train_q, train_p, train_dqdt, train_dpdt = generate_dataset(train_ics)
test_q, test_p, test_dqdt, test_dpdt = generate_dataset(test_ics)

# Step 3: Add Gaussian noise with sigma = 0.1
sigma = 0.1
noise_q = rng.normal(0, sigma, train_q.shape)
noise_p = rng.normal(0, sigma, train_p.shape)
noise_dqdt = rng.normal(0, sigma, train_dqdt.shape)
noise_dpdt = rng.normal(0, sigma, train_dpdt.shape)

train_q_noisy = train_q + noise_q
train_p_noisy = train_p + noise_p
train_dqdt_noisy = train_dqdt + noise_dqdt
train_dpdt_noisy = train_dpdt + noise_dpdt

# Input: (q, p) with noise; Target: (dq/dt, dp/dt) with noise
X_train = np.stack([train_q_noisy, train_p_noisy], axis=1)  # (750, 2)
Y_train = np.stack([train_dqdt_noisy, train_dpdt_noisy], axis=1)  # (750, 2)

# Convert to torch tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
Y_train_t = torch.tensor(Y_train, dtype=torch.float32)

# Step 4: Build the baseline neural network
class BaselineNet(nn.Module):
    def __init__(self):
        super(BaselineNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 2)
        )
    def forward(self, x):
        return self.net(x)

model = BaselineNet()

# Step 5: Train the baseline model
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

model.train()
for step in range(2000):
    optimizer.zero_grad()
    pred = model(X_train_t)
    # Loss: mean over all 750 samples of sum of squared errors per sample
    # L = mean_i [ (dq_pred_i - dq_true_i)^2 + (dp_pred_i - dp_true_i)^2 ]
    diff = pred - Y_train_t
    loss = torch.mean(torch.sum(diff ** 2, dim=1))
    loss.backward()
    optimizer.step()

# Step 6: Compute and report the final training loss
model.eval()
with torch.no_grad():
    pred = model(X_train_t)
    diff = pred - Y_train_t
    final_loss = torch.mean(torch.sum(diff ** 2, dim=1))

candidate_result = float(1000.0 * final_loss.item())

print(f"Final training loss: {final_loss.item():.6f}")
print(f"candidate_result (loss * 1000): {candidate_result:.6f}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))