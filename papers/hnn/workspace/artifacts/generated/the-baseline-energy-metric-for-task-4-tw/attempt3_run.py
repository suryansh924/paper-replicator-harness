import json
import random
import numpy as np
import torch
import torch.nn as nn
import scipy.integrate

# Set random seeds for reproducibility
np.random.seed(0)
torch.manual_seed(0)
random.seed(0)

# 1. Two-body Hamiltonian simulator and dataset generation
# System parameters
m1 = 1.0
m2 = 1.0
g = 1.0
mu = (m1 * m2) / (m1 + m2)

def two_body_dynamics(t, state):
    q1 = state[0:2]
    q2 = state[2:4]
    p1 = state[4:6]
    p2 = state[6:8]
    
    q_diff = q1 - q2
    dist_sq = np.sum(q_diff**2)
    dist = np.sqrt(dist_sq)
    
    r4 = dist_sq * dist_sq
    if r4 < 1e-12:
        r4 = 1e-12
        
    dp1 = 2.0 * g * m1 * m2 * q_diff / r4
    dp2 = -2.0 * g * m1 * m2 * q_diff / r4
    
    dq1 = p1 / mu
    dq2 = p2 / mu
    
    return np.concatenate([dq1, dq2, dp1, dp2])

def compute_total_energy(q1, q2, p1, p2):
    p_cm = p1 + p2
    term1 = np.sum(p_cm**2, axis=-1) / (m1 + m2)
    term2 = (np.sum(p1**2, axis=-1) + np.sum(p2**2, axis=-1)) / (2.0 * mu)
    q_diff = q1 - q2
    dist_sq = np.sum(q_diff**2, axis=-1)
    dist_sq = np.maximum(dist_sq, 1e-12)
    term3 = (g * m1 * m2) / dist_sq
    return term1 + term2 + term3

num_trajectories = 200
num_steps = 50
dt = 0.05

all_trajectories = []

for i in range(num_trajectories):
    r = np.random.uniform(0.5, 1.5)
    theta = np.random.uniform(0, 2 * np.pi)
    q1 = np.array([-0.5 * r * np.cos(theta), -0.5 * r * np.sin(theta)])
    q2 = np.array([0.5 * r * np.cos(theta), 0.5 * r * np.sin(theta)])
    
    v_mag = np.sqrt(2.0 * g * m1 * m2 / (mu * r**3)) * (r / 2.0)
    
    q_diff = q2 - q1
    unit_q = q_diff / np.linalg.norm(q_diff)
    unit_v = np.array([-unit_q[1], unit_q[0]])
    
    p1 = -mu * v_mag * unit_v
    p2 = mu * v_mag * unit_v
    
    noise_scale = np.sqrt(0.05)
    q1 += np.random.normal(0, noise_scale, 2)
    q2 += np.random.normal(0, noise_scale, 2)
    p1 += np.random.normal(0, noise_scale, 2)
    p2 += np.random.normal(0, noise_scale, 2)
    
    cm_q = (m1 * q1 + m2 * q2) / (m1 + m2)
    q1 -= cm_q
    q2 -= cm_q
    
    p_tot = p1 + p2
    p1 -= p_tot / 2.0
    p2 -= p_tot / 2.0
    
    init_state = np.concatenate([q1, q2, p1, p2])
    
    t_eval = np.linspace(0, (num_steps - 1) * dt, num_steps)
    sol = scipy.integrate.solve_ivp(two_body_dynamics, [0, t_eval[-1]], init_state, t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-6)
    traj = sol.y.T
    if len(traj) < num_steps:
        pad = np.repeat(traj[-1:], num_steps - len(traj), axis=0)
        traj = np.concatenate([traj, pad], axis=0)
    all_trajectories.append(traj[:num_steps])

all_trajectories = np.array(all_trajectories)

# 2. 80/20% train/test split over trajectories
split_idx = int(0.8 * num_trajectories)
train_traj = all_trajectories[:split_idx]
test_traj = all_trajectories[split_idx:]

train_states = train_traj[:, :-1, :].reshape(-1, 8)
next_states = train_traj[:, 1:, :].reshape(-1, 8)
train_derivatives = (next_states - train_states) / dt

# 3. Build baseline model
class BaselineModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 8)
        )
    def forward(self, x):
        return self.net(x)

baseline_model = BaselineModel()
optimizer = torch.optim.Adam(baseline_model.parameters(), lr=1e-3)

# 4. Train baseline model
train_tensor_x = torch.tensor(train_states, dtype=torch.float32)
train_tensor_y = torch.tensor(train_derivatives, dtype=torch.float32)

dataset = torch.utils.data.TensorDataset(train_tensor_x, train_tensor_y)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=200, shuffle=True, drop_last=True)

baseline_model.train()
iterator = iter(dataloader)
for step in range(10000):
    try:
        batch_x, batch_y = next(iterator)
    except StopIteration:
        iterator = iter(dataloader)
        batch_x, batch_y = next(iterator)
        
    optimizer.zero_grad()
    pred_y = baseline_model(batch_x)
    loss = nn.functional.mse_loss(pred_y, batch_y)
    loss.backward()
    optimizer.step()

# 5. Evaluation & Energy Metric
random_test_idx = np.random.randint(0, len(test_traj))
test_initial_state = test_traj[random_test_idx, 0, :]
t_span = (0, (num_steps - 1) * dt)
t_eval = np.linspace(t_span[0], t_span[1], num_steps)

true_sol = scipy.integrate.solve_ivp(two_body_dynamics, t_span, test_initial_state, t_eval=t_eval, method='RK45', rtol=1e-9, atol=1e-9)
true_states_integrated = true_sol.y.T

true_q1 = true_states_integrated[:, 0:2]
true_q2 = true_states_integrated[:, 2:4]
true_p1 = true_states_integrated[:, 4:6]
true_p2 = true_states_integrated[:, 6:8]
true_energies = compute_total_energy(true_q1, true_q2, true_p1, true_p2)

def baseline_ode(t, state):
    state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    baseline_model.eval()
    with torch.no_grad():
        deriv = baseline_model(state_t).squeeze(0).numpy()
    return deriv

baseline_sol = scipy.integrate.solve_ivp(baseline_ode, t_span, test_initial_state, t_eval=t_eval, method='RK45', rtol=1e-9, atol=1e-9)
base_states_integrated = baseline_sol.y.T

if len(base_states_integrated) < num_steps:
    pad = np.repeat(base_states_integrated[-1:], num_steps - len(base_states_integrated), axis=0)
    base_states_integrated = np.concatenate([base_states_integrated, pad], axis=0)

base_q1 = base_states_integrated[:, 0:2]
base_q2 = base_states_integrated[:, 2:4]
base_p1 = base_states_integrated[:, 4:6]
base_p2 = base_states_integrated[:, 6:8]
pred_energies = compute_total_energy(base_q1, base_q2, base_p1, base_p2)

energy_mse = float(np.mean((true_energies - pred_energies)**2))
candidate_result = energy_mse * 1e3

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))