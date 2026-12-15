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
    # state: [q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y]
    q1 = state[0:2]
    q2 = state[2:4]
    p1 = state[4:6]
    p2 = state[6:8]
    
    q_diff = q1 - q2
    dist_sq = np.sum(q_diff**2)
    dist = np.sqrt(dist_sq)
    
    # Potential V = g * m1 * m2 / |q1 - q2|^2
    # Force on q1: F1 = - dV / dq1 = - g * m1 * m2 * (-2) (q1 - q2) / |q1 - q2|^4
    # Let's check the Hamiltonian definition:
    # H = |p_CM|^2 / (m1+m2) + (|p1|^2 + |p2|^2)/(2mu) + g m1 m2 / |q1 - q2|^2
    # Hamilton's equations:
    # dq_i / dt = dH / dp_i = p_i / mu
    # dp_i / dt = - dH / dq_i
    
    # dH / dq1 = - 2 * g * m1 * m2 * (q1 - q2) / |q1 - q2|^3 ??? Wait.
    # Let's check the potential term: U = g * m1 * m2 / |q1 - q2|^2.
    # Let r = |q1 - q2| = sqrt((q1x-q2x)^2 + (q1y-q2y)^2).
    # U = g * m1 * m2 / r^2.
    # dU / dq1 = (dU / dr) * (dr / dq1) = (-2 g m1 m2 / r^3) * ((q1 - q2) / r) = -2 g m1 m2 (q1 - q2) / r^4.
    # Let's verify with the Hamiltonian:
    # dp1/dt = - dH/dq1 = - dU/dq1 = 2 g m1 m2 (q1 - q2) / |q1 - q2|^4.
    # dp2/dt = - dH/dq2 = + dU/dq1 = - 2 g m1 m2 (q1 - q2) / |q1 - q2|^4.
    
    r4 = dist_sq * dist_sq
    if r4 < 1e-12:
        r4 = 1e-12
        
    dp1 = 2.0 * g * m1 * m2 * q_diff / r4
    dp2 = -2.0 * g * m1 * m2 * q_diff / r4
    
    dq1 = p1 / mu
    dq2 = p2 / mu
    
    return np.concatenate([dq1, dq2, dp1, dp2])

def compute_total_energy(q1, q2, p1, p2):
    # H = (|p1|^2 + |p2|^2) / (2mu) + g * m1 * m2 / |q1 - q2|^2
    # Note: p_CM = p1 + p2 = 0 in our setup, and momentum term in H uses (|p1|^2 + |p2|^2)/(2mu).
    # Let's follow the H equation from spec:
    # H = |p_CM|^2 / (m1 + m2) + (|p1|^2 + |p2|^2)/(2mu) + g m1 m2 / |q1 - q2|^2
    # Since p_CM = 0, first term is 0.
    p_cm = p1 + p2
    term1 = np.sum(p_cm**2, axis=-1) / (m1 + m2)
    term2 = (np.sum(p1**2, axis=-1) + np.sum(p2**2, axis=-1)) / (2.0 * mu)
    q_diff = q1 - q2
    dist_sq = np.sum(q_diff**2, axis=-1)
    dist_sq = np.maximum(dist_sq, 1e-12)
    term3 = (g * m1 * m2) / dist_sq
    return term1 + term2 + term3

# Generate dataset: 1000 near-circular trajectories? Wait, the spec says:
# "Generate 1000 near-circular trajectories... Use 4th-order Runge-Kutta integration to find 200 trajectories of 50 observations each."
# Let's interpret: generate 200 trajectories of 50 observations each (to match "200 trajectories of 50 observations each" or 1000 total trajectories? "Generate 1000 near-circular trajectories. ... find 200 trajectories of 50 observations each." Wait, 200 * 50 = 10005? No, 200 trajectories with 50 observations = 10,000 points. Or maybe generate 200 trajectories, each of length 50 observations. Let's create 200 trajectories of 50 observations each).
num_trajectories = 200
num_steps = 50
dt = 0.05

all_trajectories = [] # list of arrays of shape (50, 8)

for i in range(num_trajectories):
    # Initial radius in [0.5, 1.5]
    r = np.random.uniform(0.5, 1.5)
    # Place masses symmetrically around CM = 0
    # q1 = (-r/2, 0), q2 = (r/2, 0) in polar/cartesian
theta = np.random.uniform(0, 2 * np.pi)
    q1 = np.array([-0.5 * r * np.cos(theta), -0.5 * r * np.sin(theta)])
    q2 = np.array([0.5 * r * np.cos(theta), 0.5 * r * np.sin(theta)])
    
    # For circular orbit: Centripetal force = gravitational force
    # F = 2 * g * m1 * m2 / r^3 (magnitude of force on each particle)
    # v = sqrt(F * r / m) ... let's set velocities for circular orbit analytically or approximately
    # Force magnitude F = g * m1 * m2 / r^2? Wait, dU/dr = -2 g m1 m2 / r^3, so force magnitude is 2 g m1 m2 / r^3? 
    # Let's use standard circular orbit velocity for potential U = k / r^2: 
    # Actually, let's just use the exact orbital speed for U = k / r^2:
    # F_mag = 2 * g * m1 * m2 / r^3 (inwards on each particle from the other)
    # m * v^2 / r = F_mag => v = sqrt(F_mag * (r/2) / m)? 
    # Let's keep it simple: velocity perpendicular to position vector with magnitude for circular orbit:
    # v_mag = np.sqrt(2.0 * g * m2 / (r^3 * mu)) * (r/2) -- let's compute precisely:
    # Acceleration a = F / mu = (2 * g * m1 * m2 / r^4) * (q2 - q1) / r ? 
    # Let's use standard initialization: v_mag = np.sqrt(2.0 * g * m1 * m2 / (mu * r**3)) * (r / 2.0)
    v_mag = np.sqrt(2.0 * g * m1 * m2 / (mu * r**3)) * (r / 2.0)
    
    # Perpendicular direction to q_diff
    q_diff = q2 - q1
    unit_q = q_diff / np.linalg.norm(q_diff)
    unit_v = np.array([-unit_q[1], unit_q[0]])
    
    p1 = -mu * v_mag * unit_v
    p2 = mu * v_mag * unit_v
    
    # Add Gaussian noise scaled by sigma^2 = 0.05 to initial velocities/positions or state
    # Spec: "Choose initial velocities that give perfectly circular orbits, then add Gaussian noise scaled by sigma^2 = 0.05."
    # (sigma = sqrt(0.05))
    noise_scale = np.sqrt(0.05)
    q1 += np.random.normal(0, noise_scale, 2)
    q2 += np.random.normal(0, noise_scale, 2)
    p1 += np.random.normal(0, noise_scale, 2)
    p2 += np.random.normal(0, noise_scale, 2)
    
    # Center of mass zero, total momentum zero adjustment
    cm_q = (m1 * q1 + m2 * q2) / (m1 + m2)
    q1 -= cm_q
    q2 -= cm_q
    
    p_tot = p1 + p2
    p1 -= p_tot / 2.0
    p2 -= p_tot / 2.0
    
    init_state = np.concatenate([q1, q2, p1, p2])
    
    # Integrate using RK4 for 50 observations
    t_eval = np.linspace(0, (num_steps - 1) * dt, num_steps)
    sol = scipy.integrate.solve_ivp(two_body_dynamics, [0, t_eval[-1]], init_state, t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-6)
    traj = sol.y.T # shape (50, 8)
    if len(traj) < num_steps:
        # pad if solver stopped early
        pad = np.repeat(traj[-1:], num_steps - len(traj), axis=0)
        traj = np.concatenate([traj, pad], axis=0)
    all_trajectories.append(traj[:num_steps])

all_trajectories = np.array(all_trajectories) # shape (200, 50, 8)

# 2. 80/20% train/test split over trajectories
split_idx = int(0.8 * num_trajectories)
train_traj = all_trajectories[:split_idx] # (160, 50, 8)
test_traj = all_trajectories[split_idx:]   # (40, 50, 8)

# Prepare training data (transitions: state t -> state t+1 derivatives or finite differences)
# Baseline model takes (q, p) and outputs (dq/dt, dp/dt)
train_states = train_traj[:, :-1, :].reshape(-1, 8) # (160 * 49, 8)
next_states = train_traj[:, 1:, :].reshape(-1, 8)
train_derivatives = (next_states - train_states) / dt

test_states = test_traj[:, :-1, :].reshape(-1, 8)
test_next_states = test_traj[:, 1:, :]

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
# Batch size: 200, epochs / iterations: 10,000 gradient steps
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
# "integrate the models according to Equation 1 starting from a random test point using scipy.integrate.solve_ivp with a fourth-order Runge-Kutta method (RK45 or equivalent RK4) and error tolerance set to 10^{-9}."
# "compute the energy metric (MSE between true and predicted total energies over integrated trajectories), and multiply the result by 10^3."

# Pick a random test point from test set (initial state of a test trajectory)
random_test_idx = np.random.randint(0, len(test_traj))
test_initial_state = test_traj[random_test_idx, 0, :]
t_span = (0, (num_steps - 1) * dt)
t_eval = np.linspace(t_span[0], t_span[1], num_steps)

# True trajectory integration for reference or true energy calculation over the integration span
true_sol = scipy.integrate.solve_ivp(two_body_dynamics, t_span, test_initial_state, t_eval=t_eval, method='RK4', rtol=1e-9, atol=1e-9)
true_states_integrated = true_sol.y.T # (50, 8)

true_q1 = true_states_integrated[:, 0:2]
true_q2 = true_states_integrated[:, 2:4]
true_p1 = true_states_integrated[:, 4:6]
true_p2 = true_states_integrated[:, 6:8]
true_energies = compute_total_energy(true_q1, true_q2, true_p1, true_p2)

# Baseline model integration
def baseline_ode(t, state):
    state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    baseline_model.eval()
    with torch.no_grad():
        deriv = baseline_model(state_t).squeeze(0).numpy()
    return deriv

baseline_sol = scipy.integrate.solve_ivp(baseline_ode, t_span, test_initial_state, t_eval=t_eval, method='RK4', rtol=1e-9, atol=1e-9)
base_states_integrated = baseline_sol.y.T

if len(base_states_integrated) < num_steps:
    pad = np.repeat(base_states_integrated[-1:], num_steps - len(base_states_integrated), axis=0)
    base_states_integrated = np.concatenate([base_states_integrated, pad], axis=0)

base_q1 = base_states_integrated[:, 0:2]
base_q2 = base_states_integrated[:, 2:4]
base_p1 = base_states_integrated[:, 4:6]
base_p2 = base_states_integrated[:, 6:8]
pred_energies = compute_total_energy(base_q1, base_q2, base_p1, base_p2)

# MSE between true and predicted total energies over integrated trajectories
energy_mse = float(np.mean((true_energies - pred_energies)**2))
candidate_result = energy_mse * 1e3

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))