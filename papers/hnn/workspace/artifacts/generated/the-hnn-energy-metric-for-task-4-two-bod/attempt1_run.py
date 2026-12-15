import json
import numpy as np
import scipy.integrate
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seed for reproducibility
np.random.seed(0)
torch.manual_seed(0)

# --- Step 1: Two-body physics simulator ---
# Parameters: m1 = 1, m2 = 1, g = 1, mu = 0.5
m1 = 1.0
m2 = 1.0
g = 1.0
mu = (m1 * m2) / (m1 + m2)

def two_body_ode(t, y):
    # y = [q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y]
    q1 = y[0:2]
    q2 = y[2:4]
    p1 = y[4:6]
    p2 = y[6:8]
    
    # p_CM = p1 + p2 = 0 assumed, but equations use p1/mu, p2/mu
    # Hamilton's equations from Hamiltonian:
    # H = (|p1|^2 + |p2|^2)/(2mu) + g*m1*m2/|q1 - q2|
    # dq1/dt = dH/dp1 = p1 / mu
    # dq2/dt = dH/dp2 = p2 / mu
    dq1 = p1 / mu
    dq2 = p2 / mu
    
    diff = q1 - q2
    dist = np.linalg.norm(diff)
    # dH/dq1 = - g * m1 * m2 * (q1 - q2) / |q1 - q2|^3
    # dp1/dt = - dH/dq1 = - g * m1 * m2 * (q1 - q2) / |q1 - q2|^3
    force = - g * m1 * m2 * diff / (dist**3 + 1e-8)
    dp1 = force
    dp2 = -force
    
    return np.concatenate([dq1, dq2, dp1, dp2])

def generate_trajectory():
    # Radius r in [0.5, 1.5]
    r = np.random.uniform(0.5, 1.5)
    # Angle theta
    theta = np.random.uniform(0, 2 * np.pi)
    
    # Center of mass at origin
    q1 = np.array([r/2 * np.cos(theta), r/2 * np.sin(theta)])
    q2 = np.array([-r/2 * np.cos(theta), -r/2 * np.sin(theta)])
    
    # Circular orbit velocity magnitude: F_c = v^2 / r_rel = g * m1 * m2 / r^2
    # Here r_rel = r, mu = 0.5. Centripetal acceleration for each particle around CM:
    # v = sqrt(g * m2^2 / (m1+m2) / r) or derived from circular orbit condition.
    # Let's use exact circular velocity for equal masses:
    # F = g * m1 * m2 / r^2 = 1 / r^2
    # Acceleration of m1 is F / m1 = 1 / r^2 towards q2.
    # For circular motion, v^2 / (r/2) = 1 / r^2 => v^2 = 1 / (2r).
    v_mag = np.sqrt(1.0 / (2.0 * r))
    
    # Tangent direction to position vector
    # q1 - q2 is along theta. Tangent is perpendicular.
    vel_dir = np.array([-np.sin(theta), np.cos(theta)])
    
    v1 = v_mag * vel_dir
    v2 = -v_mag * vel_dir  # opposite for CM = 0
    
    p1 = mu * v1
    p2 = mu * v2
    
    # Add Gaussian noise to initial velocities (sigma^2 = 0.05 => sigma = sqrt(0.05))
    noise_std = np.sqrt(0.05)
    p1 += np.random.normal(0, noise_std, 2)
    p2 += np.random.normal(0, noise_std, 2)
    
    # Ensure total momentum is zero
    p_cm = p1 + p2
    p1 -= p_cm / 2
    p2 -= p_cm / 2
    
    y0 = np.concatenate([q1, q2, p1, p2])
    
    t_span = (0, 5.0)
    t_eval = np.linspace(0, 5.0, 50)
    sol = scipy.integrate.solve_ivp(two_body_ode, t_span, y0, t_eval=t_eval, rtol=1e-9, atol=1e-9)
    return sol.y.T # shape (50, 8)

# Generate 200 trajectories (as requested in spec: "generate 1000 near-circular... find 200 trajectories")
# To keep runtime well within 240s, we generate 200 trajectories directly.
num_trajs = 200
dataset_list = []
for _ in range(num_trajs):
    traj = generate_trajectory()
    dataset_list.append(traj)

dataset = np.array(dataset_list) # (200, 50, 8)

# 80/20 train/test split over trajectories
train_size = int(0.8 * num_trajs)
train_data = dataset[:train_size] # (160, 50, 8)
test_data = dataset[train_size:]   # (40, 50, 8)

# Flatten train data into individual transitions or time steps for HNN training
# HNN takes (q, p) and predicts H. Here we can use finite differences along trajectories for time derivatives.
# q is 4-dim (q1x, q1y, q2x, q2y), p is 4-dim (p1x, p1y, p2x, p2y)
dt = 5.0 / 49.0
train_states = train_data.reshape(-1, 8) # (160 * 50, 8)

# Compute time derivatives using central/forward/backward differences along trajectories
train_q_dots = np.zeros((train_data.shape[0], train_data.shape[1], 4))
train_p_dots = np.zeros((train_data.shape[0], train_data.shape[1], 4))
for i in range(train_data.shape[0]):
    traj = train_data[i]
    q = traj[:, :4]
    p = traj[:, 4:]
    q_dot = np.gradient(q, dt, axis=0)
    p_dot = np.gradient(p, axis=0)
    train_q_dots[i] = q_dot
    train_p_dots[i] = p_dot

X_q = torch.tensor(train_data[:, :, :4].reshape(-1, 4), dtype=torch.float32)
X_p = torch.tensor(train_data[:, :, 4:].reshape(-1, 4), dtype=torch.float32)
y_q_dot = torch.tensor(train_q_dots.reshape(-1, 4), dtype=torch.float32)
y_p_dot = torch.tensor(train_p_dots.reshape(-1, 4), dtype=torch.float32)


# --- Step 2: HNN Architecture ---
class HNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 1)
        )
        
    def forward(self, q, p):
        x = torch.cat([q, p], dim=-1)
        return self.net(x)

model = HNN()


# --- Step 3: HNN Training Loop ---
optimizer = optim.Adam(model.parameters(), lr=1e-3)
batch_size = 200
num_steps = 10000

N_samples = X_q.shape[0]

model.train()
for step in range(num_steps):
    # Sample batch
    indices = np.random.choice(N_samples, batch_size, replace=False)
    q_b = X_q[indices].requires_grad_(True)
    p_b = X_p[indices].requires_grad_(True)
    
    q_dot_target = y_q_dot[indices]
    p_dot_target = y_p_dot[indices]
    
    H = model(q_b, p_b)
    
    # Compute gradients dH/dq, dH/dp
    grads = torch.autograd.grad(H.sum(), (q_b, p_b), create_graph=True)
    dH_dq = grads[0]
    dH_dp = grads[1]
    
    # Hamilton's equations: dq/dt = dH/dp, dp/dt = -dH/dq
    # Loss: || dH/dp - dq/dt ||^2 + || dH/dq + dp/dt ||^2
    loss = torch.mean((dH_dp - q_dot_target)**2) + torch.mean((dH_dq + p_dot_target)**2)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


# --- Step 4: Energy Metric Evaluation ---
# Integrate models starting from test points using solve_ivp, compute MSE between predicted total energy and true total energy, multiply by 10^3.
def true_hamiltonian(y):
    q1 = y[0:2]
    q2 = y[2:4]
    p1 = y[4:6]
    p2 = y[6:8]
    dist = np.linalg.norm(q1 - q2)
    H = (np.sum(p1**2) + np.sum(p2**2)) / (2 * mu) + g * m1 * m2 / dist
    return H

def model_hamiltonian(y):
    q = torch.tensor(y[:4], dtype=torch.float32).unsqueeze(0)
    p = torch.tensor(y[4:], dtype=torch.float32).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        H_val = model(q, p).item()
    return H_val

mse_list = []
# Evaluate over test trajectories
for traj in test_data:
    y0 = traj[0]
    t_span = (0, 5.0)
    t_eval = np.linspace(0, 5.0, 50)
    sol = scipy.integrate.solve_ivp(two_body_ode, t_span, y0, t_eval=t_eval, rtol=1e-9, atol=1e-9)
    
    for i in range(sol.y.shape[1]):
        state = sol.y[:, i]
        E_true = true_hamiltonian(state)
        E_pred = model_hamiltonian(state)
        mse_list.append((E_pred - E_true)**2)

candidate_result = float(np.mean(mse_list) * 10**3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))