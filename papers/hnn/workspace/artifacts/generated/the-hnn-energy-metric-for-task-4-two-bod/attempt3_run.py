import json
import numpy as np
import scipy.integrate
import torch
import torch import nn
import torch.optim as optim

# Set random seed for reproducibility
np.random.seed(0)
torch.manual_seed(0)

# --- Step 1: Two-body physics simulator ---
m1 = 1.0
m2 = 1.0
g = 1.0
mu = (m1 * m2) / (m1 + m2)

def two_body_ode(t, y):
    q1 = y[0:2]
    q2 = y[2:4]
    p1 = y[4:6]
    p2 = y[6:8]
    
    dq1 = p1 / mu
    dq2 = p2 / mu
    
    diff = q1 - q2
    dist = np.linalg.norm(diff)
    force = - g * m1 * m2 * diff / (dist**3 + 1e-12)
    dp1 = force
    dp2 = -force
    
    return np.concatenate([dq1, dq2, dp1, dp2])

def generate_trajectory():
    r = np.random.uniform(0.5, 1.5)
    theta = np.random.uniform(0, 2 * np.pi)
    
    q1 = np.array([r/2 * np.cos(theta), r/2 * np.sin(theta)])
    q2 = np.array([-r/2 * np.cos(theta), -r/2 * np.sin(theta)])
    
    v_mag = np.sqrt(1.0 / (2.0 * r))
    vel_dir = np.array([-np.sin(theta), np.cos(theta)])
    
    v1 = v_mag * vel_dir
    v2 = -v_mag * vel_dir
    
    p1 = mu * v1
    p2 = mu * v2
    
    noise_std = np.sqrt(0.05)
    p1 += np.random.normal(0, noise_std, 2)
    p2 += np.random.normal(0, noise_std, 2)
    
    p_cm = p1 + p2
    p1 -= p_cm / 2
    p2 -= p_cm / 2
    
    y0 = np.concatenate([q1, q2, p1, p2])
    
    t_span = (0, 5.0)
    t_eval = np.linspace(0, 5.0, 50)
    sol = scipy.integrate.solve_ivp(two_body_ode, t_span, y0, t_eval=t_eval, rtol=1e-9, atol=1e-9)
    return sol.y.T

num_trajs = 1000
dataset_list = []
for _ in range(num_trajs):
    traj = generate_trajectory()
    dataset_list.append(traj)

dataset = np.array(dataset_list)

train_size = int(0.8 * num_trajs)
train_data = dataset[:train_size]
test_data = dataset[train_size:]

dt = 5.0 / 49.0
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
    indices = np.random.choice(N_samples, batch_size, replace=False)
    q_b = X_q[indices].clone().detach().requires_grad_(True)
    p_b = X_p[indices].clone().detach().requires_grad_(True)
    
    q_dot_target = y_q_dot[indices]
    p_dot_target = y_p_dot[indices]
    
    H = model(q_b, p_b)
    
    grads = torch.autograd.grad(H.sum(), (q_b, p_b), create_graph=True)
    dH_dq = grads[0]
    dH_dp = grads[1]
    
    loss = torch.mean((dH_dp - q_dot_target)**2) + torch.mean((dH_dq + p_dot_target)**2)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


# --- Step 4: Energy Metric Evaluation ---
def true_hamiltonian(y):
    q1 = y[0:2]
    q2 = y[2:4]
    p1 = y[4:6]
    p2 = y[6:8]
    dist = np.linalg.norm(q1 - q2)
    # Hamiltonian from specification:
    # H = |p_CM|^2 / (m1+m2) + (|p1|^2 + |p2|^2)/(2\mu) + g*m1*m2/|q1-q2|
    # Since p_CM = 0, first term is 0.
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