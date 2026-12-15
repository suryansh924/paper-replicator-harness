import json
import torch
import torch.nn as nn
import numpy as np

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Step 1: Data Simulator
# Hamiltonian: H = 1/2 k q^2 + p^2 / 2m with k=1, m=1
k = 1.0
m = 1.0

def sample_initial_conditions(num_trajectories):
    energies = np.random.uniform(0.2, 1.0, num_trajectories)
    thetas = np.random.uniform(0, 2 * np.pi, num_trajectories)
    q0 = np.sqrt(2.0 * energies) * np.cos(thetas)
    p0 = np.sqrt(2.0 * energies) * np.sin(thetas)
    return q0, p0

def generate_trajectory(q0, p0, num_steps=30, dt=0.05):
    q = np.zeros(num_steps)
    p = np.zeros(num_steps)
    q[0] = q0
    p[0] = p0
    
    curr_q = q0
    curr_p = p0
    for i in range(1, num_steps):
        dq_dt = curr_p / m
        dp_dt = -k * curr_q
        curr_q = curr_q + dq_dt * dt
        curr_p = curr_p + dp_dt * dt
        q[i] = curr_q
        p[i] = curr_p
        
    return q, p

def create_dataset(num_trajectories=25, num_steps=30, dt=0.05, noise_std=0.1):
    q0s, p0s = sample_initial_conditions(num_trajectories)
    
    all_qp = []
    all_targets = []
    
    for i in range(num_trajectories):
        q_traj, p_traj = generate_trajectory(q0s[i], p0s[i], num_steps, dt)
        for t in range(num_steps):
            q_val = q_traj[t]
            p_val = p_traj[t]
            
            q_noisy = q_val + np.random.normal(0, noise_std)
            p_noisy = p_val + np.random.normal(0, noise_std)
            
            dq_dt_target = p_noisy / m
            dp_dt_target = -k * q_noisy
            
            all_qp.append([q_noisy, p_noisy])
            all_targets.append([dq_dt_target, dp_dt_target])
            
    return torch.tensor(all_qp, dtype=torch.float32), torch.tensor(all_targets, dtype=torch.float32)

train_qps, train_targets = create_dataset(num_trajectories=25)
test_qps, test_targets = create_dataset(num_trajectories=25)

# Step 2: HNN Model
class HNN(nn.Module):
    def __init__(self):
        super(HNN, self).__init__()
        self.fc1 = nn.Linear(2, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 1)
        self.tanh = nn.Tanh()
        
    def forward(self, x):
        h = self.tanh(self.fc1(x))
        h = self.tanh(self.fc2(h))
        H = self.fc3(h)
        return H

model = HNN()

# Step 3: Loss & Training Loop
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

for step in range(2000):
    optimizer.zero_grad()
    
    # Enable requires_grad freshly on inputs for each iteration
    train_qps = train_qps.detach().requires_grad_(True)
    
    H = model(train_qps)
    grads = torch.autograd.grad(H.sum(), train_qps, create_graph=True)[0]
    
    dq_dt_pred = grads[:, 0:1]   # dH/dq -> wait, Hamiltonian equations: dq/dt = dH/dp, dp/dt = -dH/dq
    # Let's verify input order: inputs are [q, p].
    # grads is [dH/dq, dH/dp].
    # Therefore:
    # dq_dt = dH/dp -> grads[:, 1:2]
    # dp_dt = -dH/dq -> -grads[:, 0:1]
    
    dq_dt_pred = grads[:, 1:2]
    dp_dt_pred = -grads[:, 0:1]
    
    target_dq = train_targets[:, 0:1]
    target_dp = train_targets[:, 1:2]
    
    # Note: the loss function specified:
    # L_HNN = || dH_theta/dp - dq/dt ||_2^2 + || dH_theta/dq + dp/dt ||_2^2
    # Notice that || dH_theta/dq + dp/dt ||_2^2 is equivalent to || -dH_theta/dq - dp/dt ||_2^2 = || dp_dt_pred - target_dp ||_2^2
    # Let's use the exact formula from the spec:
    # L_HNN = || dH/dp - dq/dt ||^2 + || dH/dq + dp/dt ||^2
    dH_dq = grads[:, 0:1]
    dH_dp = grads[:, 1:2]
    
    loss = torch.mean((dH_dp - target_dq)**2 + (dH_dq + target_dp)**2)
    
    loss.backward()
    optimizer.step()

# Step 4: Evaluation and Final Output
model.eval()
test_qps = test_qps.detach().requires_grad_(True)
H_test = model(test_qps)
test_grads = torch.autograd.grad(H_test.sum(), test_qps, create_graph=False)[0]

test_dH_dq = test_grads[:, 0:1]
test_dH_dp = test_grads[:, 1:2]

target_dq_test = test_targets[:, 0:1]
target_dp_test = test_targets[:, 1:2]

test_loss = torch.mean((test_dH_dp - target_dq_test)**2 + (test_dH_dq + target_dp_test)**2).item()

candidate_result = float(test_loss * 10**3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))