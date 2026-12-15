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
    # Total energies uniformly distributed between [0.2, 1]
    energies = np.random.uniform(0.2, 1.0, num_trajectories)
    # For a mass-spring system: H = 0.5*q^2 + 0.5*p^2 = E
    # We can sample angle uniformly, then q = sqrt(2E) * cos(theta), p = sqrt(2E) * sin(theta)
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
        # Analytic time derivatives
        dq_dt = curr_p / m
        dp_dt = -k * curr_q
        # Euler integration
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
            
            # Add Gaussian noise with standard deviation sigma = 0.1
            q_noisy = q_val + np.random.normal(0, noise_std)
            p_noisy = p_val + np.random.normal(0, noise_std)
            
            # Target derivatives at the clean or noisy state? 
            # Usually HNN targets are analytic derivatives at the observed state (or noisy state).
            # Let's use the analytic derivatives evaluated at the noisy observation:
            # dq/dt = p/m, dp/dt = -kq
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
        # 3 layers, 200 hidden units, tanh activations
        self.fc1 = nn.Linear(2, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 1)
        self.tanh = nn.Tanh()
        
    def forward(self, x):
        # x is (q, p)
        h = self.tanh(self.fc1(x))
        h = self.tanh(self.fc2(h))
        H = self.fc3(h)
        return H

model = HNN()

# Step 3: Loss & Training Loop
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

# Batch size = Total number of training examples (25 * 30 = 750)
train_qps.requires_grad_(True)

for step in range(2000):
    optimizer.zero_grad()
    
    H = model(train_qps)
    # Take in-graph gradients with respect to inputs (q, p)
    # H is shape (N, 1), sum() is used to get gradients for each sample
    grads = torch.autograd.grad(H.sum(), train_qps, create_graph=True)[0]
    
    dq_dt_pred = grads[:, 1:2]   # dH/dp
    dp_dt_pred = -grads[:, 0:1]  # -dH/dq
    
    # Loss: || dH/dp - dq/dt ||^2 + || dH/dq + dp/dt ||^2
    # Note: train_targets[:, 0] is dq/dt, train_targets[:, 1] is dp/dt
    target_dq = train_targets[:, 0:1]
    target_dp = train_targets[:, 1:2]
    
    loss = torch.mean((dq_dt_pred - target_dq)**2 + (dp_dt_pred - target_dp)**2)
    
    loss.backward()
    optimizer.step()

# Step 4: Evaluation and Final Output
model.eval()
test_qps.requires_grad_(True)
with torch.no_grad():
    # To compute gradients during evaluation with torch.no_grad() disabled:
    pass

test_qps.requires_grad_(True)
H_test = model(test_qps)
test_grads = torch.autograd.grad(H_test.sum(), test_qps, create_graph=False)[0]

dq_dt_test_pred = test_grads[:, 1:2]
dp_dt_test_pred = -test_grads[:, 0:1]

target_dq_test = test_targets[:, 0:1]
target_dp_test = test_targets[:, 1:2]

test_loss = torch.mean((dq_dt_test_pred - target_dq_test)**2 + (dp_dt_test_pred - target_dp_test)**2).item()

candidate_result = float(test_loss * 10**3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))