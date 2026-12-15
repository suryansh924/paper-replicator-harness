import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Parameters
m = 1.0
l = 1.0
g = 3.0

# True Hamiltonian for ideal pendulum: H = 2mgl(1 - cos q) + (l^2 p^2) / (2m)
def true_hamiltonian(q, p):
    return 2.0 * m * g * l * (1.0 - np.cos(q)) + (l**2 * p**2) / (2.0 * m)

def true_derivatives(q, p):
    dq_dt = (l**2 * p) / m
    dp_dt = -2.0 * m * g * l * np.sin(q)
    return dq_dt, dp_dt

# Step 1: Data Generator
def generate_dataset(num_trajectories=25, num_observations=30, dt=0.05, noise_std=np.sqrt(0.1)):
    q_list = []
    p_list = []
    dq_dt_list = []
    dp_dt_list = []
    
    for _ in range(num_trajectories):
        while True:
            q0 = np.random.uniform(-np.pi, np.pi)
            p0 = np.random.uniform(-5.0, 5.0)
            E0 = true_hamiltonian(q0, p0)
            if 1.3 <= E0 <= 2.3:
                break
                
        q_traj = [q0]
        p_traj = [p0]
        
        q_curr = q0
        p_curr = p0
        for _obs in range(num_observations - 1):
            def derivs(q, p):
                return (l**2 * p) / m, -2.0 * m * g * l * np.sin(q)
            
            k1q, k1p = derivs(q_curr, p_curr)
            k2q, k2p = derivs(q_curr + 0.5 * dt * k1q, p_curr + 0.5 * dt * k1p)
            k3q, k3p = derivs(q_curr + 0.5 * dt * k2q, p_curr + 0.5 * dt * k2p)
            k4q, k4p = derivs(q_curr + dt * k3q, p_curr + dt * k3q) # wait, standard RK4 uses k3p
            # let's correct standard RK4:
            k3q, k3p = derivs(q_curr + 0.5 * dt * k2q, p_curr + 0.5 * dt * k2p)
            k4q, k4p = derivs(q_curr + dt * k3q, p_curr + dt * k3p)
            
            q_curr = q_curr + (dt / 6.0) * (k1q + 2*k2q + 2*k3q + k4q)
            p_curr = p_curr + (dt / 6.0) * (k1p + 2*k2p + 2*k3p + k4p)
            
            q_traj.append(q_curr)
            p_traj.append(p_curr)
            
        q_traj = np.array(q_traj)
        p_traj = np.array(p_traj)
        
        q_noisy = q_traj + np.random.normal(0, noise_std, size=q_traj.shape)
        p_noisy = p_traj + np.random.normal(0, noise_std, size=p_traj.shape)
        
        dq_dt, dp_dt = true_derivatives(q_traj, p_traj)
        
        q_list.append(q_noisy)
        p_list.append(p_noisy)
        dq_dt_list.append(dq_dt)
        dp_dt_list.append(dp_dt)
        
    q_data = np.concatenate(q_list)
    p_data = np.concatenate(p_list)
    dq_dt_data = np.concatenate(dq_dt_list)
    dp_dt_data = np.concatenate(dp_dt_list)
    
    inputs = np.stack([q_data, p_data], axis=-1)
    targets = np.stack([dq_dt_data, dp_dt_data], axis=-1)
    
    return torch.tensor(inputs, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)

train_inputs, train_targets = generate_dataset()
test_inputs, test_targets = generate_dataset()

# Step 2: HNN Model
class HNN(nn.Module):
    def __init__(self):
        super(HNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 1)
        )
        
    def forward(self, x):
        return self.net(x)

model = HNN()

# Step 3: Loss Function & Training Loop
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

model.train()
for step in range(2000):
    optimizer.zero_grad()
    
    inputs = train_inputs.clone().detach().requires_grad_(True)
    q = inputs[:, 0:1]
    p = inputs[:, 1:2]
    
    qp = torch.cat([q, p], dim=1)
    H = model(qp)
    
    grads = torch.autograd.grad(H, inputs, grad_outputs=torch.ones_like(H), create_graph=True)[0]
    dH_dq = grads[:, 0:1]
    dH_dp = grads[:, 1:2]
    
    dq_dt = train_targets[:, 0:1]
    dp_dt = train_targets[:, 1:2]
    
    loss = torch.mean((dH_dp - dq_dt)**2) + torch.mean((dH_dq + dp_dt)**2)
    
    loss.backward()
    optimizer.step()

# Step 4: Test Evaluation & Scaling
model.eval()
test_inputs_t = test_inputs.clone().detach().requires_grad_(True)
q_test = test_inputs_t[:, 0:1]
p_test = test_inputs_t[:, 1:2]

qp_test = torch.cat([q_test, p_test], dim=1)
H_test = model(qp_test)

grads_test = torch.autograd.grad(H_test, test_inputs_t, grad_outputs=torch.ones_like(H_test), create_graph=False)[0]
dH_dq_test = grads_test[:, 0:1]
dH_dp_test = grads_test[:, 1:2]

dq_dt_test = test_targets[:, 0:1]
dp_dt_test = test_targets[:, 1:2]

test_loss = torch.mean((dH_dp_test - dq_dt_test)**2) + torch.mean((dH_dq_test + dp_dt_test)**2)

candidate_result = float(test_loss.item() * 1e3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))