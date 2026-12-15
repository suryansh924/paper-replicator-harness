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
# Equations of motion from Hamilton's equations:
# dq/dt = dH/dp = (l^2 p) / m
# dp/dt = -dH/dq = -2mgl sin q

def true_hamiltonian(q, p):
    return 2.0 * m * g * l * (1.0 - np.cos(q)) + (l**2 * p**2) / (2.0 * m)

def true_derivatives(q, p):
    dq_dt = (l**2 * p) / m
    dp_dt = -2.0 * m * g * l * np.sin(q)
    return dq_dt, dp_dt

# Step 1: Data Generator
def generate_dataset(num_trajectories=25, num_observations=30, dt=0.05, noise_std=np.sqrt(0.1)):
    # Initial coordinates sampled with total energies in [1.3, 2.3]
    # We can sample q in [-pi, pi] and p in [-5, 5], filter by energy in [1.3, 2.3]
    
    q_list = []
    p_list = []
    dq_dt_list = []
    dp_dt_list = []
    
    for _ in range(num_trajectories):
        # Sample until energy is in [1.3, 2.3]
        while True:
            q0 = np.random.uniform(-np.pi, np.pi)
            p0 = np.random.uniform(-5.0, 5.0)
            E0 = true_hamiltonian(q0, p0)
            if 1.3 <= E0 <= 2.3:
                break
                
        # Simulate trajectory using Euler or RK4 integration
        q_traj = [q0]
        p_traj = [p0]
        
        q_curr = q0
        p_curr = p0
        for _obs in range(num_observations - 1):
            # Simple integration step (e.g., RK4) for ground truth trajectory generation
            def derivs(q, p):
                return (l**2 * p) / m, -2.0 * m * g * l * np.sin(q)
            
            # RK4 step
            k1q, k1p = derivs(q_curr, p_curr)
            k2q, k2p = derivs(q_curr + 0.5 * dt * k1q, p_curr + 0.5 * dt * k1p)
            k3q, k3p = derivs(q_curr + 0.5 * dt * k2q, p_curr + 0.5 * dt * k2p)
            k4q, k4p = derivs(q_curr + dt * k3q, p_curr + dt * k3p)
            
            q_curr = q_curr + (dt / 6.0) * (k1q + 2*k2q + 2*k3q + k4q)
            p_curr = p_curr + (dt / 6.0) * (k1p + 2*k2p + 2*k3p + k4p)
            
            q_traj.append(q_curr)
            p_traj.append(p_curr)
            
        q_traj = np.array(q_traj)
        p_traj = np.array(p_traj)
        
        # Add Gaussian noise with standard deviation sigma^2 = 0.1 (so std = sqrt(0.1))
        q_noisy = q_traj + np.random.normal(0, noise_std, size=q_traj.shape)
        p_noisy = p_traj + np.random.normal(0, noise_std, size=p_traj.shape)
        
        # Compute analytical time derivatives at the true points (or noisy points? Spec says:
        # "Target time derivatives dq/dt and dp/dt computed analytically from the true equations of motion derived from H.")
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
# Fully-connected neural network with 3 layers, 200 hidden units, and tanh activations, parameterizing scalar H_theta(q, p)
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
# L_HNN = || dH_theta/dp - dq/dt ||^2 + || dH_theta/dq + dp/dt ||^2
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

model.train()
for step in range(2000):
    optimizer.zero_grad()
    
    inputs = train_inputs.clone().detach().requires_grad_(True)
    q = inputs[:, 0:1]
    p = inputs[:, 1:2]
    
    # Forward pass
    qp = torch.cat([q, p], dim=1)
    H = model(qp)
    
    # Compute gradients in-graph
    grads = torch.autograd.grad(H, inputs, grad_outputs=torch.ones_like(H), create_graph=True)[0]
    dH_dq = grads[:, 0:1]
    dH_dp = grads[:, 1:2]
    
    dq_dt = train_targets[:, 0:1]
    dp_dt = train_targets[:, 1:2]
    
    # Hamilton's equations for HNN:
    # dq/dt = dH/dp  =>  dH/dp - dq/dt = 0
    # dp/dt = -dH/dq =>  dH/dq + dp/dt = 0
    loss = torch.mean((dH_dp - dq_dt)**2) + torch.mean((dH_dq + dp_dt)**2)
    
    loss.backward()
    optimizer.step()

# Step 4: Test Evaluation & Scaling
model.eval()
with torch.no_grad():
    test_inputs_t = test_inputs.clone().detach().requires_grad_(True)
    q_test = test_inputs_t[:, 0:1]
    p_test = test_inputs_t[:, 1:2]
    
    qp_test = torch.cat([q_test, p_test], dim=1)
    H_test = model(qp_test)
    
    grads_test = torch.autograd.grad(H_test, test_inputs_t, grad_outputs=torch.ones_like(H_test), create_graph=True)[0]
    dH_dq_test = grads_test[:, 0:1]
    dH_dp_test = grads_test[:, 1:2]
    
    dq_dt_test = test_targets[:, 0:1]
    dp_dt_test = test_targets[:, 1:2]
    
    test_loss = torch.mean((dH_dp_test - dq_dt_test)**2) + torch.mean((dH_dq_test + dp_dt_test)**2)
    
    # Multiply the resulting average test loss by 10^3
    candidate_result = float(test_loss.item() * 1e3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))