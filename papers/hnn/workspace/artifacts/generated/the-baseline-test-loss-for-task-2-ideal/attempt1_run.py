import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Parameters
m = 1.0
l = 1.0
g = 3.0

# Step 1: Implement data generation for the ideal pendulum
# Hamiltonian: H = 2mgl(1 - cos q) + (l^2 p^2) / (2m)
# For m=1, l=1, g=3: H = 6(1 - cos q) + p^2 / 2
# Energy range: [1.3, 2.3]

def sample_initial_states(num_trajectories):
    # Sample energies uniformly in [1.3, 2.3]
    energies = np.random.uniform(1.3, 2.3, num_trajectories)
    q_list = []
    p_list = []
    
    for E in energies:
        # Max possible 1 - cos q is when q = pi, H_max = 6 * 2 = 12. E is in [1.3, 2.3], so cos q can be sampled such that 6(1 - cos q) <= E
        # 1 - cos q <= E / 6 => cos q >= 1 - E / 6
        # Let's sample q such that 1 - cos q <= E / 6
        max_one_minus_cos = E / 6.0
        one_minus_cos = np.random.uniform(0, max_one_minus_cos)
        cos_q = 1.0 - one_minus_cos
        # q can be positive or negative with equal probability
        q = np.arccos(np.clip(cos_q, -1.0, 1.0))
        if np.random.rand() < 0.5:
            q = -q
            
        # Remaining energy goes to kinetic energy: p^2 / 2 = E - 6(1 - cos q)
        kinetic = E - 6.0 * (1.0 - np.cos(q))
        kinetic = max(0.0, kinetic)
        p = np.sqrt(2.0 * kinetic)
        if np.random.rand() < 0.5:
            p = -p
            
        q_list.append(q)
        p_list.append(p)
        
    return np.array(q_list), np.array(p_list)

def compute_derivatives(q, p):
    # dq/dt = dH/dp = (l^2 p) / m = p (since m=1, l=1)
    # dp/dt = -dH/dq = -2mgl sin q = -6 sin q (since m=1, l=1, g=3)
    dq_dt = p
    dp_dt = -6.0 * np.sin(q)
    return dq_dt, dp_dt

def generate_dataset(num_trajectories=25, num_obs=30, dt=0.05, noise_var=0.1):
    q0, p0 = sample_initial_states(num_trajectories)
    
    all_inputs = []
    all_targets = []
    
    for i in range(num_trajectories):
        q = q0[i]
        p = p0[i]
        
        for t_step in range(num_obs):
            # Analytic time derivatives as targets
            dq_dt, dp_dt = compute_derivatives(q, p)
            
            # Input state with Gaussian noise of standard deviation sigma^2 = 0.1?
    # Wait, the spec says: "Add Gaussian noise with standard deviation sigma^2 = 0.1 to every data point."
    # Note: usually "standard deviation sigma = sqrt(0.1)" or "variance = 0.1". Let's check wording: "standard deviation \sigma^2 = 0.1" - 
    # often papers write \sigma^2 = 0.1 meaning variance is 0.1, so std is sqrt(0.1). Let's use std = np.sqrt(0.1).
            
            # Advance state slightly using Euler or analytic integration for trajectory generation
            # Actually, the spec says: "Each trajectory has 30 observations; each observation is a concatenation of (q, p)."
            # Let's integrate using simple Euler step dt = 0.05
            q_noisy = q + np.random.normal(0, np.sqrt(noise_var))
            p_noisy = p + np.random.normal(0, np.sqrt(noise_var))
            
            all_inputs.append([q_noisy, p_noisy])
            all_targets.append([dq_dt, dp_dt])
            
            # Step forward for next observation in trajectory
            q = q + dq_dt * dt
            p = p + dp_dt * dt
            
    return np.array(all_inputs, dtype=np.float32), np.array(all_targets, dtype=np.float32)

# Generate train and test sets
train_inputs, train_targets = generate_dataset()
test_inputs, test_targets = generate_dataset()

# Step 2: Construct the baseline neural network architecture
# 3 layers, 200 hidden units, tanh activations, taking vector input (q, p) and outputting (dq/dt, dp/dt)
class BaselineNN(nn.Module):
    def __init__(self):
        super(BaselineNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 2)
        )
        
    def forward(self, x):
        return self.net(x)

model = BaselineNN()

# Step 3: Implement the training loop
# Adam optimizer with learning rate 10^-3, batch size = 750, weight decay = 10^-4, 2000 gradient steps
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.MSELoss()

train_inputs_t = torch.tensor(train_inputs)
train_targets_t = torch.tensor(train_targets)

model.train()
for step in range(2000):
    optimizer.zero_grad()
    outputs = model(train_inputs_t)
    loss = criterion(outputs, train_targets_t)
    loss.backward()
    optimizer.step()

# Step 4: Compute the L2 test loss, multiply by 10^3, assign to candidate_result
model.eval()
test_inputs_t = torch.tensor(test_inputs)
test_targets_t = torch.tensor(test_targets)

with torch.no_grad():
    test_outputs = model(test_inputs_t)
    # L2 test loss (MSE over test set)
    test_loss = criterion(test_outputs, test_targets_t).item()

candidate_result = float(test_loss * 1e3)

# Write output
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))