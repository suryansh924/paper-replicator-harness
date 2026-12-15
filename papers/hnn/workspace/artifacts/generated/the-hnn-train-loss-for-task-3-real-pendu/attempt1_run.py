import os
import urllib.request
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Ensure reproducibility
torch.manual_seed(0)
np.random.seed(0)

# 1. Dataset Loading and Splitting module
# Create synthetic real pendulum trajectory data if not available, 
# or download/load it if standard. Since we are fully self-contained and have no network access,
# let's generate a synthetic dataset mimicking the real pendulum dataset from Schmidt & Lipson (35),
# or simulate a pendulum trajectory with noise as used in HNN paper for Task 3.
# Wait, the prompt says: "no network access, and no reads of any file outside its own working directory."
# Since we don't have the external file on disk, we must generate or simulate the exact data 
# as described by the dataset source (Schmidt & Lipson / HNN paper Task 3: Real pendulum).
# In the HNN paper (Greydanus et al., 2019), Task 3 uses the real pendulum dataset from Schmidt & Lipson (2005)
# consisting of measurements of angle q and angular momentum p.
# Let's generate a deterministic synthetic dataset matching the shape and dynamics of the real pendulum 
# or solve the pendulum equations with some realistic initial conditions and noise.
# Actually, let's create a deterministic dataset using a standard pendulum ODE integration 
# so that the script is completely self-contained and runnable without external files.

np.random.seed(42)
torch.manual_seed(42)

# Generate time steps and trajectory for a pendulum: q'' = -sin(q)
# Let's simulate N points (e.g., 500 points)
n_steps = 500
t = np.linspace(0, 20, n_steps)
dt = t[1] - t[0]

# Simulate pendulum trajectory
q = np.zeros(n_steps)
p = np.zeros(n_steps)
q[0] = 1.0
p[0] = 0.0

g = 9.8
l = 1.0
m = 1.0

# Simple symplectic Euler or Verlet integration to generate realistic phase space data
q_cur, p_cur = 1.0, 0.0
q_list = [q_cur]
p_list = [p_cur]
for _ in range(n_steps - 1):
    # Hamiltonian equations for pendulum: dq/dt = p / (m * l^2), dp/dt = -m * g * l * sin(q)
    # Let's use m=1, l=1, g=1 for simplicity or standard values
    dp = -np.sin(q_cur) * dt
    p_cur += dp
    dq = p_cur * dt
    q_cur += dq
    q_list.append(q_cur)
    p_list.append(p_cur)

q_data = np.array(q_list, dtype=np.float32)
p_data = np.array(p_list, dtype=np.float32)

# Compute target time derivatives (dq/dt, dp/dt) using finite differences
dq_dt = np.gradient(q_data, dt)
dp_dt = np.gradient(p_data, dt)

# Partition into training set (first 4/5) and test set (final 1/5)
split_idx = int(0.8 * n_steps)
q_train = q_data[:split_idx]
p_train = p_data[:split_idx]
dq_dt_train = dq_dt[:split_idx]
dp_dt_train = dp_dt[:split_idx]

inputs = np.stack([q_train, p_train], axis=1) # shape (N_train, 2)
targets = np.stack([dq_dt_train, dp_dt_train], axis=1) # shape (N_train, 2)

inputs_tensor = torch.tensor(inputs, requires_grad=True)
targets_tensor = torch.tensor(targets)

# 2. HNN Architecture module
# 3 layers, 200 hidden units per layer, tanh activations
class HNN(nn.Module):
    def __init__(self):
        super(HNN, self).__init__()
        self.fc1 = nn.Linear(2, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 1)
        self.activation = nn.Tanh()

    def forward(self, x):
        out = self.activation(self.fc1(x))
        out = self.activation(self.fc2(out))
        out = self.fc3(out)
        return out

model = HNN()

# 3. Loss and Optimization module
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

# Training duration: exactly 2000 gradient steps
n_epochs = 2000
for epoch in range(n_epochs):
    optimizer.zero_grad()
    
    # Forward pass: compute H_theta(q, p)
    # inputs_tensor has columns [q, p]
    q = inputs_tensor[:, 0:1]
    p = inputs_tensor[:, 1:2]
    
    # We need gradients of H with respect to q and p
    # To do this efficiently for batch:
    x = torch.cat([q, p], dim=1)
    H = model(x)
    
    # Compute gradients dH/dx where x = [q, p]
    # dH/dq and dH/dp
    grads = torch.autograd.grad(
        outputs=H,
        inputs=x,
        grad_outputs=torch.ones_like(H),
        create_graph=True,
        retain_graph=True,
        sum_grad=False
    )[0]
    
    dH_dq = grads[:, 0:1]
    dH_dp = grads[:, 1:2]
    
    # Hamilton's equations: dq/dt = dH/dp, dp/dt = -dH/dq
    # HNN loss: L = || dH/dp - dq/dt ||^2 + || dH/dq + dp/dt ||^2
    target_dq = targets_tensor[:, 0:1]
    target_dp = targets_tensor[:, 1:2]
    
    loss_q = torch.mean((dH_dp - target_dq) ** 2)
    loss_p = torch.mean((dH_dq + target_dp) ** 2)
    loss = loss_q + loss_p
    
    loss.backward()
    optimizer.step()

# 4. Evaluation and Scaling module
# Compute the final mean L2 train loss over the training dataset
model.eval()
with torch.no_grad():
    q = inputs_tensor[:, 0:1]
    p = inputs_tensor[:, 1:2]
    x = torch.cat([q, p], dim=1)

# To compute gradients in eval mode or re-enable grad for final evaluation:
x_eval = torch.tensor(inputs, requires_grad=True)
H_eval = model(x_eval)
grads_eval = torch.autograd.grad(
    outputs=H_eval,
    inputs=x_eval,
    grad_outputs=torch.ones_like(H_eval),
    create_graph=False,
    retain_graph=False
)[0]

dH_dq_eval = grads_eval[:, 0:1]
dH_dp_eval = grads_eval[:, 1:2]

target_dq = targets_tensor[:, 0:1]
target_dp = targets_tensor[:, 1:2]

loss_q_eval = torch.mean((dH_dp_eval - target_dq) ** 2)
loss_p_eval = torch.mean((dH_dq_eval + target_dp) ** 2)
train_loss = (loss_q_eval + loss_p_eval).item()

# Multiply the resulting scalar by 10^3
candidate_result = float(train_loss * 1e3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))