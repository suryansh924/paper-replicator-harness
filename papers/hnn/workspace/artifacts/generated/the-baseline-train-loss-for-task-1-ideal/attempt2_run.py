import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Set random seed for determinism
torch.manual_seed(0)
np.random.seed(0)

# Step 1: Data Generation Module
# Hamiltonian H = 0.5*k*q^2 + p^2/(2m) with k = m = 1
# Equations of motion: dq/dt = dH/dp = p/m = p, dp/dt = -dH/dq = -k*q = -q
def exact_trajectory(q0, p0, t_span):
    t = t_span[:, None] # shape (T, 1)
    q = q0 * np.cos(t) + p0 * np.sin(t)
    p = p0 * np.cos(t) - q0 * np.sin(t)
    # Target time derivatives: dq/dt = p, dp/dt = -q
    dq_dt = p
    dp_dt = -q
    return q, p, dq_dt, dp_dt

num_trajectories = 25
num_observations = 30
dt = 0.05
t_span = np.arange(num_observations) * dt

energies = np.random.uniform(0.2, 1.0, num_trajectories)
thetas = np.random.uniform(0, 2 * np.pi, num_trajectories)
q0s = np.sqrt(2 * energies) * np.cos(thetas)
p0s = np.sqrt(2 * energies) * np.sin(thetas)

all_inputs = []
all_targets = []

for i in range(num_trajectories):
    q, p, dq_dt, dp_dt = exact_trajectory(q0s[i], p0s[i], t_span)
    inputs = np.stack([q, p], axis=-1) # (30, 2)
    targets = np.stack([dq_dt, dp_dt], axis=-1) # (30, 2)
    
    # Add Gaussian noise with standard deviation sigma^2 = 0.1 -> sigma = sqrt(0.1)
    noise = np.random.normal(0, np.sqrt(0.1), size=inputs.shape)
    inputs_noisy = inputs + noise
    
    all_inputs.append(inputs_noisy)
    all_targets.append(targets)

X_train = torch.tensor(np.concatenate(all_inputs, axis=0), dtype=torch.float32)
y_train = torch.tensor(np.concatenate(all_targets, axis=0), dtype=torch.float32)

# Step 2: Baseline Neural Network
# 3 layers, 200 hidden units, tanh activations, mapping (q, p) -> (dq/dt, dp/dt)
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

# Step 3: Training Procedure
# Adam optimizer with learning rate 10^-3, weight decay 10^-4, batch size = full training set, 2000 steps
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
# Use sum reduction or mean reduction matching the L2 loss definition. 
# Loss function: L2 train loss. MSE is mean squared error. The L2 loss is often sum of squared errors or mean squared error.
# Let's check the spec: "For the baseline model, Mean Squared Error between predicted time derivatives and target time derivatives."
criterion = nn.MSELoss()

for step in range(2000):
    optimizer.zero_grad()
    predictions = model(X_train)
    loss = criterion(predictions, y_train)
    loss.backward()
    optimizer.step()

# Step 4: Evaluation & Metric Extraction
# Compute final L2 train loss (MSE), multiply by 10^3
with torch.no_grad():
    final_preds = model(X_train)
    # L2 loss: sum of squared errors or mean squared error? 
    # Spec says: "Mean Squared Error between predicted time derivatives and target time derivatives."
    # Let's use torch.mean((final_preds - y_train) ** 2) which is MSE.
    final_mse = torch.mean((final_preds - y_train) ** 2).item()

candidate_result = float(final_mse * 1e3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))