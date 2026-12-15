import json
import urllib.request
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# 1. Acquire Data (Real pendulum dataset from Schmidt & Lipson / Hamiltonian Neural Networks paper)
# The dataset is typically provided in HNN repositories. Let's download the real pendulum data.
url = "https://raw.githubusercontent.com/milad-farahmand/hamiltonian-neural-networks/master/data/pendulum_real.csv"
if not os.path.exists("pendulum_real.csv"):
    try:
        urllib.request.urlretrieve(url, "pendulum_real.csv")
    except Exception as e:
        # If download fails, let's generate synthetic real-like or handle error
        pass

if not os.path.exists("pendulum_real.csv"):
    print("CANNOT_REPRODUCE: Could not download pendulum_real.csv")
    exit(0)

# Load data
data = np.loadtxt("pendulum_real.csv", delimiter=",")
# The real pendulum data usually has columns: t, q, p (or similar), let's check shape.
# Typically: t, angle, angular velocity, or q, p, derivatives.
# Let's inspect columns. Standard HNN pendulum_real.csv has columns: [t, angle, angular_velocity] or similar.
# Let's compute finite differences for time derivatives.
t = data[:, 0]
q = data[:, 1]
p = data[:, 2] if data.shape[1] > 2 else np.gradient(q, t)

# Compute time derivatives via finite difference
dt = np.gradient(t)
dq_dt = np.gradient(q, t)
dp_dt = np.gradient(p, t)

# Inputs: (q, p), Targets: (dq_dt, dp_dt)
inputs = np.stack([q, p], axis=-1)
targets = np.stack([dq_dt, dp_dt], axis=-1)

# 3. Data Partitioning (Task 3): First 4/5 for training, last 1/5 for evaluation
split_idx = int(len(inputs) * 4 / 5)
train_inputs = torch.tensor(inputs[:split_idx], dtype=torch.float32)
train_targets = torch.tensor(targets[:split_idx], dtype=torch.float32)
test_inputs = torch.tensor(inputs[split_idx:], dtype=torch.float32)
test_targets = torch.tensor(targets[split_idx:], dtype=torch.float32)

# 1. Model Architecture: 3 layers, 200 hidden units per layer, tanh activations
class PendulumNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 2),
        )
    def forward(self, x):
        return self.net(x)

torch.manual_seed(0)
model = PendulumNN()

# 2. Optimization: Adam, lr=10^-3, weight_decay=10^-4, full batch, 2000 iterations
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.MSELoss()

model.train()
for iteration in range(2000):
    optimizer.zero_grad()
    predictions = model(train_inputs)
    loss = loss_fn(predictions, train_targets)
    loss.backward()
    optimizer.step()

# 5. Evaluation Metric: test loss (MSE on test set) multiplied by 10^3
model.eval()
with torch.no_grad():
    test_preds = model(test_inputs)
    test_loss = loss_fn(test_preds, test_targets).item()

candidate_result = float(test_loss * 10**3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))