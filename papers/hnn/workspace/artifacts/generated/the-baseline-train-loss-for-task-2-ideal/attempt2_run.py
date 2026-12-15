import json
import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

# Set random seed for reproducibility
np.random.seed(0)
torch.manual_seed(0)

# Step 1: Data Generation Module
# Hamiltonian: H = 2mgl(1 - \cos q) + \frac{l^2 p^2}{2m}
# m = 1, l = 1, g = 3 => H = 6(1 - \cos q) + 0.5 p^2
# Hamilton's equations:
# dq/dt = \partial H / \partial p = p
# dp/dt = - \partial H / \partial q = -6 \sin q

m = 1.0
l = 1.0
g = 3.0

def hamiltonian(q, p):
    return 2.0 * m * g * l * (1.0 - np.cos(q)) + (l**2 * p**2) / (2.0 * m)

def pendulum_ode(t, y):
    q, p = y
    dq_dt = p
    dp_dt = -2.0 * m * g * l * np.sin(q)
    return [dq_dt, dp_dt]

# Generate trajectories
num_trajectories = 25
num_observations = 30
dt = 0.05
t_eval = np.arange(num_observations) * dt

training_data = []

# Sample initial coordinates with total energies in [1.3, 2.3]
while len(training_data) < num_trajectories:
    q0 = np.random.uniform(-np.pi, np.pi)
    p0 = np.random.uniform(-4.0, 4.0)
    E0 = hamiltonian(q0, p0)
    if 1.3 <= E0 <= 2.3:
        sol = solve_ivp(pendulum_ode, [t_eval[0], t_eval[-1]], [q0, p0], t_eval=t_eval)
        if sol.status == 0 and sol.y.shape[1] == num_observations:
            q_traj = sol.y[0]
            p_traj = sol.y[1]
            
            # True derivatives
            dq_dt = p_traj
            dp_dt = -2.0 * m * g * l * np.sin(q_traj)
            
            # Observations (q, p) with Gaussian noise of variance \sigma^2 = 0.1 (std = \sqrt{0.1})
            noise_std = np.sqrt(0.1)
            q_noisy = q_traj + np.random.normal(0, noise_std, size=q_traj.shape)
            p_noisy = p_traj + np.random.normal(0, noise_std, size=p_traj.shape)
            
            traj_inputs = []
            traj_targets = []
            for i in range(num_observations):
                traj_inputs.append([q_noisy[i], p_noisy[i]])
                traj_targets.append([dq_dt[i], dp_dt[i]])
            
            training_data.append({
                'input': np.array(traj_inputs, dtype=np.float32),
                'target': np.array(traj_targets, dtype=np.float32)
            })

# Concatenate all trajectories into a single flat training set
inputs = torch.tensor(np.concatenate([d['input'] for d in training_data], axis=0), dtype=torch.float32)
targets = torch.tensor(np.concatenate([d['target'] for d in training_data], axis=0), dtype=torch.float32)

# Step 2: Baseline Neural Network Architecture
# Fully connected neural network with 3 layers, 200 hidden units, and tanh activations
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

# Step 3: Training Loop
# Adam optimizer, lr = 10^{-3}, weight decay = 10^{-4}, batch size = total training set size
# 2000 gradient steps
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.MSELoss(reduction='mean')

model.train()
for step in range(2000):
    optimizer.zero_grad()
    predictions = model(inputs)
    loss = criterion(predictions, targets)
    loss.backward()
    optimizer.step()

# Step 4: Loss Evaluation and Scaling
model.eval()
with torch.no_grad():
    final_predictions = model(inputs)
    final_loss = criterion(final_predictions, targets).item()

candidate_result = float(final_loss * 1e3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))