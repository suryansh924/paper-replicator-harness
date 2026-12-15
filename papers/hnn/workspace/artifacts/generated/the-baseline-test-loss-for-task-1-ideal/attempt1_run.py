import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Data Generation Component
# Hamiltonian: H = 1/2 k q^2 + p^2 / 2m with k = m = 1.
# Equations of motion:
# dq/dt = p / m = p
# dp/dt = -kq = -q
def analytic_derivatives(q, p):
    # q, p can be numpy arrays or torch tensors
    dq_dt = p
    dp_dt = -q
    return dq_dt, dp_dt

def generate_trajectories(num_traj, num_obs=30):
    # Initial coordinates (q_0, p_0) sampled with total energies uniformly distributed in [0.2, 1].
    # Total energy H = 0.5 * q^2 + 0.5 * p^2 for k=m=1.
    # Therefore, r = sqrt(2 * H) is the radius in phase space, and angle theta is uniform in [0, 2pi].
    energies = np.random.uniform(0.2, 1.0, size=num_traj)
    radii = np.sqrt(2.0 * energies)
    thetas = np.random.uniform(0.0, 2.0 * np.pi, size=num_traj)
    
    q0 = radii * np.cos(thetas)
    p0 = radii * np.sin(thetas)
    
    # For a harmonic oscillator, frequency omega = sqrt(k/m) = 1.
    # The motion is analytic:
    # q(t) = q0 * cos(omega * t) + (p0 / omega) * sin(omega * t)
    # p(t) = p0 * cos(omega * t) - q0 * omega * sin(omega * t)
    # Let's space observations evenly in time, e.g., dt = 0.1, or total time span.
    # The spec does not specify the time step dt, let's use dt = 0.1 per observation step.
    dt = 0.1
    time_steps = np.arange(num_obs) * dt
    
    trajectories = []
    for i in range(num_traj):
        q = q0[i] * np.cos(time_steps) + p0[i] * np.sin(time_steps)
        p = p0[i] * np.cos(time_steps) - q0[i] * np.sin(time_steps)
        qp = np.stack([q, p], axis=-1) # shape (num_obs, 2)
        
        # Add Gaussian noise with standard deviation sigma = sqrt(0.1) to every data point.
        noise = np.random.normal(0.0, np.sqrt(0.1), size=qp.shape)
        qp_noisy = qp + noise
        trajectories.append(qp_noisy)
        
    return np.array(trajectories) # shape (num_traj, num_obs, 2)

train_trajs = generate_trajectories(25, 30)
test_trajs = generate_trajectories(25, 30)

# Prepare training data: flatten trajectories into individual observations
# Input: (q, p) vector of shape (N, 2)
# Target: (dq/dt, dp/dt) evaluated at the *noisy* (q, p) or true?
# Section 3.1: "Where possible, we used analytic time derivatives as the targets"
# Usually evaluated at the given (q, p) state.
train_data = train_trajs.reshape(-1, 2)
X_train = torch.tensor(train_data, dtype=torch.float32)
dq_train, dp_train = analytic_derivatives(X_train[:, 0], X_train[:, 1])
y_train = torch.stack([dq_train, dp_train], dim=-1)

test_data = test_trajs.reshape(-1, 2)
X_test = torch.tensor(test_data, dtype=torch.float32)
dq_test, dp_test = analytic_derivatives(X_test[:, 0], X_test[:, 1])
y_test = torch.stack([dq_test, dp_test], dim=-1)

# Step 2: Baseline Neural Network Component
# Architecture: Fully-connected neural network with 3 layers, 200 hidden units, and tanh activations.
# Input: (q, p) vector. Output: (dq/dt, dp/dt) directly.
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

# Step 3: Training Component
# Optimizer: Adam optimizer with learning rate 10^-3. Weight decay of 10^-4.
# Batch size: Total number of training examples (batch size equal to dataset size).
# Training duration: 2000 gradient steps.
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.MSELoss()

model.train()
for step in range(2000):
    optimizer.zero_grad()
    predictions = model(X_train)
    loss = criterion(predictions, y_train)
    loss.backward()
    optimizer.step()

# Step 4: Evaluation Component
# The baseline test loss is the mean squared error (or L2 loss) between the network's predicted time derivatives
# and the target time derivatives evaluated on the test set.
model.eval()
with torch.no_grad():
    test_preds = model(X_test)
    # MSE loss is mean squared error
    test_loss = criterion(test_preds, y_test).item()

# Step 5: Final Output Step
# Multiply the resulting baseline test loss scalar by 10^3
candidate_result = float(test_loss * 1e3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))