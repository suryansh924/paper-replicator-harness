import json
import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: System & Data Generation (Three-Body Problem)
# Masses and gravitational constant
m = [1.0, 1.0, 1.0]
g = 1.0

def three_body_equations(t, y):
    # y contains [q1x, q1y, q2x, q2y, q3x, q3y, p1x, p1y, p2x, p2y, p3x, p3y]
    q = y[:6].reshape(3, 2)
    p = y[6:].reshape(3, 2)
    
    dq = p / np.array(m)[:, None]
    dp = np.zeros_like(p)
    
    for i in range(3):
        for j in range(3):
            if i != j:
                diff = q[j] - q[i]
                dist3 = (np.linalg.norm(diff) ** 2 + 1e-6) ** 1.5  # Softened to avoid division by zero
                dp[i] += g * m[i] * m[j] * diff / dist3
                
    return np.concatenate([dq.flatten(), dp.flatten()])

def total_energy(q, p):
    # q: (..., 3, 2), p: (..., 3, 2)
    kinetic = 0.5 * np.sum(p**2 / np.array(m)[:, None], axis=(-1, -2))
    potential = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            dist = np.sqrt(np.sum((q[..., i, :] - q[..., j, :])**2, axis=-1) + 1e-12)
            potential -= g * m[i] * m[j] / dist
    return kinetic + potential

# Generate training data trajectories
# Initial conditions sampled randomly
n_trajectories = 10
t_span = (0.0, 1.0)
t_eval = np.linspace(0.0, 1.0, 11)

dataset_states = []
dataset_derivatives = []

for _ in range(n_trajectories):
    # Random initial positions and momenta, well-separated to avoid close encounters
    q0 = np.random.randn(3, 2) * 0.2 + np.array([[0.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
    p0 = np.random.randn(3, 2) * 0.2
    # Center of mass correction
    p0 -= np.mean(p0, axis=0, keepdims=True)
    y0 = np.concatenate([q0.flatten(), p0.flatten()])
    
    sol = solve_ivp(three_body_equations, t_span, y0, t_eval=t_eval, rtol=1e-9, atol=1e-9)
    if sol.success and sol.y.shape[1] == len(t_eval):
        for i in range(len(t_eval)):
            state = sol.y[:, i]
            deriv = three_body_equations(t_eval[i], state)
            dataset_states.append(state)
            dataset_derivatives.append(deriv)

X_train = np.array(dataset_states, dtype=np.float32)
Y_train = np.array(dataset_derivatives, dtype=np.float32)

# Step 2: Baseline Neural Network Architecture & Training
class BaselineNN(nn.Module):
    def __init__(self):
        super(BaselineNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 12)
        )
        
    def forward(self, x):
        return self.net(x)

model = BaselineNN()
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.MSELoss()

X_tensor = torch.tensor(X_train)
Y_tensor = torch.tensor(Y_train)

# Step 3: Training Loop
model.train()
for step in range(2000):
    optimizer.zero_grad()
    predictions = model(X_tensor)
    loss = criterion(predictions, Y_tensor)
    loss.backward()
    optimizer.step()

# Step 4: Evaluation Pipeline (Energy MSE)
model.eval()

# Generate a test trajectory
q0_test = np.random.randn(3, 2) * 0.2 + np.array([[0.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
p0_test = np.random.randn(3, 2) * 0.2
p0_test -= np.mean(p0_test, axis=0, keepdims=True)
y0_test = np.concatenate([q0_test.flatten(), p0_test.flatten()])

t_eval_test = np.linspace(0.0, 1.0, 50)

# True trajectory integration
sol_true = solve_ivp(three_body_equations, (0.0, 1.0), y0_test, t_eval=t_eval_test, rtol=1e-9, atol=1e-9)

# Baseline learned dynamics integration
def learned_dynamics(t, y):
    with torch.no_grad():
        y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
        d_tensor = model(y_tensor)
        return d_tensor.numpy().squeeze(0)

sol_pred = solve_ivp(learned_dynamics, (0.0, 1.0), y0_test, t_eval=t_eval_test, rtol=1e-9, atol=1e-9)

# Compute total energy along true and predicted trajectories
q_true = sol_true.y[:6].T.reshape(-1, 3, 2)
p_true = sol_true.y[6:].T.reshape(-1, 3, 2)
energy_true = total_energy(q_true, p_true)

q_pred = sol_pred.y[:6].T.reshape(-1, 3, 2)
p_pred = sol_pred.y[6:].T.reshape(-1, 3, 2)
energy_pred = total_energy(q_pred, p_pred)

# Align lengths in case of integration failure length mismatch
min_len = min(len(energy_true), len(energy_pred))
energy_true = energy_true[:min_len]
energy_pred = energy_pred[:min_len]

# Compute MSE between true total energy trajectory and baseline predicted trajectory
energy_mse = np.mean((energy_true - energy_pred)**2)

# Step 5: Multiply by 10^2
candidate_result = float(energy_mse * (10**2))

# Write output
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))