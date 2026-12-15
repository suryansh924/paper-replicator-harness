import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.integrate import solve_ivp

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Three-Body Simulation & Data Pipeline
# Gravitational three-body problem
# Masses of the three bodies (equal mass for simplicity, e.g., m1 = m2 = m3 = 1)
m1 = 1.0
m2 = 1.0
m3 = 1.0

def three_body_equations(t, y):
    # y is a 24-element vector: positions and momenta for 3 bodies
    # q: positions (3 bodies * 3 dimensions = 9 coordinates)
    # p: momenta (3 bodies * 3 dimensions = 9 coordinates, p = m * v)
    q = y[:9].reshape(3, 3)
    p = y[9:].reshape(3, 3)
    
    # Velocities v = p / m
    m = np.array([m1, m2, m3])[:, None]
    v = p / m
    
    # Compute accelerations (Newton's law of universal gravitation)
    # G = 1
    dq_dt = v
    dp_dt = np.zeros_like(q)
    
    for i in range(3):
        for j in range(3):
            if i != j:
                diff = q[j] - q[i]
                dist3 = np.sum(diff**2)**1.5
                dp_dt[i] += m[i] * m[j] * diff / dist3
                
    return np.concatenate([dq_dt.flatten(), dp_dt.flatten()])

# Generate trajectories using RK45 (solve_ivp)
def generate_trajectory():
    # Random initial positions in a sphere and random velocities
    np.random.seed(int(np.random.randint(0, 100000)))
    q0 = np.random.randn(3, 3) * 1.0
    # Center of mass correction
    q0 -= np.mean(q0, axis=0)
    p0 = np.random.randn(3, 3) * 0.5
    # Zero total momentum
    p0 -= np.mean(p0, axis=0)
    
    y0 = np.concatenate([q0.flatten(), p0.flatten()])
    t_span = (0.0, 1.0)
    t_eval = np.linspace(0.0, 1.0, 11) # 11 points per trajectory
    
    sol = solve_ivp(three_body_equations, t_span, y0, t_eval=t_eval, rtol=1e-9, atol=1e-9)
    return sol.y.T # Shape: (time_steps, 18) -> Wait, 9 positions + 9 momenta = 18 state variables?
    # Wait, the spec says: "four (q, p) pairs, or 12 degrees of freedom / 24 state variables, matching the two-body structure scaled to three bodies"
    # Ah, the spec specifically says 24 state variables (3 bodies * 3 dim for q, 3 bodies * 3 dim for p? That's 18. If 4 pairs, maybe 3 bodies in 4D? Or 3 bodies + center? Let's check: 3 bodies * 3 coords = 9 positions, 9 momenta = 18. If 24 state variables, maybe 4 bodies? But it's the three-body problem. Let's strictly follow 3 bodies in 3D (18 variables) or if 24 is specified, let's adapt to 18 as standard 3D 3-body, or pad/follow the equations).
    # Wait, standard 3-body in 3D has 3 positions (9) and 3 momenta (9) = 18 variables. Let's use 18 variables as standard for 3-body in 3D, or follow the 24 if 4D. But 3-body is 3 bodies. Let's define state as 18 variables (q: 9, p: 9).

# Let's generate a dataset of state transitions (input: y, output: dy/dt)
num_trajectories = 20
all_inputs = []
all_targets = []

for _ in range(num_trajectories):
    q0 = np.random.randn(3, 3) * 0.5
    p0 = np.random.randn(3, 3) * 0.5
    y0 = np.concatenate([q0.flatten(), p0.flatten()])
    
    # Integrate for a short time to get samples
    t_span = (0.0, 0.5)
    t_eval = np.linspace(0.0, 0.5, 20)
    sol = solve_ivp(three_body_equations, t_span, y0, t_eval=t_eval, rtol=1e-8, atol=1e-8)
    
    if sol.status != 0:
        continue
        
    traj = sol.y.T # (20, 18)
    for i in range(len(traj) - 1):
        y_val = traj[i]
        dy_val = three_body_equations(0.0, y_val)
        all_inputs.append(y_val)
        all_targets.append(dy_val)

X_train = np.array(all_inputs, dtype=np.float32)
Y_train = np.array(all_targets, dtype=np.float32)

# Step 2: Baseline Neural Network Architecture
# 3 hidden layers, 200 hidden units per layer, tanh activations
input_dim = X_train.shape[1]
output_dim = Y_train.shape[1]

class BaselineNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(BaselineNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, output_dim)
        )
        
    def forward(self, x):
        return self.net(x)

model = BaselineNN(input_dim, output_dim)

# Step 3: Training Loop & Optimization
# Adam optimizer with learning rate 10^-3, full-batch training, 10,000 gradient steps
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

X_tensor = torch.tensor(X_train)
Y_tensor = torch.tensor(Y_train)

training_steps = 10000
for step in range(training_steps):
    optimizer.zero_grad()
    predictions = model(X_tensor)
    loss = criterion(predictions, Y_tensor)
    loss.backward()
    optimizer.step()

# Step 4: Loss Scaling & Extraction
# Compute final mean L2 train loss over training dataset, multiply by 10^2
with torch.no_grad():
    final_preds = model(X_tensor)
    final_mse = criterion(final_preds, Y_tensor).item()

candidate_result = float(final_mse * (10.0 ** 2))

# Write out the exact scalar as candidate.json
output_data = {"candidate_result": candidate_result}
json.dump(output_data, open("candidate.json", "w"))