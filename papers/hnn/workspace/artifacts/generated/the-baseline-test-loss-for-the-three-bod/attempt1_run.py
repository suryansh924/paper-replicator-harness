import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.integrate import solve_ivp

# Step 1: Dataset Generation / Loading
# Generate three-body problem trajectories using Newtonian gravity.
# Masses
m1 = 1.0
m2 = 1.0
m3 = 1.0

def three_body_derivs(t, y):
    # y contains positions and velocities: [q1x, q1y, q2x, q2y, q3x, q3y, v1x, v1y, v2x, v2y, v3x, v3y]
    q = y[:6].reshape(3, 2)
    v = y[6:].reshape(3, 2)
    
    q1, q2, q3 = q[0], q[1], q[2]
    
    r12 = np.linalg.norm(q2 - q1)
    r13 = np.linalg.norm(q3 - q1)
    r23 = np.linalg.norm(q3 - q2)
    
    # Avoid division by zero
    r12 = max(r12, 1e-8)
    r13 = max(r13, 1e-8)
    r23 = max(r23, 1e-8)
    
    f1 = m2 * (q2 - q1) / (r12**3) + m3 * (q3 - q1) / (r13**3)
    f2 = m1 * (q1 - q2) / (r12**3) + m3 * (q3 - q2) / (r23**3)
    f3 = m1 * (q1 - q3) / (r13**3) + m2 * (q2 - q3) / (r23**3)
    
    a = np.vstack([f1, f2, f3]) # accelerations (dq/dt = v, dp/dt = a since m=1)
    
    derivs = np.concatenate([v.flatten(), a.flatten()])
    return derivs

# Generate a set of initial conditions and simulate trajectories
np.random.seed(42)
num_trajectories = 10
steps_per_traj = 50
dt = 0.05

all_inputs = []
all_targets = []

for _ in range(num_trajectories):
    # Random initial positions in a disk
    q0 = np.random.randn(6) * 0.5
    # Random initial velocities
    v0 = np.random.randn(6) * 0.2
    y0 = np.concatenate([q0, v0])
    
    t_span = (0, steps_per_traj * dt)
    t_eval = np.linspace(t_span[0], t_span[1], steps_per_traj)
    
    sol = solve_ivp(three_body_derivs, t_span, y0, t_eval=t_eval, method='RK45')
    
    for i in range(sol.y.shape[1]):
        state = sol.y[:, i]
        # Input: [q, p] concatenated (here p = v since m=1)
        inp = state
        # Target: time derivatives [dq/dt, dp/dt]
        target = three_body_derivs(0, state)
        all_inputs.append(inp)
        all_targets.append(target)

X = np.array(all_inputs, dtype=np.float32)
Y = np.array(all_targets, dtype=np.float32)

# 80/20 train/test split
split_idx = int(0.8 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
Y_train, Y_test = Y[:split_idx], Y[split_idx:]

# Step 2: Baseline Network Definition
class ThreeBodyNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 12)
        )
        
    def forward(self, x):
        return self.net(x)

model = ThreeBodyNN()

# Step 3: Training Loop
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

X_train_t = torch.tensor(X_train)
Y_train_t = torch.tensor(Y_train)

epochs = 300
for epoch in range(epochs):
    optimizer.zero_grad()
    preds = model(X_train_t)
    loss = criterion(preds, Y_train_t)
    loss.backward()
    optimizer.step()

# Step 4: Test Loss Evaluation
model.eval()
X_test_t = torch.tensor(X_test)
Y_test_t = torch.tensor(Y_test)

with torch.no_grad():
    test_preds = model(X_test_t)
    test_loss = criterion(test_preds, Y_test_t).item()

# Step 5: Scaling and Output Generation
# Multiply baseline test loss by 10^2 as specified in Table 2 format
candidate_result = float(test_loss * (10**2))

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))