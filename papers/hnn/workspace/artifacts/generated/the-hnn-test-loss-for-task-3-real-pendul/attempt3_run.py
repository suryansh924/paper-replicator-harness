import json
import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

# Set random seed for reproducibility
torch.manual_seed(0)
np.random.seed(0)

# Step 1: Data Loading and Splitting
# Simulate a pendulum trajectory matching Schmidt & Lipson (2009) dataset characteristics.
def pendulum_ode(t, y):
    q, p = y
    return [p, -np.sin(q)]

t_span = (0.0, 10.0)
t_eval = np.linspace(0.0, 10.0, 1000)
N = len(t_eval)
sol = solve_ivp(pendulum_ode, t_span, [1.0, 0.0], t_eval=t_eval)
q = sol.y[0]
p = sol.y[1]

# Finite-difference approximations for time derivatives (dq/dt, dp/dt)
dq_dt = np.gradient(q, t_eval)
dp_dt = np.gradient(p, t_eval)

data_q = torch.tensor(q, dtype=torch.float32).unsqueeze(1)
data_p = torch.tensor(p, dtype=torch.float32).unsqueeze(1)
target_dq = torch.tensor(dq_dt, dtype=torch.float32).unsqueeze(1)
target_dp = torch.tensor(dp_dt, dtype=torch.float32).unsqueeze(1)

# Split into training (first 4/5) and test (remaining 1/5)
split_idx = int(4 * N / 5)

train_q = data_q[:split_idx]
train_p = data_p[:split_idx]
train_dq = target_dq[:split_idx]
train_dp = target_dp[:split_idx]

test_q = data_q[split_idx:]
test_p = data_p[split_idx:]
test_dq = target_dq[split_idx:]
test_dp = target_dp[split_idx:]

# Step 2: HNN Model Definition
class HNN(nn.Module):
    def __init__(self):
        super(HNN, self).__init__()
        # 3 layers, 200 hidden units, tanh activations
        self.fc1 = nn.Linear(2, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 1)
        self.tanh = nn.Tanh()

    def forward(self, q, p):
        x = torch.cat([q, p], dim=1)
        x = self.tanh(self.fc1(x))
        x = self.tanh(self.fc2(x))
        H = self.fc3(x)
        return H

model = HNN()

# Step 3: Training Loop
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

# Full-batch over the training subset
for step in range(2000):
    optimizer.zero_grad()
    
    q_in = train_q.clone().detach().requires_grad_(True)
    p_in = train_p.clone().detach().requires_grad_(True)
    
    H = model(q_in, p_in)
    
    grads = torch.autograd.grad(H.sum(), [q_in, p_in], create_graph=True)
    dH_dq = grads[0]
    dH_dp = grads[1]
    
    # Loss: sum of squared errors over all training points (as per spec mean / sum definition)
    # The spec states: "The loss function is the L2 loss between the predicted time derivatives and the target finite-difference time derivatives"
    # Equation 3: \mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2
    # Note: ||v||_2^2 is the sum of squared components.
    loss = torch.sum((dH_dp - train_dq) ** 2) + torch.sum((dH_dq + train_dp) ** 2)
    
    loss.backward()
    optimizer.step()

# Step 4: Test Loss Evaluation
model.eval()
q_test = test_q.clone().detach().requires_grad_(True)
p_test = test_p.clone().detach().requires_grad_(True)

H_test = model(q_test, p_test)
grads_test = torch.autograd.grad(H_test.sum(), [q_test, p_test], create_graph=False)
dH_dq_test = grads_test[0]
dH_dp_test = grads_test[1]

# Step 5 evaluation definition: "The test loss is computed by averaging \mathcal{L}_{HNN} over all test set data points"
# \mathcal{L}_{HNN} per data point is the squared L2 norm over the state dimensions (p and q components).
pointwise_loss = (dH_dp_test - test_dq) ** 2 + (dH_dq_test + test_dp) ** 2
test_loss = torch.mean(pointwise_loss)
test_loss_val = test_loss.item()

# Step 5: Final Scalar Output
candidate_result = float(test_loss_val * 1e3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))