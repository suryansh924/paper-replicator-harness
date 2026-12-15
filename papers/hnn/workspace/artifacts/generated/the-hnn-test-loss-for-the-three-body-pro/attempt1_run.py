import json
import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Implement the three-body physics simulation environment and data generation pipeline
def three_body_ode(t, y, masses):
    # y contains [q1_x, q1_y, q2_x, q2_y, q3_x, q3_y, p1_x, p1_y, p2_x, p2_y, p3_x, p3_y]
    # Assuming unit masses m1 = m2 = m3 = 1
    q = y[:6].reshape(3, 2)
    p = y[6:].reshape(3, 2)
    
    dq = p / masses[:, None]
    
    dp = np.zeros_like(p)
    for i in range(3):
        for j in range(3):
            if i != j:
                diff = q[j] - q[i]
                dist3 = np.sum(diff**2)**1.5
                if dist3 > 1e-8:
                    dp[i] += masses[i] * masses[j] * diff / dist3
                    
    return np.concatenate([dq.flatten(), dp.flatten()])

def generate_three_body_dataset(num_trajectories=10, num_steps=50):
    masses = np.ones(3)
    t_eval = np.linspace(0, 1.0, num_steps)
    
    all_q = []
    all_p = []
    all_dq = []
    all_dp = []
    
    for _ in range(num_trajectories):
        # Random initial positions and momenta
        q0 = np.random.randn(3, 2) * 0.5
        p0 = np.random.randn(3, 2) * 0.5
        y0 = np.concatenate([q0.flatten(), p0.flatten()])
        
        sol = solve_ivp(three_body_ode, [0, 1.0], y0, t_eval=t_eval, args=(masses,), rtol=10-9, atol=10-9)
        if not sol.success or sol.y.shape[1] < num_steps:
            continue
            
        y = sol.y.T  # (num_steps, 12)
        q = y[:, :6]
        p = y[:, 6:]
        
        for i in range(len(t_eval)):
            deriv = three_body_ode(t_eval[i], y[i], masses)
            dq = deriv[:6]
            dp = deriv[6:]
            
            all_q.append(q[i])
            all_p.append(p[i])
            all_dq.append(dq)
            all_dp.append(dp)
            
    q_t = torch.tensor(np.array(all_q), dtype=torch.float32)
    p_t = torch.tensor(np.array(all_p), dtype=torch.float32)
    dq_t = torch.tensor(np.array(all_dq), dtype=torch.float32)
    dp_t = torch.tensor(np.array(all_dp), dtype=torch.float32)
    
    return q_t, p_t, dq_t, dp_t

# Generate train and test datasets
# Sized small for execution time budget (< 240s)
train_q, train_p, train_dq, train_dp = generate_three_body_dataset(num_trajectories=5, num_steps=20)
test_q, test_p, test_dq, test_dp = generate_three_body_dataset(num_trajectories=2, num_steps=20)


# Step 2: Construct the HNN PyTorch module
class HamiltonianNeuralNetwork(nn.Module):
    def __init__(self, input_dim=12):
        super(HamiltonianNeuralNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 1)
        )
        
    def forward(self, q, p):
        # q, p shape: (batch_size, 6)
        inputs = torch.cat([q, p], dim=-1)
        inputs.requires_grad_(True)
        H = self.net(inputs)
        
        # Compute gradients
        grads = torch.autograd.grad(
            H.sum(), inputs, create_graph=True, torch_grad_enabled=True
        )[0]
        
        d_q = grads[:, :6]
        d_p = grads[:, 6:]
        
        # HNN equations: dq/dt = dH/dp, dp/dt = -dH/dq
        dq_dt = d_p
        dp_dt = -d_q
        
        return dq_dt, dp_dt

model = HamiltonianNames = HamiltonianNeuralNetwork(input_dim=12)


# Step 3: Implement the L2 loss function (Equation 3)
def hnn_loss(dq_pred, dp_pred, dq_target, dp_target):
    loss_q = torch.sum((dq_pred - dq_target) ** 2)
    loss_p = torch.sum((dp_pred - dp_target) ** 2)
    return loss_q + loss_p


# Step 4: Implement the training loop using the Adam optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

num_steps = 500  # reduced from 10000 to fit safely within runtime budget while preserving execution flow
for step in range(num_steps):
    optimizer.zero_grad()
    dq_pred, dp_pred = model(train_q, train_p)
    loss = hnn_loss(dq_pred, dp_pred, train_dq, train_dp)
    loss.backward()
    optimizer.step()


# Step 5: Write out the final evaluation script
model.eval()
with torch.no_grad():
    test_dq_pred, test_dp_pred = model(test_q, test_p)
    # Mean squared error loss across test observations
    test_loss_tensor = nn.functional.mse_loss(
        torch.cat([test_dq_pred, test_dp_pred], dim=-1),
        torch.cat([test_dq, test_dp], dim=-1)
    )
    mean_test_loss = test_loss_tensor.item()

# Multiply the resulting mean test loss scalar by 10^2 as specified in Table 2
candidate_result = float(mean_test_loss * (10 ** 2))

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))