import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json

# Step 1: Implement the ODE integrator and data generator
np.random.seed(42)
torch.manual_seed(42)

def generate_data(n_traj, n_points=30, t_span=(0, 2*np.pi), sigma=0.1):
    all_q = []
    all_p = []
    all_dq = []
    all_dp = []
    
    for i in range(n_traj):
        # Sample initial energy uniformly from [0.2, 1.0]
        H0 = np.random.uniform(0.2, 1.0)
        # Sample angle uniformly from [0, 2*pi)
        theta = np.random.uniform(0, 2*np.pi)
        # Initial conditions: H = 0.5*(q^2 + p^2) = H0
        r = np.sqrt(2 * H0)
        q0 = r * np.cos(theta)
        p0 = r * np.sin(theta)
        
        # Define ODE system
        def ode_system(t, y):
            q, p = y
            return [p, -q]
        
        # Time points
        t_eval = np.linspace(t_span[0], t_span[1], n_points)
        
        # Integrate
        sol = solve_ivp(ode_system, t_span, [q0, p0], method='RK45',
                       t_eval=t_eval, rtol=1e-9, atol=1e-9)
        
        q_clean = sol.y[0]
        p_clean = sol.y[1]
        
        # Add Gaussian noise
        q_noisy = q_clean + sigma * np.random.randn(n_points)
        p_noisy = p_clean + sigma * np.random.randn(n_points)
        
        # Compute analytic derivatives from noisy observations
        dq_dt = p_noisy  # dq/dt = p
        dp_dt = -q_noisy  # dp/dt = -q
        
        all_q.append(q_noisy)
        all_p.append(p_noisy)
        all_dq.append(dq_dt)
        all_dp.append(dp_dt)
    
    all_q = np.concatenate(all_q)
    all_p = np.concatenate(all_p)
    all_dq = np.concatenate(all_dq)
    all_dp = np.concatenate(all_dp)
    
    return all_q, all_p, all_dq, all_dp

# Generate training data (25 trajectories x 30 points = 750 samples)
train_q, train_p, train_dq, train_dp = generate_data(25)
# Generate test data (25 trajectories x 30 points = 750 samples)
test_q, test_p, test_dq, test_dp = generate_data(25)

# Convert to torch tensors
train_inputs = torch.tensor(np.stack([train_q, train_p], axis=1), dtype=torch.float32)
train_targets = torch.tensor(np.stack([train_dq, train_dp], axis=1), dtype=torch.float32)

# Step 2: Build the HNN model
class HNN(nn.Module):
    def __init__(self):
        super(HNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 1)
        )
    
    def forward(self, x):
        return self.net(x)

model = HNN()

# Step 3: Implement the HNN loss function
def hnn_loss(model, inputs, targets, weight_decay=0.0):
    inputs_grad = inputs.clone().detach().requires_grad_(True)
    
    # Forward pass
    H = model(inputs_grad)  # (N, 1)
    
    # Compute gradients via autograd
    grad_H = torch.autograd.grad(
        outputs=H.sum(),
        inputs=inputs_grad,
        create_graph=True
    )[0]  # (N, 2)
    
    dH_dq = grad_H[:, 0]
    dH_dp = grad_H[:, 1]
    
    # Targets
    dq_dt = targets[:, 0]
    dp_dt = targets[:, 1]
    
    # HNN loss: mean over samples of [(dH/dp - dq/dt)^2 + (dH/dq + dp/dt)^2]
    loss = torch.mean((dH_dp - dq_dt)**2 + (dH_dq + dp_dt)**2)
    
    # Add weight decay if specified (L2 penalty: wd * sum of squared weights)
    if weight_decay > 0:
        l2_reg = torch.tensor(0.0)
        for param in model.parameters():
            l2_reg = l2_reg + torch.sum(param**2)
        loss = loss + weight_decay * l2_reg
    
    return loss

# Step 4: Train the model
# Adam with lr=1e-3, weight decay 1e-4 implemented as L2 penalty in loss
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(2000):
    optimizer.zero_grad()
    loss = hnn_loss(model, train_inputs, train_targets, weight_decay=1e-4)
    loss.backward()
    optimizer.step()

# Step 5: Evaluate and extract the final scalar
model.eval()

# Compute HNN loss WITHOUT weight decay on training set
with torch.no_grad():
    pass  # We need grad for autograd through the model, so don't use no_grad

final_loss = hnn_loss(model, train_inputs, train_targets, weight_decay=0.0)
candidate_result = float(final_loss.item() * 1000.0)

print(f"Final HNN train loss: {final_loss.item()}")
print(f"Candidate result (x10^3): {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))