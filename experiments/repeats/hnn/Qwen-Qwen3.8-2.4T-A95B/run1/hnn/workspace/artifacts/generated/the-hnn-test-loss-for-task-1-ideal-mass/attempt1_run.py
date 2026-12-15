import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json

# Step 1: ODE integrator for data generation
def generate_trajectory(q0, p0, T=2*np.pi, n_points=30):
    def ode_system(t, y):
        q, p = y
        return [p, -q]
    
    t_eval = np.linspace(0, T, n_points)
    sol = solve_ivp(ode_system, [0, T], [q0, p0], method='RK45',
                    rtol=1e-9, atol=1e-9, t_eval=t_eval)
    return sol.y.T  # shape (n_points, 2)

# Step 2: Data sampling procedure
def sample_data(n_traj, sigma=0.1, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    
    trajectories = []
    for _ in range(n_traj):
        # Sample energy uniformly in [0.2, 1]
        H0 = rng.uniform(0.2, 1.0)
        # Sample angle uniformly
        theta = rng.uniform(0, 2*np.pi)
        # q0^2 + p0^2 = 2*H0
        r = np.sqrt(2 * H0)
        q0 = r * np.cos(theta)
        p0 = r * np.sin(theta)
        
        traj = generate_trajectory(q0, p0)
        trajectories.append(traj)
    
    # Stack all trajectories: shape (n_traj * 30, 2)
    data = np.vstack(trajectories)
    
    # Add Gaussian noise
    noise = rng.normal(0, sigma, size=data.shape)
    data_noisy = data + noise
    
    # Compute analytic derivative targets from noisy observations
    q_noisy = data_noisy[:, 0]
    p_noisy = data_noisy[:, 1]
    dq_dt = p_noisy  # target for dq/dt
    dp_dt = -q_noisy  # target for dp/dt
    
    return data_noisy, dq_dt, dp_dt

# Step 3: HNN model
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

# Step 4: HNN loss
def hnn_loss(model, coords, dq_target, dp_target, weight_decay=0.0):
    coords.requires_grad_(True)
    H = model(coords)
    
    # Compute gradients
    grad_H = torch.autograd.grad(H.sum(), coords, create_graph=True)[0]
    dH_dq = grad_H[:, 0]
    dH_dp = grad_H[:, 1]
    
    # HNN predictions: dq/dt = dH/dp, dp/dt = -dH/dq
    pred_dq = dH_dp
    pred_dp = -dH_dq
    
    # Loss: mean over examples
    loss = torch.mean((pred_dq - dq_target)**2 + (pred_dp - dp_target)**2)
    
    # Add weight decay if specified
    if weight_decay > 0:
        l2_reg = 0.0
        for param in model.parameters():
            l2_reg = l2_reg + torch.sum(param**2)
        loss = loss + weight_decay * l2_reg
    
    return loss

# Step 5: Training loop
def train_model(train_coords, train_dq, train_dp, seed):
    torch.manual_seed(seed)
    model = HNN()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    coords_tensor = torch.tensor(train_coords, dtype=torch.float32)
    dq_tensor = torch.tensor(train_dq, dtype=torch.float32)
    dp_tensor = torch.tensor(train_dp, dtype=torch.float32)
    
    # 2000 Adam steps (warm-start is just first 500 of these, same lr)
    for step in range(2000):
        optimizer.zero_grad()
        loss = hnn_loss(model, coords_tensor, dq_tensor, dp_tensor, weight_decay=1e-4)
        loss.backward()
        optimizer.step()
    
    return model

# Step 6: Test evaluation
def evaluate_model(model, test_coords, test_dq, test_dp):
    model.eval()
    with torch.no_grad():
        pass  # We need grad for autograd, so we don't use no_grad
    
    coords_tensor = torch.tensor(test_coords, dtype=torch.float32)
    dq_tensor = torch.tensor(test_dq, dtype=torch.float32)
    dp_tensor = torch.tensor(test_dp, dtype=torch.float32)
    
    coords_tensor.requires_grad_(True)
    H = model(coords_tensor)
    
    grad_H = torch.autograd.grad(H.sum(), coords_tensor, create_graph=False)[0]
    dH_dq = grad_H[:, 0]
    dH_dp = grad_H[:, 1]
    
    pred_dq = dH_dp
    pred_dp = -dH_dq
    
    # Test loss without weight decay
    loss = torch.mean((pred_dq - dq_tensor)**2 + (pred_dp - dp_tensor)**2)
    
    return loss.item()

# Step 7: Multiple runs
def run_experiment(seed):
    rng = np.random.default_rng(seed)
    
    # Generate training data
    train_data, train_dq, train_dp = sample_data(25, sigma=0.1, rng=rng)
    
    # Generate test data
    test_data, test_dq, test_dp = sample_data(25, sigma=0.1, rng=rng)
    
    # Train model
    model = train_model(train_data, train_dq, train_dp, seed)
    
    # Evaluate
    test_loss = evaluate_model(model, test_data, test_dq, test_dp)
    
    return test_loss

# Run 5 independent experiments
n_runs = 5
test_losses = []

for i in range(n_runs):
    seed = i * 1000 + 42
    loss = run_experiment(seed)
    test_losses.append(loss)
    print(f"Run {i+1}: test loss = {loss:.6f}")

# Step 8: Compute candidate_result
mean_test_loss = np.mean(test_losses)
candidate_result = float(mean_test_loss * 1000)

print(f"\nMean test loss: {mean_test_loss:.6f}")
print(f"Candidate result (x10^3): {candidate_result:.6f}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))