import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json

# ============================================================
# Step 1: Implement the true mass-spring ODE and data generation
# ============================================================

def true_dynamics(t, y):
    q, p = y
    return [p, -q]

def generate_trajectory(H0, angle, T=1.0, n_steps=30):
    q0 = np.sqrt(2.0 * H0) * np.cos(angle)
    p0 = np.sqrt(2.0 * H0) * np.sin(angle)
    t_eval = np.linspace(0, T, n_steps)
    sol = solve_ivp(true_dynamics, [0, T], [q0, p0], method='RK45',
                    t_eval=t_eval, rtol=1e-9, atol=1e-9)
    q_traj = sol.y[0]
    p_traj = sol.y[1]
    return q_traj, p_traj, t_eval

def generate_data(n_traj, T=1.0, n_steps=30, sigma=0.1, seed=None):
    rng = np.random.RandomState(seed)
    all_q = []
    all_p = []
    all_dq = []
    all_dp = []
    all_t = None
    initial_conditions = []
    for _ in range(n_traj):
        H0 = rng.uniform(0.2, 1.0)
        angle = rng.uniform(0, 2 * np.pi)
        q0 = np.sqrt(2.0 * H0) * np.cos(angle)
        p0 = np.sqrt(2.0 * H0) * np.sin(angle)
        initial_conditions.append((q0, p0))
        q_traj, p_traj, t_eval = generate_trajectory(H0, angle, T, n_steps)
        # Add noise
        q_noisy = q_traj + rng.normal(0, sigma, n_steps)
        p_noisy = p_traj + rng.normal(0, sigma, n_steps)
        # Analytic derivative targets from noisy data
        dq_target = p_noisy.copy()
        dp_target = -q_noisy.copy()
        all_q.append(q_noisy)
        all_p.append(p_noisy)
        all_dq.append(dq_target)
        all_dp.append(dp_target)
        all_t = t_eval
    all_q = np.concatenate(all_q)
    all_p = np.concatenate(all_p)
    all_dq = np.concatenate(all_dq)
    all_dp = np.concatenate(all_dp)
    return all_q, all_p, all_dq, all_dp, all_t, initial_conditions

# Generate training and test data
np.random.seed(42)
torch.manual_seed(42)

train_q, train_p, train_dq, train_dp, t_eval, _ = generate_data(25, seed=42)
test_q, test_p, test_dq, test_dp, _, test_initial_conditions = generate_data(25, seed=123)

# ============================================================
# Step 2: Implement the HNN model
# ============================================================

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

    def hamiltonian_gradient(self, x):
        x = x.requires_grad_(True)
        H = self.net(x)
        grad = torch.autograd.grad(H.sum(), x, create_graph=True)[0]
        dH_dq = grad[:, 0]
        dH_dp = grad[:, 1]
        return dH_dq, dH_dp

model = HNN()

# ============================================================
# Step 3: Implement the HNN loss function
# ============================================================

def compute_loss(model, q, p, dq_target, dp_target, weight_decay=1e-4):
    x = torch.stack([q, p], dim=1)
    dH_dq, dH_dp = model.hamiltonian_gradient(x)
    
    # HNN loss: ||dH/dp - dq||^2 + ||dH/dq + dp||^2
    loss_dq = torch.mean((dH_dp - dq_target) ** 2)
    loss_dp = torch.mean((dH_dq + dp_target) ** 2)
    
    # Weight decay
    l2_reg = torch.tensor(0.0)
    for param in model.parameters():
        l2_reg = l2_reg + torch.sum(param ** 2)
    
    loss = loss_dq + loss_dp + weight_decay * l2_reg
    return loss

# ============================================================
# Step 4: Train the HNN
# ============================================================

# Convert to tensors
train_q_t = torch.tensor(train_q, dtype=torch.float32)
train_p_t = torch.tensor(train_p, dtype=torch.float32)
train_dq_t = torch.tensor(train_dq, dtype=torch.float32)
train_dp_t = torch.tensor(train_dp, dtype=torch.float32)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(2000):
    optimizer.zero_grad()
    loss = compute_loss(model, train_q_t, train_p_t, train_dq_t, train_dp_t)
    loss.backward()
    optimizer.step()
    if (step + 1) % 500 == 0:
        print(f"Step {step+1}, Loss: {loss.item():.6f}")

# ============================================================
# Step 5: Implement the energy metric evaluation
# ============================================================

# Use float64 for integration to match rtol=1e-9 precision
model.eval()

# Convert model to float64 for high-precision integration
model64 = HNN()
model64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
model64.eval()

def hnn_dynamics(t, y):
    x = torch.tensor([[y[0], y[1]]], dtype=torch.float64)
    with torch.enable_grad():
        x_grad = x.requires_grad_(True)
        H = model64.net(x_grad)
        grad = torch.autograd.grad(H.sum(), x_grad)[0]
        dH_dq = grad[0, 0].item()
        dH_dp = grad[0, 1].item()
    return [dH_dp, -dH_dq]

T = 1.0
n_steps = 30
t_eval_metric = np.linspace(0, T, n_steps)

energy_mses = []

for j in range(25):
    q0, p0 = test_initial_conditions[j]
    
    # Integrate HNN dynamics
    sol_hnn = solve_ivp(hnn_dynamics, [0, T], [q0, p0], method='RK45',
                        t_eval=t_eval_metric, rtol=1e-9, atol=1e-9)
    
    # Integrate true dynamics
    sol_true = solve_ivp(true_dynamics, [0, T], [q0, p0], method='RK45',
                         t_eval=t_eval_metric, rtol=1e-9, atol=1e-9)
    
    # Compute energies
    E_hnn = 0.5 * (sol_hnn.y[0] ** 2 + sol_hnn.y[1] ** 2)
    E_true = 0.5 * (sol_true.y[0] ** 2 + sol_true.y[1] ** 2)
    
    # MSE
    mse = np.mean((E_hnn - E_true) ** 2)
    energy_mses.append(mse)

# ============================================================
# Step 6: Write out candidate_result
# ============================================================

mean_energy_mse = np.mean(energy_mses)
candidate_result = float(mean_energy_mse * 1e3)

print(f"Mean Energy MSE (x10^3): {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))