import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json

# Fixed seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# ============================================================
# Step 1: True pendulum dynamics and data generation
# ============================================================

def true_hamiltonian(q, p):
    return 6.0 * (1.0 - np.cos(q)) + 0.5 * p**2

def true_dynamics(t, y):
    q, p = y
    dq = p
    dp = -6.0 * np.sin(q)
    return [dq, dp]

def sample_initial_condition():
    """Sample (q0, p0) such that H_true(q0, p0) is uniform in [1.3, 2.3]."""
    while True:
        # Sample q uniformly in [-pi, pi], p in a range that covers the energy
        q = np.random.uniform(-np.pi, np.pi)
        # For energy in [1.3, 2.3]: p^2/2 = E - 6(1-cos q)
        # Need p^2/2 >= 0, so E >= 6(1-cos q)
        # Max of 6(1-cos q) is 12, but we need E in [1.3, 2.3]
        # So 6(1-cos q) <= 2.3 => 1-cos q <= 2.3/6 => cos q >= 1 - 2.3/6
        # cos q >= 0.6167 => |q| <= arccos(0.6167) ~ 0.907
        # But also need E >= 6(1-cos q) >= 1.3 for some configurations
        # Let's use rejection sampling
        E_target = np.random.uniform(1.3, 2.3)
        potential = 6.0 * (1.0 - np.cos(q))
        kinetic = E_target - potential
        if kinetic >= 0:
            p = np.sqrt(2.0 * kinetic) * np.random.choice([-1, 1])
            return q, p

def generate_trajectory(q0, p0, t_eval):
    """Integrate true dynamics from (q0, p0)."""
    sol = solve_ivp(true_dynamics, [t_eval[0], t_eval[-1]], [q0, p0],
                    method='RK45', t_eval=t_eval, rtol=1e-9, atol=1e-9)
    return sol.y[0], sol.y[1]  # q(t), p(t)

# Time points: 30 observations, dt=1, t = 0, 1, ..., 29
t_eval = np.arange(30, dtype=np.float64)
n_traj = 25
n_obs = 30
sigma = 0.1

# Generate training trajectories
train_q = np.zeros((n_traj, n_obs))
train_p = np.zeros((n_traj, n_obs))
for i in range(n_traj):
    q0, p0 = sample_initial_condition()
    q_traj, p_traj = generate_trajectory(q0, p0, t_eval)
    train_q[i] = q_traj
    train_p[i] = p_traj

# Generate test trajectories
test_q = np.zeros((n_traj, n_obs))
test_p = np.zeros((n_traj, n_obs))
for i in range(n_traj):
    q0, p0 = sample_initial_condition()
    q_traj, p_traj = generate_trajectory(q0, p0, t_eval)
    test_q[i] = q_traj
    test_p[i] = p_traj

# Add Gaussian noise
train_q_noisy = train_q + sigma * np.random.randn(n_traj, n_obs)
train_p_noisy = train_p + sigma * np.random.randn(n_traj, n_obs)
test_q_noisy = test_q + sigma * np.random.randn(n_traj, n_obs)
test_p_noisy = test_p + sigma * np.random.randn(n_traj, n_obs)

# Compute analytic derivatives at noisy coordinates
train_dq = train_p_noisy.copy()  # dq/dt = p
train_dp = -6.0 * np.sin(train_q_noisy)  # dp/dt = -6 sin(q)

# Flatten training data: (750, 2) inputs, (750, 2) targets
X_train = np.stack([train_q_noisy.flatten(), train_p_noisy.flatten()], axis=1)
Y_train = np.stack([train_dq.flatten(), train_dp.flatten()], axis=1)

# Convert to torch tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
Y_train_t = torch.tensor(Y_train, dtype=torch.float32)

# ============================================================
# Step 2: HNN model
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
    
    def hamiltonian_grads(self, x):
        """Compute dH/dq and dH/dp using autograd."""
        x = x.requires_grad_(True)
        H = self.net(x)
        grads = torch.autograd.grad(H.sum(), x, create_graph=True)[0]
        dH_dq = grads[:, 0:1]
        dH_dp = grads[:, 1:2]
        return dH_dq, dH_dp

model = HNN()

# ============================================================
# Step 3: HNN training loop
# ============================================================

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
weight_decay = 1e-4
n_steps = 2000

for step in range(n_steps):
    optimizer.zero_grad()
    
    dH_dq, dH_dp = model.hamiltonian_grads(X_train_t)
    
    # Loss: ||dH/dp - dq_target||^2 + ||dH/dq + dp_target||^2
    dq_target = Y_train_t[:, 0:1]
    dp_target = Y_train_t[:, 1:2]
    
    loss_dq = torch.mean((dH_dp - dq_target)**2)
    loss_dp = torch.mean((dH_dq + dp_target)**2)
    
    # Weight decay
    l2_reg = torch.tensor(0.0)
    for param in model.parameters():
        l2_reg = l2_reg + torch.sum(param**2)
    
    loss = loss_dq + loss_dp + weight_decay * l2_reg
    
    loss.backward()
    optimizer.step()

# ============================================================
# Step 4: HNN dynamics integration
# ============================================================

model.eval()

def hnn_dynamics(t, y):
    """ODE right-hand side using trained HNN."""
    with torch.no_grad():
        x = torch.tensor([[y[0], y[1]]], dtype=torch.float32)
        x.requires_grad_(True)
        H = model.net(x)
        grads = torch.autograd.grad(H.sum(), x)[0]
        dH_dq = grads[0, 0].item()
        dH_dp = grads[0, 1].item()
    # Hamilton's equations: dq/dt = dH/dp, dp/dt = -dH/dq
    return [dH_dp, -dH_dq]

def integrate_hnn(q0, p0, t_span_eval):
    """Integrate HNN dynamics from initial condition."""
    sol = solve_ivp(hnn_dynamics, [t_span_eval[0], t_span_eval[-1]], [q0, p0],
                    method='RK45', t_eval=t_span_eval, rtol=1e-9, atol=1e-9)
    return sol.y[0], sol.y[1]

# ============================================================
# Step 5: Compute energy metric for each test trajectory
# ============================================================

def evaluate_hnn(q_arr, p_arr):
    """Evaluate H_theta at given points."""
    with torch.no_grad():
        x = torch.tensor(np.stack([q_arr, p_arr], axis=1), dtype=torch.float32)
        H = model.net(x)
    return H.numpy().flatten()

mse_values = []

for j in range(n_traj):
    # Pick a random observation from this test trajectory
    idx = np.random.randint(0, n_obs)
    q_init = test_q_noisy[j, idx]
    p_init = test_p_noisy[j, idx]
    
    # Integrate HNN dynamics over the same time span (30 time points)
    # Time span: from t=idx to t=idx+29 (or we use the full 0..29 span)
    # The spec says "over the same time span as the test trajectory"
    # We integrate from t=0 to t=29 starting from the random point
    t_int = np.arange(30, dtype=np.float64)
    
    q_pred, p_pred = integrate_hnn(q_init, p_init, t_int)
    
    # Evaluate H_theta along predicted trajectory
    H_theta = evaluate_hnn(q_pred, p_pred)
    
    # Evaluate true Hamiltonian at predicted states
    E_true = 6.0 * (1.0 - np.cos(q_pred)) + 0.5 * p_pred**2
    
    # Compute MSE
    mse_j = np.mean((H_theta - E_true)**2)
    mse_values.append(mse_j)

# ============================================================
# Step 6: Aggregate and produce final scalar
# ============================================================

avg_mse = np.mean(mse_values)
candidate_result = float(avg_mse * 1e3)

print(f"Average Energy MSE: {avg_mse}")
print(f"Candidate result (x10^3): {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))