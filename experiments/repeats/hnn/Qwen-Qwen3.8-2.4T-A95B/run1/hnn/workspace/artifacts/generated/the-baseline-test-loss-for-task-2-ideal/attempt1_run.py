import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import json

# Fix random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# ============================================================
# Step 1: Implement the pendulum ODE and trajectory generator
# ============================================================

m = 1.0
l = 1.0
g = 3.0

def hamiltonian(q, p):
    """H = 2*m*g*l*(1 - cos(q)) + l^2 * p^2 / (2*m)"""
    return 2 * m * g * l * (1 - np.cos(q)) + (l**2 * p**2) / (2 * m)

def pendulum_ode(t, y):
    """dq/dt = p, dp/dt = -g*sin(q) = -3*sin(q)"""
    q, p = y
    dqdt = p
    dpdt = -g * np.sin(q)
    return [dqdt, dpdt]

def sample_initial_conditions(E):
    """
    Sample (q0, p0) on the energy contour H(q0, p0) = E.
    q0 is sampled uniformly from the allowed range,
    p0 is determined (with random sign) from the energy constraint.
    """
    # H = 2*m*g*l*(1-cos(q)) + l^2*p^2/(2*m) = E
    # 2*g*(1-cos(q)) + p^2/2 = E  (with m=1, l=1)
    # p^2 = 2*(E - 2*g*(1-cos(q)))
    # For p^2 >= 0: E - 2*g*(1-cos(q)) >= 0
    # 1-cos(q) <= E/(2*g)
    # cos(q) >= 1 - E/(2*g)
    
    max_potential = 2 * m * g * l  # = 6 for our params
    
    if E >= max_potential:
        # Full rotation: q can be anything in [0, 2*pi]
        q0 = np.random.uniform(0, 2 * np.pi)
    else:
        # Oscillation: q is bounded
        # cos(q) >= 1 - E/(2*g)
        cos_min = 1 - E / (2 * g)
        q_max = np.arccos(cos_min)
        q0 = np.random.uniform(-q_max, q_max)
    
    # Compute p0 from energy constraint
    kinetic_energy = E - 2 * m * g * l * (1 - np.cos(q0))
    if kinetic_energy < 0:
        kinetic_energy = 0.0
    p0 = np.sqrt(2 * m * kinetic_energy / (l**2))
    
    # Random sign for p0
    if np.random.rand() < 0.5:
        p0 = -p0
    
    return q0, p0

def generate_trajectory(E, T=10.0, n_obs=30):
    """
    Integrate the pendulum ODE to produce n_obs evenly-spaced observations
    over time span [0, T].
    """
    q0, p0 = sample_initial_conditions(E)
    
    t_eval = np.linspace(0, T, n_obs)
    
    sol = solve_ivp(
        pendulum_ode,
        [0, T],
        [q0, p0],
        method='RK45',
        t_eval=t_eval,
        rtol=1e-9,
        atol=1e-9
    )
    
    # sol.y has shape (2, n_obs): [q_values, p_values]
    trajectory = sol.y.T  # shape (n_obs, 2)
    return trajectory

# ============================================================
# Step 2: Generate the full dataset
# ============================================================

n_train = 25
n_test = 25
n_obs = 30
sigma = 0.1

def generate_dataset(n_trajectories):
    """Generate n_trajectories trajectories with energies uniform in [1.3, 2.3]."""
    trajectories = []
    for i in range(n_trajectories):
        E = np.random.uniform(1.3, 2.3)
        traj = generate_trajectory(E)
        trajectories.append(traj)
    return np.array(trajectories)  # shape (n_trajectories, n_obs, 2)

train_data_clean = generate_dataset(n_train)
test_data_clean = generate_dataset(n_test)

# Add Gaussian noise with sigma = 0.1
train_data_noisy = train_data_clean + sigma * np.random.randn(*train_data_clean.shape)
test_data_noisy = test_data_clean + sigma * np.random.randn(*test_data_clean.shape)

# Compute analytic derivatives at noisy coordinates
# (dq/dt, dp/dt) = (p_noisy, -3*sin(q_noisy))
def compute_derivatives(data):
    """data shape: (n_traj, n_obs, 2) -> derivatives shape: (n_traj*n_obs, 2)"""
    q = data[:, :, 0]
    p = data[:, :, 1]
    dqdt = p
    dpdt = -g * np.sin(q)
    derivs = np.stack([dqdt, dpdt], axis=-1)  # (n_traj, n_obs, 2)
    return derivs.reshape(-1, 2)

train_inputs = train_data_noisy.reshape(-1, 2)  # (750, 2)
train_targets = compute_derivatives(train_data_noisy)  # (750, 2)

test_inputs = test_data_noisy.reshape(-1, 2)  # (750, 2)
test_targets = compute_derivatives(test_data_noisy)  # (750, 2)

# Convert to torch tensors
train_inputs_t = torch.tensor(train_inputs, dtype=torch.float32)
train_targets_t = torch.tensor(train_targets, dtype=torch.float32)
test_inputs_t = torch.tensor(test_inputs, dtype=torch.float32)
test_targets_t = torch.tensor(test_targets, dtype=torch.float32)

# ============================================================
# Step 3: Build the baseline NN model
# ============================================================

class BaselineNN(nn.Module):
    def __init__(self):
        super(BaselineNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 2)
        )
    
    def forward(self, x):
        return self.net(x)

model = BaselineNN()

# ============================================================
# Step 4: Implement the training loop
# ============================================================

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
mse_loss = nn.MSELoss(reduction='mean')

n_steps = 2000

for step in range(n_steps):
    optimizer.zero_grad()
    predictions = model(train_inputs_t)
    loss = mse_loss(predictions, train_targets_t)
    loss.backward()
    optimizer.step()

# ============================================================
# Step 5: Compute and report the test loss
# ============================================================

model.eval()
with torch.no_grad():
    test_predictions = model(test_inputs_t)
    test_loss = mse_loss(test_predictions, test_targets_t)

# ============================================================
# Step 6: Final output
# ============================================================

candidate_result = float(test_loss.item() * 1000.0)

print(f"Test MSE loss: {test_loss.item():.6f}")
print(f"Test loss * 10^3: {candidate_result:.6f}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))