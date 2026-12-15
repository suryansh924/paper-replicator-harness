import json
import numpy as np
import scipy.integrate
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# --- Step 1: Data Generation Module ---
# Two-body problem simulation using scipy.integrate.solve_ivp
# Masses: m1 = m2 = 1, g = 1, reduced mass mu = m1*m2/(m1+m2) = 0.5
# Coordinates: q1, q2 (each 2D, so 4 coords total -> 8D state vector [q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y])

def two_body_ode(t, state):
    q1 = state[0:2]
    q2 = state[2:4]
    p1 = state[4:6]
    p2 = state[6:8]
    
    m1 = 1.0
    m2 = 1.0
    mu = 0.5
    g = 1.0
    
    q_diff = q1 - q2
    dist = np.linalg.norm(q_diff)
    
    # Hamilton's equations for the given Hamiltonian:
    # H = |p_CM|^2 / (m1+m2) + (|p1|^2 + |p2|^2)/(2*mu) + g*m1*m2 / |q1 - q2|
    # Note: p_CM = p1 + p2, so d H / d p1 = p_CM / (m1+m2) + p1 / mu
    p_cm = p1 + p2
    
    dq1_dt = p_cm / (m1 + m2) + p1 / mu
    dq2_dt = p_cm / (m1 + m2) + p2 / mu
    
    # dp/dt = - d H / d q
    # d/dq1 (g m1 m2 / |q1 - q2|) = - g m1 m2 (q1 - q2) / |q1 - q2|^3
    force = - g * m1 * m2 * q_diff / (dist**3 + 1e-8)
    
    dp1_dt = -force
    dp2_dt = force
    
    return np.concatenate([dq1_dt, dq2_dt, dp1_dt, dp2_dt])

# Generate 1000 trajectories
num_trajectories = 1000
obs_per_trajectory = 50
t_span = (0, 5.0)
t_eval = np.linspace(t_span[0], t_span[1], obs_per_trajectory)

all_states = []

for i in range(num_trajectories):
    # Initial radius r in [0.5, 1.5]
    r = np.random.uniform(0.5, 1.5)
    # Position q1, q2 centered at origin, distance r
    theta = np.random.uniform(0, 2 * np.pi)
    q1 = np.array([0.5 * r * np.cos(theta), 0.5 * r * np.sin(theta)])
    q2 = np.array([-0.5 * r * np.cos(theta), -0.5 * r * np.sin(theta)])
    
    # Circular velocity v = sqrt(g * m / r) etc. For reduced mass setup:
    # Here let's set velocities corresponding to near-circular orbits with perturbation
    # Orbital speed for two body: v_rel = sqrt(g * (m1+m2) / r) = sqrt(2/r)
    v_mag = np.sqrt(2.0 / r)
    # Tangent vector
    v_dir = np.array([-np.sin(theta), np.cos(theta)])
    v_rel = v_mag * v_dir
    
    mu = 0.5
    # p1 = mu * v1, p2 = mu * v2. Let's set p_cm = 0 => p1 = -p2 = mu * v_rel
    p1 = mu * v_rel
    p2 = -mu * v_rel
    
    # Perturb velocities with Gaussian noise scaled by sigma^2 = 0.05 (so std = sqrt(0.05))
    noise_std = np.sqrt(0.05)
    p1 += np.random.normal(0, noise_std, size=2)
    p2 += np.random.normal(0, noise_std, size=2)
    
    # Ensure center of mass momentum is zero
    p_cm = p1 + p2
    p1 -= 0.5 * p_cm
    p2 -= 0.5 * p_cm
    
    y0 = np.concatenate([q1, q2, p1, p2])
    
    sol = scipy.integrate.solve_ivp(two_body_ode, t_span, y0, t_eval=t_eval, method='RK45')
    if sol.success and sol.y.shape[1] == obs_per_trajectory:
        all_states.append(sol.y.T) # shape (50, 8)

all_states = np.array(all_states) # (num_valid_traj, 50, 8)
# If some failed, take up to 1000
num_valid = all_states.shape[0]
if num_valid < 1000:
    # Pad or just use what we have
    pass

# Flatten trajectories into individual observations or keep trajectory-level split
# 80/20 train/test split over trajectories
train_size = int(0.8 * num_valid)
train_trajectories = all_states[:train_size] # (800, 50, 8)

# Flatten training data to individual state points (or batch them)
# Each observation is a state vector of size 8
train_data = train_trajectories.reshape(-1, 8) # (40000, 8)

# --- Step 2: HNN Architecture Module ---
class HNN(nn.Module):
    def __init__(self, state_dim=8):
        super(HNN, self).__init__()
        self.fc1 = nn.Linear(state_dim, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 200)
        self.fc4 = nn.Linear(200, 1)
        self.act = nn.Tanh()
        
    def forward(self, x):
        out = self.act(self.fc1(x))
        out = self.act(self.fc2(out))
        out = self.act(self.fc3(out))
        out = self.fc4(out)
        return out

model = HNN(state_dim=8)

# --- Step 3: Gradient Loss Module ---
def hnn_loss(model, states):
    # states: tensor of shape (batch_size, 8), where first 4 are q, last 4 are p
    states = states.requires_grad_(True)
    H = model(states) # (batch_size, 1)
    
    # Compute gradients dH / dstate
    grads = torch.autograd.grad(
        outputs=H,
        inputs=states,
        grad_outputs=torch.ones_like(H),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0] # (batch_size, 8)
    
    dq = grads[:, 0:4]
    dp = grads[:, 4:8]
    
    # Hamilton's equations: dq/dt = dH/dp, dp/dt = -dH/dq
    # So dH/dp - dq/dt = 0 and dH/dq + dp/dt = 0
    # Here true time derivatives (dq/dt, dp/dt) can be computed analytically from the true equations of motion at the state
    
    # Compute true time derivatives for the batch
    states_np = states.detach().cpu().numpy()
    true_derivs = np.array([two_body_ode(0, s) for s in states_np])
    true_dq = torch.tensor(true_derivs[:, 0:4], dtype=torch.float32)
    true_dp = torch.tensor(true_derivs[:, 4:8], dtype=torch.float32)
    
    # Equation 3: L_HNN = || dH/dp - dq/dt ||^2 + || dH/dq + dp/dt ||^2
    # Note: dq is dH/dp, dp is dH/dq in standard notation if input is [q, p].
    # Let's verify input split: states[:, 0:4] is q, states[:, 4:8] is p.
    # grads[:, 0:4] is dH/dq, grads[:, 4:8] is dH/dp.
    # Hamilton's eq: dq/dt = dH/dp, dp/dt = -dH/dq => dH/dp - dq/dt = 0 and dH/dq + dp/dt = 0.
    # Thus:
    term1 = dp - true_dq  # dH/dp - dq/dt
    term2 = dq + true_dp  # dH/dq + dp/dt
    
    loss = torch.sum(term1**2) + torch.sum(term2**2)
    loss = loss / states.shape[0]
    return loss

# --- Step 4: Training Loop ---
optimizer = optim.Adam(model.parameters(), lr=1e-3)
batch_size = 200
total_steps = 10000

train_tensor = torch.tensor(train_data, dtype=torch.float32)
num_samples = train_tensor.shape[0]

model.train()
for step in range(total_steps):
    indices = np.random.choice(num_samples, batch_size, replace=False)
    batch_states = train_tensor[indices]
    
    optimizer.zero_grad()
    loss = hnn_loss(model, batch_states)
    loss.backward()
    optimizer.step()

# --- Step 5: Evaluation & Metric Extraction ---
model.eval()
with torch.no_grad():
    # Evaluate over the entire training dataset (or a large batch to avoid memory issues)
    # compute final train loss
    total_loss = 0.0
    eval_batch_size = 500
    for i in range(0, num_samples, eval_batch_size):
        b = train_tensor[i:i+eval_batch_size]
        l = hnn_loss(model, b)
        total_loss += l.item() * b.shape[0]
    final_train_loss = total_loss / num_samples

candidate_result = float(final_train_loss * (10**9))

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))