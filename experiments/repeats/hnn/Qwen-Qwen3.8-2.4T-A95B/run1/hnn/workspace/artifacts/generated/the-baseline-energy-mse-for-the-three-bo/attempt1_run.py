import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json

# ============================================================
# Step 1: Three-body Hamiltonian and analytic derivatives
# ============================================================

def three_body_derivs(state):
    """Compute time derivatives for three-body problem.
    state: (12,) array [q1x,q1y,q2x,q2y,q3x,q3y,p1x,p1y,p2x,p2y,p3x,p3y]
    Returns: (12,) array [dq/dt, dp/dt]
    """
    q = state[:6].reshape(3, 2)
    p = state[6:].reshape(3, 2)
    
    # dq/dt = p/m = p (since m=1)
    dqdt = p.copy()
    
    # dp/dt = -dV/dq (gravitational forces)
    dpdt = np.zeros((3, 2))
    for i in range(3):
        for j in range(3):
            if i != j:
                r_ij = q[i] - q[j]
                dist = np.sqrt(np.sum(r_ij**2))
                # Force on i due to j: -g*m_i*m_j * (q_i - q_j) / |q_i - q_j|^3
                dpdt[i] -= r_ij / (dist**3)
    
    return np.concatenate([dqdt.flatten(), dpdt.flatten()])

def three_body_energy(state):
    """Compute total Hamiltonian energy for three-body problem."""
    q = state[:6].reshape(3, 2)
    p = state[6:].reshape(3, 2)
    
    # Kinetic energy: sum |p_i|^2 / (2*m_i), m_i=1
    KE = 0.5 * np.sum(p**2)
    
    # Potential energy: -sum_{i<j} g*m_i*m_j / |q_i - q_j|, g=1, m=1
    PE = 0.0
    for i in range(3):
        for j in range(i+1, 3):
            r_ij = q[i] - q[j]
            dist = np.sqrt(np.sum(r_ij**2))
            PE -= 1.0 / dist
    
    return KE + PE

# ============================================================
# Step 2: Generate three-body dataset
# ============================================================

np.random.seed(42)
torch.manual_seed(42)

N_TRAJ = 1000
N_OBS = 50
T_SPAN = 50.0
dt = T_SPAN / (N_OBS - 1)

def rk4_step(state, dt):
    """Single RK4 step."""
    k1 = three_body_derivs(state)
    k2 = three_body_derivs(state + 0.5*dt*k1)
    k3 = three_body_derivs(state + 0.5*dt*k2)
    k4 = three_body_derivs(state + dt*k3)
    return state + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

def generate_trajectory():
    """Generate one three-body trajectory with quasi-stable initial conditions."""
    # Three bodies in roughly equilateral configuration
    # Radius for circular-like orbit
    R = np.random.uniform(0.5, 1.5)
    
    # Equilateral triangle positions
    angles = np.array([0, 2*np.pi/3, 4*np.pi/3]) + np.random.uniform(0, 2*np.pi)
    q = np.zeros((3, 2))
    for i in range(3):
        q[i, 0] = R * np.cos(angles[i])
        q[i, 1] = R * np.sin(angles[i])
    
    # Velocities for circular orbit: v = sqrt(G*M_enclosed / r) perpendicular to radius
    # For equilateral config with m=1, g=1: each body feels force from other two
    # Net force magnitude toward center: 2 * (1/R^2) * cos(30°) = sqrt(3)/R^2
    # For circular orbit: v^2/R = sqrt(3)/R^2 => v = sqrt(sqrt(3)/R)
    v_circ = np.sqrt(np.sqrt(3.0) / R)
    
    p = np.zeros((3, 2))
    for i in range(3):
        # Perpendicular to radius (tangential)
        p[i, 0] = -v_circ * np.sin(angles[i])
        p[i, 1] = v_circ * np.cos(angles[i])
    
    # Add Gaussian noise to velocities (sigma^2 = 0.05, so sigma = sqrt(0.05))
    sigma = np.sqrt(0.05)
    p += np.random.normal(0, sigma, size=(3, 2))
    
    # Ensure zero center of mass and zero total momentum
    q -= np.mean(q, axis=0, keepdims=True)
    p -= np.mean(p, axis=0, keepdims=True)
    
    state = np.concatenate([q.flatten(), p.flatten()])
    
    # Integrate using RK4
    trajectory = np.zeros((N_OBS, 12))
    trajectory[0] = state
    for t in range(1, N_OBS):
        trajectory[t] = rk4_step(trajectory[t-1], dt)
    
    return trajectory

# Generate all trajectories
print("Generating trajectories...")
all_trajectories = []
valid_count = 0
while valid_count < N_TRAJ:
    traj = generate_trajectory()
    # Check for numerical issues (close encounters causing blowup)
    if np.all(np.isfinite(traj)) and np.max(np.abs(traj)) < 1e6:
        all_trajectories.append(traj)
        valid_count += 1
    if valid_count % 100 == 0:
        print(f"  Generated {valid_count}/{N_TRAJ} trajectories")

all_trajectories = np.array(all_trajectories)  # (1000, 50, 12)

# Compute derivatives for all states (training targets)
all_derivs = np.zeros_like(all_trajectories)
for i in range(N_TRAJ):
    for t in range(N_OBS):
        all_derivs[i, t] = three_body_derivs(all_trajectories[i, t])

# Train/test split: 800 train, 200 test
train_trajs = all_trajectories[:800]
train_derivs = all_derivs[:800]
test_trajs = all_trajectories[800:]
test_derivs = all_derivs[800:]

# Flatten for training
X_train = train_trajs.reshape(-1, 12)  # (40000, 12)
Y_train = train_derivs.reshape(-1, 12)  # (40000, 12)

print(f"Training data shape: {X_train.shape}")

# ============================================================
# Step 3: Build baseline neural network
# ============================================================

class BaselineNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 12)
        )
        # Xavier/Glorot initialization
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        return self.net(x)

model = BaselineNet()

# ============================================================
# Step 4: Train the baseline model
# ============================================================

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

X_train_t = torch.tensor(X_train, dtype=torch.float32)
Y_train_t = torch.tensor(Y_train, dtype=torch.float32)

batch_size = 200
n_steps = 10000
n_samples = X_train_t.shape[0]

print("Training baseline model...")
model.train()
for step in range(n_steps):
    # Random batch
    idx = torch.randint(0, n_samples, (batch_size,))
    x_batch = X_train_t[idx]
    y_batch = Y_train_t[idx]
    
    pred = model(x_batch)
    loss = criterion(pred, y_batch)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (step + 1) % 2000 == 0:
        print(f"  Step {step+1}/{n_steps}, Loss: {loss.item():.6f}")

# ============================================================
# Step 5: Evaluate energy MSE on test set
# ============================================================

print("Evaluating energy MSE...")
model.eval()

def model_derivs(state_np):
    """Get model-predicted derivatives for a numpy state vector."""
    with torch.no_grad():
        state_t = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0)
        deriv_t = model(state_t)
    return deriv_t.squeeze(0).numpy()

t_eval = np.linspace(0, T_SPAN, N_OBS)
energy_mses = []

for traj_idx in range(len(test_trajs)):
    init_state = test_trajs[traj_idx, 0]
    true_traj = test_trajs[traj_idx]
    
    # Integrate model-predicted dynamics
    try:
        sol = solve_ivp(model_derivs, [0, T_SPAN], init_state, 
                       method='RK45', t_eval=t_eval, rtol=1e-9, atol=1e-9)
        
        if sol.success and np.all(np.isfinite(sol.y)):
            pred_traj = sol.y.T  # (50, 12)
            
            # Compute energies
            pred_energies = np.array([three_body_energy(pred_traj[t]) for t in range(N_OBS)])
            true_energies = np.array([three_body_energy(true_traj[t]) for t in range(N_OBS)])
            
            # MSE
            mse = np.mean((pred_energies - true_energies)**2)
            if np.isfinite(mse):
                energy_mses.append(mse)
    except Exception:
        pass
    
    if (traj_idx + 1) % 50 == 0:
        print(f"  Evaluated {traj_idx+1}/{len(test_trajs)} test trajectories")

avg_energy_mse = np.mean(energy_mses)
print(f"Average energy MSE (raw): {avg_energy_mse}")
print(f"Number of valid test trajectories: {len(energy_mses)}")

# ============================================================
# Step 6: Compute and write candidate_result
# ============================================================

candidate_result = float(avg_energy_mse * 100.0)
print(f"candidate_result (×10²): {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))