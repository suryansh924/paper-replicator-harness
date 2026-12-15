import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json

# ============================================================
# Step 1: Two-body Hamiltonian and analytic derivatives
# ============================================================
# State: (x1, y1, x2, y2, px1, py1, px2, py2)
# H = (|p1|^2 + |p2|^2) / (2*mu) + 1/|q1 - q2|, mu = 0.5
# With COM at origin and zero total momentum:
# q1 = -q2/1 (since m1=m2=1, COM=0 means q1+q2=0 => q1=-q2)
# p1 = -p2 (zero total momentum)
# But we keep the full 8D state for generality.

MU = 0.5

def hamiltonian(state):
    """Compute H for a single 8D state vector."""
    x1, y1, x2, y2, px1, py1, px2, py2 = state
    dx = x1 - x2
    dy = y1 - y2
    r = np.sqrt(dx**2 + dy**2)
    kinetic = (px1**2 + py1**2 + px2**2 + py2**2) / (2.0 * MU)
    potential = 1.0 / r
    return kinetic + potential

def hamiltonian_derivatives(state):
    """Compute dH/dq and dH/dp for a single 8D state vector.
    Returns (dq/dt, dp/dt) as 8D vector."""
    x1, y1, x2, y2, px1, py1, px2, py2 = state
    dx = x1 - x2
    dy = y1 - y2
    r2 = dx**2 + dy**2
    r = np.sqrt(r2)
    r3 = r2 * r
    
    # dq/dt = dH/dp = p / mu
    dq1x = px1 / MU
    dq1y = py1 / MU
    dq2x = px2 / MU
    dq2y = py2 / MU
    
    # dp/dt = -dH/dq
    # dV/dx1 = -dx/r^3, dV/dy1 = -dy/r^3
    # dV/dx2 = dx/r^3, dV/dy2 = dy/r^3
    dp1x = -(-dx / r3)  # -dH/dx1 = -dV/dx1 = dx/r^3... wait
    # H = T + V, V = 1/r where r = |q1 - q2|
    # dV/dx1 = d(1/r)/dx1 = -(x1-x2)/r^3 = -dx/r^3
    # dp1x/dt = -dH/dx1 = -dV/dx1 = dx/r^3
    dp1x = dx / r3
    dp1y = dy / r3
    dp2x = -dx / r3
    dp2y = -dy / r3
    
    return np.array([dq1x, dq1y, dq2x, dq2y, dp1x, dp1y, dp2x, dp2y])

def true_dynamics(t, state):
    """ODE right-hand side for the true two-body system."""
    return hamiltonian_derivatives(state)

# ============================================================
# Step 2: Trajectory generator
# ============================================================
np.random.seed(42)
torch.manual_seed(42)

N_INIT = 1000
N_TRAJ = 200
N_OBS = 50
T_SPAN = 5.0  # integration time for training data

# Generate initial conditions
initial_conditions = []
for i in range(N_INIT):
    r = np.random.uniform(0.5, 1.5)
    theta = np.random.uniform(0, 2 * np.pi)
    
    # COM at origin: q1 = -q2 (since m1=m2)
    # Place bodies symmetrically
    x1 = -r/2 * np.cos(theta)
    y1 = -r/2 * np.sin(theta)
    x2 = r/2 * np.cos(theta)
    y2 = r/2 * np.sin(theta)
    
    # Circular orbit velocity: for reduced mass system
    # v_circular = sqrt(g / r) for the relative coordinate
    # With mu=0.5, the relative velocity for circular orbit:
    # mu * v_rel^2 / r = 1/r^2 => v_rel = sqrt(1/(mu*r)) = sqrt(2/r)
    v_circ = np.sqrt(1.0 / (MU * r))
    
    # Velocity perpendicular to radius (tangential)
    # For circular orbit, each body moves with v_circ/2 in opposite tangential directions
    # Actually: relative velocity v_rel = v1 - v2, and for COM=0: v1 = -v2
    # So |v1| = |v2| = v_rel/2
    # v_rel for circular orbit: mu*v_rel^2/r = 1/r^2 => v_rel = sqrt(1/(mu*r))
    v_each = v_circ / 2.0  # each body's speed
    
    # Tangential direction (perpendicular to radial)
    tx = -np.sin(theta)
    ty = np.cos(theta)
    
    # Add noise: std = sqrt(0.05)
    noise_std = np.sqrt(0.05)
    
    px1 = v_each * tx + np.random.normal(0, noise_std)
    py1 = v_each * ty + np.random.normal(0, noise_std)
    px2 = -v_each * tx + np.random.normal(0, noise_std)
    py2 = -v_each * ty + np.random.normal(0, noise_std)
    
    # Enforce zero total momentum
    px_total = px1 + px2
    py_total = py1 + py2
    px1 -= px_total / 2
    px2 -= px_total / 2
    py1 -= py_total / 2
    py2 -= py_total / 2
    
    initial_conditions.append(np.array([x1, y1, x2, y2, px1, py1, px2, py2]))

# Integrate 200 trajectories
t_eval = np.linspace(0, T_SPAN, N_OBS)
trajectories = []
derivatives = []

for i in range(N_TRAJ):
    ic = initial_conditions[i]
    sol = solve_ivp(true_dynamics, [0, T_SPAN], ic, method='RK45',
                    t_eval=t_eval, rtol=1e-9, atol=1e-9)
    if sol.success:
        traj = sol.y.T  # shape (50, 8)
        trajectories.append(traj)
        # Compute analytic derivatives at each point
        derivs = np.array([hamiltonian_derivatives(traj[j]) for j in range(N_OBS)])
        derivatives.append(derivs)
    else:
        # Retry with slightly different IC
        ic2 = ic + np.random.normal(0, 0.01, 8)
        sol = solve_ivp(true_dynamics, [0, T_SPAN], ic2, method='RK45',
                        t_eval=t_eval, rtol=1e-9, atol=1e-9)
        if sol.success:
            traj = sol.y.T
            trajectories.append(traj)
            derivs = np.array([hamiltonian_derivatives(traj[j]) for j in range(N_OBS)])
            derivatives.append(derivs)

n_valid = len(trajectories)
print(f"Generated {n_valid} valid trajectories")

# Stack into arrays
X_all = np.concatenate(trajectories, axis=0)  # (n_valid*50, 8)
Y_all = np.concatenate(derivatives, axis=0)   # (n_valid*50, 8)

# 80/20 split by trajectory
n_train_traj = int(n_valid * 0.8)
n_test_traj = n_valid - n_train_traj

train_indices = np.arange(n_train_traj * N_OBS)
test_indices = np.arange(n_train_traj * N_OBS, n_valid * N_OBS)

X_train = X_all[train_indices]
Y_train = Y_all[train_indices]
X_test = X_all[test_indices]
Y_test = Y_all[test_indices]

# Store test trajectory initial conditions for energy metric
test_traj_ics = [trajectories[i][0] for i in range(n_train_traj, n_valid)]

print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

# ============================================================
# Step 3: Baseline neural network
# ============================================================
class BaselineNN(nn.Module):
    def __init__(self):
        super(BaselineNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 8)
        )
    
    def forward(self, x):
        return self.net(x)

# ============================================================
# Step 4: Train the baseline network
# ============================================================
model = BaselineNN()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

X_train_t = torch.tensor(X_train, dtype=torch.float32)
Y_train_t = torch.tensor(Y_train, dtype=torch.float32)

batch_size = 200
n_steps = 10000
n_samples = len(X_train)

model.train()
for step in range(n_steps):
    # Sample a batch
    idx = np.random.choice(n_samples, size=min(batch_size, n_samples), replace=False)
    x_batch = X_train_t[idx]
    y_batch = Y_train_t[idx]
    
    pred = model(x_batch)
    loss = criterion(pred, y_batch)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (step + 1) % 2000 == 0:
        print(f"Step {step+1}/{n_steps}, Loss: {loss.item():.6f}")

# ============================================================
# Step 5: Energy metric evaluation
# ============================================================
model.eval()

def model_dynamics(t, state):
    """ODE right-hand side using the trained neural network."""
    state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        pred = model(state_t).squeeze(0).numpy()
    return pred

def compute_energy_mse(ic, t_end=25.0):
    """Compute energy MSE between model and true trajectories from ic."""
    t_eval_metric = np.linspace(0, t_end, 500)
    
    # Integrate model dynamics
    try:
        sol_model = solve_ivp(model_dynamics, [0, t_end], ic, method='RK45',
                              t_eval=t_eval_metric, rtol=1e-9, atol=1e-9,
                              max_step=0.5)
    except Exception:
        return None
    
    if not sol_model.success or sol_model.y.shape[1] < 10:
        return None
    
    # Integrate true dynamics
    try:
        sol_true = solve_ivp(true_dynamics, [0, t_end], ic, method='RK45',
                             t_eval=t_eval_metric, rtol=1e-9, atol=1e-9)
    except Exception:
        return None
    
    if not sol_true.success:
        return None
    
    # Compute energies
    n_pts = min(sol_model.y.shape[1], sol_true.y.shape[1])
    energies_model = np.array([hamiltonian(sol_model.y[:, j]) for j in range(n_pts)])
    energies_true = np.array([hamiltonian(sol_true.y[:, j]) for j in range(n_pts)])
    
    # Check for non-finite values
    if not (np.all(np.isfinite(energies_model)) and np.all(np.isfinite(energies_true))):
        return None
    
    mse = np.mean((energies_model - energies_true)**2)
    return mse

# Evaluate over 12 seeds
n_seeds = 12
energy_mses = []

for seed in range(n_seeds):
    rng = np.random.RandomState(seed + 100)
    # Pick a random test trajectory initial condition
    idx = rng.randint(0, len(test_traj_ics))
    ic = test_traj_ics[idx]
    
    mse = compute_energy_mse(ic, t_end=25.0)
    if mse is not None and np.isfinite(mse):
        energy_mses.append(mse)
        print(f"Seed {seed}: Energy MSE = {mse:.6e}, x1e6 = {mse*1e6:.1f}")
    else:
        print(f"Seed {seed}: Failed or non-finite")

if len(energy_mses) == 0:
    print("CANNOT_REPRODUCE: No valid energy MSE computations")
else:
    mean_energy_mse = np.mean(energy_mses)
    result = mean_energy_mse * 1e6
    print(f"\nMean energy MSE: {mean_energy_mse:.6e}")
    print(f"Result (x1e6): {result:.1f}")
    
    # ============================================================
    # Step 6: Write output
    # ============================================================
    candidate_result = float(result)
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
    print(f"Written candidate_result = {candidate_result}")