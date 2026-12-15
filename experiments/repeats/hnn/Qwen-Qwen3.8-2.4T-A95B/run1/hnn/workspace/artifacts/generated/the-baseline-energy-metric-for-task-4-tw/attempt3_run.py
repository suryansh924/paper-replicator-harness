import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json

# ============================================================
# Step 1: Two-body Hamiltonian and analytic derivatives
# ============================================================
MU = 0.5

def hamiltonian(state):
    x1, y1, x2, y2, px1, py1, px2, py2 = state
    dx = x1 - x2
    dy = y1 - y2
    r = np.sqrt(dx**2 + dy**2)
    kinetic = (px1**2 + py1**2 + px2**2 + py2**2) / (2.0 * MU)
    potential = 1.0 / r
    return kinetic + potential

def hamiltonian_derivatives(state):
    x1, y1, x2, y2, px1, py1, px2, py2 = state
    dx = x1 - x2
    dy = y1 - y2
    r2 = dx**2 + dy**2
    r = np.sqrt(r2)
    r3 = r2 * r
    dq1x = px1 / MU
    dq1y = py1 / MU
    dq2x = px2 / MU
    dq2y = py2 / MU
    dp1x = dx / r3
    dp1y = dy / r3
    dp2x = -dx / r3
    dp2y = -dy / r3
    return np.array([dq1x, dq1y, dq2x, dq2y, dp1x, dp1y, dp2x, dp2y])

def true_dynamics(t, state):
    return hamiltonian_derivatives(state)

# ============================================================
# Step 2: Trajectory generator
# ============================================================
np.random.seed(42)
torch.manual_seed(42)

N_INIT = 1000
N_TRAJ = 200
N_OBS = 50
T_SPAN = 5.0

initial_conditions = []
for i in range(N_INIT):
    r = np.random.uniform(0.5, 1.5)
    theta = np.random.uniform(0, 2 * np.pi)
    x1 = -r/2 * np.cos(theta)
    y1 = -r/2 * np.sin(theta)
    x2 = r/2 * np.cos(theta)
    y2 = r/2 * np.sin(theta)
    v_circ = np.sqrt(1.0 / (MU * r))
    v_each = v_circ / 2.0
    tx = -np.sin(theta)
    ty = np.cos(theta)
    noise_std = np.sqrt(0.05)
    px1 = v_each * tx + np.random.normal(0, noise_std)
    py1 = v_each * ty + np.random.normal(0, noise_std)
    px2 = -v_each * tx + np.random.normal(0, noise_std)
    py2 = -v_each * ty + np.random.normal(0, noise_std)
    px_total = px1 + px2
    py_total = py1 + py2
    px1 -= px_total / 2
    px2 -= px_total / 2
    py1 -= py_total / 2
    py2 -= py_total / 2
    initial_conditions.append(np.array([x1, y1, x2, y2, px1, py1, px2, py2]))

t_eval = np.linspace(0, T_SPAN, N_OBS)
trajectories = []
derivatives = []

for i in range(N_TRAJ):
    ic = initial_conditions[i]
    sol = solve_ivp(true_dynamics, [0, T_SPAN], ic, method='RK45',
                    t_eval=t_eval, rtol=1e-9, atol=1e-9)
    if sol.success:
        traj = sol.y.T
        trajectories.append(traj)
        derivs = np.array([hamiltonian_derivatives(traj[j]) for j in range(N_OBS)])
        derivatives.append(derivs)
    else:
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

X_all = np.concatenate(trajectories, axis=0)
Y_all = np.concatenate(derivatives, axis=0)

n_train_traj = int(n_valid * 0.8)
n_test_traj = n_valid - n_train_traj

train_indices = np.arange(n_train_traj * N_OBS)
test_indices = np.arange(n_train_traj * N_OBS, n_valid * N_OBS)

X_train = X_all[train_indices]
Y_train = Y_all[train_indices]
X_test = X_all[test_indices]
Y_test = Y_all[test_indices]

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
    state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        pred = model(state_t).squeeze(0).numpy()
    return pred

def compute_energy_mse(ic, t_end=25.0):
    t_eval_metric = np.linspace(0, t_end, 500)
    try:
        sol_model = solve_ivp(model_dynamics, [0, t_end], ic, method='RK45',
                              t_eval=t_eval_metric, rtol=1e-9, atol=1e-9,
                              max_step=0.5)
    except Exception:
        return None
    if not sol_model.success or sol_model.y.shape[1] < 10:
        return None
    try:
        sol_true = solve_ivp(true_dynamics, [0, t_end], ic, method='RK45',
                             t_eval=t_eval_metric, rtol=1e-9, atol=1e-9)
    except Exception:
        return None
    if not sol_true.success:
        return None
    n_pts = min(sol_model.y.shape[1], sol_true.y.shape[1])
    energies_model = np.array([hamiltonian(sol_model.y[:, j]) for j in range(n_pts)])
    energies_true = np.array([hamiltonian(sol_true.y[:, j]) for j in range(n_pts)])
    if not (np.all(np.isfinite(energies_model)) and np.all(np.isfinite(energies_true))):
        return None
    mse = np.mean((energies_model - energies_true)**2)
    return mse

n_seeds = 12
energy_mses = []

for seed in range(n_seeds):
    rng = np.random.RandomState(seed + 100)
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