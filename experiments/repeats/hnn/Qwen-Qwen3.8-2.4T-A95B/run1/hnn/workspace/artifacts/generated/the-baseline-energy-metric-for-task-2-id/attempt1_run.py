import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import json

# Step 1: Implement the pendulum Hamiltonian and its derivatives
def hamiltonian(q, p):
    return 6.0 * (1.0 - np.cos(q)) + 0.5 * p**2

def hamiltonian_torch(q, p):
    return 6.0 * (1.0 - torch.cos(q)) + 0.5 * p**2

def dynamics(q, p):
    dqdt = p
    dpdt = -6.0 * np.sin(q)
    return dqdt, dpdt

def rhs(t, y):
    q, p = y
    return [p, -6.0 * np.sin(q)]

# Step 2: Implement trajectory generation
def sample_initial_conditions(n_trajs, rng):
    """Sample initial conditions with energy uniform in [1.3, 2.3]."""
    conditions = []
    while len(conditions) < n_trajs:
        E = rng.uniform(1.3, 2.3)
        # For energy E: 6(1-cos q) + p^2/2 = E
        # Max potential energy is 12 (at q=pi), but E in [1.3,2.3] < 12
        # So q range: 6(1-cos q) <= E => cos q >= 1 - E/6
        cos_q_min = 1.0 - E / 6.0
        # q in [-arccos(cos_q_min), arccos(cos_q_min)]
        q_max = np.arccos(cos_q_min)
        q = rng.uniform(-q_max, q_max)
        # p^2/2 = E - 6(1-cos q)
        p_sq = 2.0 * (E - 6.0 * (1.0 - np.cos(q)))
        if p_sq < 0:
            continue
        p = rng.choice([-1, 1]) * np.sqrt(p_sq)
        conditions.append((q, p))
    return conditions

def generate_trajectories(initial_conditions, t_span, n_obs):
    """Generate trajectories using solve_ivp with RK45."""
    t_eval = np.linspace(t_span[0], t_span[1], n_obs)
    trajectories = []
    for q0, p0 in initial_conditions:
        sol = solve_ivp(rhs, t_span, [q0, p0], method='RK45',
                       t_eval=t_eval, rtol=1e-9, atol=1e-9)
        trajectories.append(sol.y.T)  # shape (n_obs, 2)
    return trajectories, t_eval

# Step 4: Build the baseline neural network
class BaselineNet(nn.Module):
    def __init__(self):
        super(BaselineNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 2)
        )
    def forward(self, x):
        return self.net(x)

def run_single_seed(seed):
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Time span: t in [0, 10] with 30 observations
    t_span = (0.0, 10.0)
    n_obs = 30
    n_train = 25
    n_test = 25

    # Step 2: Generate trajectories
    train_ics = sample_initial_conditions(n_train, rng)
    test_ics = sample_initial_conditions(n_test, rng)

    train_trajs, t_eval = generate_trajectories(train_ics, t_span, n_obs)
    test_trajs, _ = generate_trajectories(test_ics, t_span, n_obs)

    # Step 3: Add noise and compute targets
    sigma = 0.1
    train_data = []
    train_targets = []
    for traj in train_trajs:
        noisy = traj + rng.normal(0, sigma, traj.shape)
        q_noisy = noisy[:, 0]
        p_noisy = noisy[:, 1]
        dqdt = p_noisy
        dpdt = -6.0 * np.sin(q_noisy)
        train_data.append(noisy)
        train_targets.append(np.stack([dqdt, dpdt], axis=1))

    test_data = []
    test_targets = []
    for traj in test_trajs:
        noisy = traj + rng.normal(0, sigma, traj.shape)
        q_noisy = noisy[:, 0]
        p_noisy = noisy[:, 1]
        dqdt = p_noisy
        dpdt = -6.0 * np.sin(q_noisy)
        test_data.append(noisy)
        test_targets.append(np.stack([dqdt, dpdt], axis=1))

    # Concatenate all training data
    X_train = np.concatenate(train_data, axis=0)  # (750, 2)
    Y_train = np.concatenate(train_targets, axis=0)  # (750, 2)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    Y_train_t = torch.tensor(Y_train, dtype=torch.float32)

    # Step 4: Build network
    model = BaselineNet()

    # Step 5: Train the baseline model
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    model.train()
    for step in range(2000):
        optimizer.zero_grad()
        pred = model(X_train_t)
        loss = loss_fn(pred, Y_train_t)
        loss.backward()
        optimizer.step()

    # Step 6: Integrate the trained baseline model's dynamics
    model.eval()

    # Select a random test point (first observation of a random test trajectory)
    test_idx = rng.randint(0, n_test)
    # Use the noisy test data point
    q0_test = test_data[test_idx][0, 0]
    p0_test = test_data[test_idx][0, 1]

    # Define the neural network dynamics for integration
    def nn_rhs(t, y):
        with torch.no_grad():
            inp = torch.tensor([[y[0], y[1]]], dtype=torch.float32)
            out = model(inp).numpy().flatten()
        return out

    # Integration time span same as test trajectories
    t_eval_energy = np.linspace(t_span[0], t_span[1], n_obs)

    # Integrate baseline model
    sol_pred = solve_ivp(nn_rhs, t_span, [q0_test, p0_test], method='RK45',
                        t_eval=t_eval_energy, rtol=1e-9, atol=1e-9)

    # Integrate ground truth
    sol_true = solve_ivp(rhs, t_span, [q0_test, p0_test], method='RK45',
                        t_eval=t_eval_energy, rtol=1e-9, atol=1e-9)

    # Step 7: Compute the energy MSE metric
    q_true = sol_true.y[0]
    p_true = sol_true.y[1]
    q_pred = sol_pred.y[0]
    p_pred = sol_pred.y[1]

    E_true = 6.0 * (1.0 - np.cos(q_true)) + 0.5 * p_true**2
    E_pred = 6.0 * (1.0 - np.cos(q_pred)) + 0.5 * p_pred**2

    mse_energy = np.mean((E_true - E_pred)**2)

    return mse_energy

# Step 8: Average over multiple random seeds and scale
n_seeds = 10
energy_metrics = []
for seed in range(n_seeds):
    print(f"Running seed {seed}...")
    mse = run_single_seed(seed)
    energy_metrics.append(mse)
    print(f"  Energy MSE: {mse:.6e}, x10^3: {mse*1e3:.6f}")

mean_energy_metric = np.mean(energy_metrics)
candidate_result = float(mean_energy_metric * 1e3)
print(f"\nFinal candidate_result (mean energy MSE x 10^3): {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))