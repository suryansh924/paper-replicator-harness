import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json

# Step 1: Implement the pendulum ODE and data generator
m, l, g = 1.0, 1.0, 3.0

def hamiltonian(q, p):
    return 2*m*g*l*(1 - np.cos(q)) + (l**2 * p**2)/(2*m)

def pendulum_ode(t, y):
    q, p = y
    dqdt = l**2 * p / m  # = p
    dpdt = -2*m*g*l*np.sin(q)  # = -6 sin q
    return [dqdt, dpdt]

def sample_initial_conditions(energy, rng):
    # H(q,p) = 6(1-cos q) + p^2/2
    # For given energy E: p^2/2 = E - 6(1-cos q)
    # Need E - 6(1-cos q) >= 0 => cos q >= 1 - E/6
    cos_min = 1 - energy / 6.0
    q_max = np.arccos(cos_min)
    q0 = rng.uniform(-q_max, q_max)
    p_sq = 2 * (energy - 6*(1 - np.cos(q0)))
    p0 = np.sqrt(max(p_sq, 0)) * rng.choice([-1, 1])
    return q0, p0

def generate_data(n_traj, n_obs, rng, sigma=0.1, t_span=10.0):
    qs, ps, dqdts, dpdts = [], [], [], []
    for _ in range(n_traj):
        energy = rng.uniform(1.3, 2.3)
        q0, p0 = sample_initial_conditions(energy, rng)
        t_eval = np.linspace(0, t_span, n_obs)
        sol = solve_ivp(pendulum_ode, [0, t_span], [q0, p0],
                        method='RK45', t_eval=t_eval, rtol=1e-9, atol=1e-9)
        q_traj = sol.y[0].copy()
        p_traj = sol.y[1].copy()
        # Compute analytic derivatives BEFORE adding noise
        dqdt_traj = p_traj.copy()  # dq/dt = p
        dpdt_traj = -6 * np.sin(q_traj)  # dp/dt = -6 sin q
        # Add noise to all four quantities independently
        q_traj += rng.normal(0, sigma, n_obs)
        p_traj += rng.normal(0, sigma, n_obs)
        dqdt_traj += rng.normal(0, sigma, n_obs)
        dpdt_traj += rng.normal(0, sigma, n_obs)
        qs.append(q_traj)
        ps.append(p_traj)
        dqdts.append(dqdt_traj)
        dpdts.append(dpdt_traj)
    qs = np.concatenate(qs)
    ps = np.concatenate(ps)
    dqdts = np.concatenate(dqdts)
    dpdts = np.concatenate(dpdts)
    return qs, ps, dqdts, dpdts

# Step 2: Implement the HNN model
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
    def forward(self, q, p):
        x = torch.stack([q, p], dim=-1)
        return self.net(x).squeeze(-1)

# Step 3: Implement the HNN loss function
def hnn_loss(model, q, p, dqdt, dpdt, weight_decay=0.0):
    q = q.clone().requires_grad_(True)
    p = p.clone().requires_grad_(True)
    H = model(q, p)
    dH_dq = torch.autograd.grad(H.sum(), q, create_graph=True)[0]
    dH_dp = torch.autograd.grad(H.sum(), p, create_graph=True)[0]
    loss = torch.mean((dH_dp - dqdt)**2 + (dH_dq + dpdt)**2)
    if weight_decay > 0:
        l2_reg = 0.0
        for param in model.parameters():
            l2_reg = l2_reg + torch.sum(param**2)
        loss = loss + weight_decay * l2_reg
    return loss

# Step 4 & 5: Training loop and test evaluation
def run_experiment(seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    
    # Generate data
    train_q, train_p, train_dqdt, train_dpdt = generate_data(25, 30, rng)
    test_q, test_p, test_dqdt, test_dpdt = generate_data(25, 30, rng)
    
    # Convert to tensors
    train_q_t = torch.tensor(train_q, dtype=torch.float32)
    train_p_t = torch.tensor(train_p, dtype=torch.float32)
    train_dqdt_t = torch.tensor(train_dqdt, dtype=torch.float32)
    train_dpdt_t = torch.tensor(train_dpdt, dtype=torch.float32)
    
    test_q_t = torch.tensor(test_q, dtype=torch.float32)
    test_p_t = torch.tensor(test_p, dtype=torch.float32)
    test_dqdt_t = torch.tensor(test_dqdt, dtype=torch.float32)
    test_dpdt_t = torch.tensor(test_dpdt, dtype=torch.float32)
    
    # Build model
    model = HNN()
    # Use Adam with lr=1e-3 and weight_decay=1e-4 (L2 regularization)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    # Training: 2000 steps, full batch
    model.train()
    for step in range(2000):
        optimizer.zero_grad()
        loss = hnn_loss(model, train_q_t, train_p_t, train_dqdt_t, train_dpdt_t, weight_decay=0.0)
        loss.backward()
        optimizer.step()
    
    # Test evaluation (no weight decay)
    model.eval()
    with torch.no_grad():
        pass
    test_loss = hnn_loss(model, test_q_t, test_p_t, test_dqdt_t, test_dpdt_t, weight_decay=0.0)
    return test_loss.item()

# Step 6: Run over multiple seeds and compute mean
n_seeds = 5
results = []
for seed in range(n_seeds):
    print(f"Running seed {seed}...")
    loss_val = run_experiment(seed)
    results.append(loss_val * 1e3)
    print(f"  Test loss x 1e3 = {loss_val * 1e3:.6f}")

candidate_result = float(np.mean(results))
print(f"\nMean test loss x 1e3 over {n_seeds} seeds: {candidate_result:.6f}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))