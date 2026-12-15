import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json
import sys

def generate_data(n_traj, seed):
    rng = np.random.RandomState(seed)
    observations = []
    targets = []
    initial_conditions = []
    
    t_eval = np.linspace(0, 1, 30)
    
    for _ in range(n_traj):
        H0 = rng.uniform(0.2, 1.0)
        theta = rng.uniform(0, 2 * np.pi)
        q0 = np.sqrt(2 * H0) * np.cos(theta)
        p0 = np.sqrt(2 * H0) * np.sin(theta)
        initial_conditions.append((q0, p0))
        
        def true_ode(t, y):
            return [y[1], -y[0]]
        
        sol = solve_ivp(true_ode, [0, 1], [q0, p0], t_eval=t_eval,
                        method='RK45', rtol=1e-12, atol=1e-12)
        q_clean = sol.y[0]
        p_clean = sol.y[1]
        
        q_noisy = q_clean + rng.normal(0, 0.1, size=30)
        p_noisy = p_clean + rng.normal(0, 0.1, size=30)
        
        for i in range(30):
            observations.append([q_noisy[i], p_noisy[i]])
            targets.append([p_clean[i], -q_clean[i]])
    
    return np.array(observations), np.array(targets), initial_conditions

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

def train_model(obs_train, tgt_train, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = BaselineNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    X = torch.tensor(obs_train, dtype=torch.float32)
    Y = torch.tensor(tgt_train, dtype=torch.float32)
    
    model.train()
    for step in range(2000):
        optimizer.zero_grad()
        pred = model(X)
        loss = torch.mean((pred - Y) ** 2)
        loss.backward()
        optimizer.step()
    
    model.eval()
    return model

def compute_energy_mse(model, test_initial_conditions):
    energy_mses = []
    
    # Use 30 evaluation points matching the trajectory generation
    t_eval = np.linspace(0, 1, 30)
    
    for ic in test_initial_conditions:
        q0, p0 = ic
        
        def nn_dynamics(t, y):
            with torch.no_grad():
                inp = torch.tensor([[y[0], y[1]]], dtype=torch.float32)
                out = model(inp).numpy().flatten()
            return out
        
        def true_dynamics(t, y):
            return [y[1], -y[0]]
        
        sol_pred = solve_ivp(nn_dynamics, [0, 1], [q0, p0], t_eval=t_eval,
                             method='RK45', rtol=1e-9, atol=1e-9)
        sol_true = solve_ivp(true_dynamics, [0, 1], [q0, p0], t_eval=t_eval,
                             method='RK45', rtol=1e-9, atol=1e-9)
        
        if not sol_pred.success or not sol_true.success:
            continue
        
        E_pred = 0.5 * (sol_pred.y[0]**2 + sol_pred.y[1]**2)
        E_true = 0.5 * (sol_true.y[0]**2 + sol_true.y[1]**2)
        
        mse = np.mean((E_pred - E_true)**2)
        energy_mses.append(mse)
    
    if len(energy_mses) == 0:
        return float('nan')
    return np.mean(energy_mses)

def main():
    n_seeds = 5
    all_energy_mses = []
    
    for seed in range(n_seeds):
        print(f"Seed {seed+1}/{n_seeds}", flush=True)
        
        obs_train, tgt_train, _ = generate_data(25, seed)
        obs_test, tgt_test, test_ics = generate_data(25, seed + 100)
        
        model = train_model(obs_train, tgt_train, seed)
        
        energy_mse = compute_energy_mse(model, test_ics)
        all_energy_mses.append(energy_mse)
        print(f"  Energy MSE: {energy_mse:.6e}, x1e3: {energy_mse*1e3:.6f}", flush=True)
    
    mean_energy_mse = np.mean(all_energy_mses)
    candidate_result = float(mean_energy_mse * 1e3)
    
    print(f"Final candidate_result: {candidate_result}", flush=True)
    
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))

if __name__ == "__main__":
    main()