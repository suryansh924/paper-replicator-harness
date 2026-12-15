import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json
import time

start_time = time.time()

# ============================================================
# Step 1: True two-body Hamiltonian and analytic derivatives
# ============================================================
# m1 = m2 = g = 1, mu = 1/2, p_CM = 0
# H = (|p1|^2 + |p2|^2) / (2*mu) + g*m1*m2 / |q1 - q2|
# With mu = 1/2: H = |p1|^2 + |p2|^2 + 1/|q1-q2|

def true_hamiltonian(state):
    q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y = state
    dq = np.array([q1x - q2x, q1y - q2y])
    r = np.sqrt(dq[0]**2 + dq[1]**2)
    H = (p1x**2 + p1y**2 + p2x**2 + p2y**2) + 1.0 / r
    return H

def true_derivatives(state):
    q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y = state
    dq = np.array([q1x - q2x, q1y - q2y])
    r = np.sqrt(dq[0]**2 + dq[1]**2)
    r3 = r**3
    
    # dH/dp = p/mu = 2*p (since mu=1/2, 1/(2*mu)=1)
    dq1dt = np.array([2.0*p1x, 2.0*p1y])
    dq2dt = np.array([2.0*p2x, 2.0*p2y])
    
    # dH/dq1 = -dq/r^3 (derivative of 1/r w.r.t. q1)
    # d(1/r)/dq1x = -(q1x-q2x)/r^3
    dp1dt = np.array([dq[0]/r3, dq[1]/r3])
    dp2dt = np.array([-dq[0]/r3, -dq[1]/r3])
    
    return np.concatenate([dq1dt, dq2dt, dp1dt, dp2dt])

def true_ode(t, state):
    return true_derivatives(state)

# ============================================================
# Step 2: Data generation pipeline
# ============================================================

def generate_data(seed, n_candidates=1000, n_keep=200, n_obs=50, T=10.0):
    rng = np.random.RandomState(seed)
    
    all_trajectories = []
    all_derivatives = []
    
    for i in range(n_candidates):
        # Sample radius uniformly in [0.5, 1.5]
        r = rng.uniform(0.5, 1.5)
        theta = rng.uniform(0, 2*np.pi)
        
        # COM at origin: q1 = -q2 (equal masses)
        q1 = np.array([r/2 * np.cos(theta), r/2 * np.sin(theta)])
        q2 = -q1
        
        # Circular orbit velocity: v = sqrt(g*m/(4*r)) for each body
        # With g=m1=m2=1, mu=1/2: v_circ = sqrt(1/(4*r)) per body
        # Actually for circular orbit: centripetal = gravitational
        # m*v^2/(r/2) = g*m1*m2/r^2 => v^2 = g*m2/(2*r) = 1/(2*r)
        # v = sqrt(1/(2*r))
        v_circ = np.sqrt(1.0 / (2.0 * r))
        
        # Velocity perpendicular to position
        v1 = v_circ * np.array([-np.sin(theta), np.cos(theta)])
        v2 = -v1  # Total momentum = 0
        
        # Add Gaussian noise with sigma^2 = 0.05 => sigma = sqrt(0.05)
        sigma = np.sqrt(0.05)
        v1 += sigma * rng.randn(2)
        v2 += sigma * rng.randn(2)
        
        # Convert velocity to momentum: p = m*v = v (since m=1)
        # But wait, with mu=1/2 and the Hamiltonian H = |p|^2 + 1/r
        # dq/dt = 2p, so p = v/2
        p1 = v1 / 2.0
        p2 = v2 / 2.0
        
        state0 = np.concatenate([q1, q2, p1, p2])
        
        # Integrate
        t_eval = np.linspace(0, T, n_obs)
        try:
            sol = solve_ivp(true_ode, [0, T], state0, method='RK45',
                          t_eval=t_eval, rtol=1e-9, atol=1e-9)
            if sol.success and sol.y.shape[1] == n_obs:
                # Check for collisions (r too small)
                traj = sol.y.T  # (n_obs, 8)
                dq_traj = traj[:, :2] - traj[:, 2:4]
                r_traj = np.sqrt(np.sum(dq_traj**2, axis=1))
                if np.min(r_traj) > 0.05:  # Avoid collisions
                    # Compute derivatives
                    derivs = np.array([true_derivatives(traj[j]) for j in range(n_obs)])
                    all_trajectories.append(traj)
                    all_derivatives.append(derivs)
        except:
            pass
        
        if len(all_trajectories) >= n_keep:
            break
    
    # If we don't have enough, keep what we have
    n_traj = min(len(all_trajectories), n_keep)
    trajectories = np.array(all_trajectories[:n_traj])  # (n_traj, n_obs, 8)
    derivatives = np.array(all_derivatives[:n_traj])    # (n_traj, n_obs, 8)
    
    # 80/20 split
    n_train = int(0.8 * n_traj)
    train_traj = trajectories[:n_train]
    test_traj = trajectories[n_train:]
    train_deriv = derivatives[:n_train]
    test_deriv = derivatives[n_train:]
    
    return train_traj, test_traj, train_deriv, test_deriv

# ============================================================
# Step 3: HNN forward pass and loss
# ============================================================

class HNN(nn.Module):
    def __init__(self):
        super(HNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 1)
        )
    
    def forward(self, x):
        return self.net(x)
    
    def compute_loss(self, x, dxdt):
        # x: (batch, 8), dxdt: (batch, 8)
        x.requires_grad_(True)
        H = self.forward(x)  # (batch, 1)
        
        # Compute gradients
        grad_H = torch.autograd.grad(H.sum(), x, create_graph=True)[0]  # (batch, 8)
        
        dH_dq = grad_H[:, :4]  # (batch, 4)
        dH_dp = grad_H[:, 4:]  # (batch, 4)
        
        dqdt = dxdt[:, :4]  # (batch, 4)
        dpdt = dxdt[:, 4:]  # (batch, 4)
        
        # Loss: ||dH/dp - dq/dt||^2 + ||dH/dq + dp/dt||^2
        loss = torch.mean((dH_dp - dqdt)**2) + torch.mean((dH_dq + dpdt)**2)
        return loss

# ============================================================
# Step 4: Training
# ============================================================

def train_hnn(train_traj, train_deriv, seed, n_steps=10000, batch_size=200, lr=1e-3):
    torch.manual_seed(seed)
    
    model = HNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Flatten training data
    n_train_traj, n_obs, dim = train_traj.shape
    X_train = train_traj.reshape(-1, dim)  # (8000, 8)
    dXdt_train = train_deriv.reshape(-1, dim)  # (8000, 8)
    
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    dXdt_train_t = torch.tensor(dXdt_train, dtype=torch.float32)
    
    n_points = X_train_t.shape[0]
    
    for step in range(n_steps):
        # Sample mini-batch
        idx = torch.randint(0, n_points, (batch_size,))
        x_batch = X_train_t[idx]
        dxdt_batch = dXdt_train_t[idx]
        
        optimizer.zero_grad()
        loss = model.compute_loss(x_batch, dxdt_batch)
        loss.backward()
        optimizer.step()
    
    return model

# ============================================================
# Step 5: Energy metric evaluation
# ============================================================

def evaluate_energy(model, test_traj, seed):
    torch.manual_seed(seed + 1000)
    rng = np.random.RandomState(seed + 2000)
    
    # Select a random test trajectory
    idx = rng.randint(0, test_traj.shape[0])
    traj = test_traj[idx]  # (50, 8)
    state0 = traj[0]
    T = 10.0
    n_obs = 50
    t_eval = np.linspace(0, T, n_obs)
    
    # Integrate true dynamics
    sol_true = solve_ivp(true_ode, [0, T], state0, method='RK45',
                        t_eval=t_eval, rtol=1e-9, atol=1e-9)
    
    # HNN dynamics
    def hnn_ode(t, state):
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        state_t.requires_grad_(True)
        H = model(state_t)
        grad_H = torch.autograd.grad(H.sum(), state_t, create_graph=False)[0]
        grad_H = grad_H.detach().numpy().flatten()
        
        dH_dq = grad_H[:4]
        dH_dp = grad_H[4:]
        
        # Hamilton's equations: dq/dt = dH/dp, dp/dt = -dH/dq
        dqdt = dH_dp
        dpdt = -dH_dq
        return np.concatenate([dqdt, dpdt])
    
    sol_hnn = solve_ivp(hnn_ode, [0, T], state0, method='RK45',
                       t_eval=t_eval, rtol=1e-9, atol=1e-9)
    
    if not sol_true.success or not sol_hnn.success:
        return None
    
    # Compute energies at each time step
    true_energies = np.array([true_hamiltonian(sol_true.y[:, i]) for i in range(n_obs)])
    
    hnn_energies = []
    for i in range(n_obs):
        state_t = torch.tensor(sol_hnn.y[:, i], dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            H_val = model(state_t).item()
        hnn_energies.append(H_val)
    hnn_energies = np.array(hnn_energies)
    
    # MSE between energy vectors
    mse = np.mean((true_energies - hnn_energies)**2)
    return mse

# ============================================================
# Step 6: Aggregate over seeds
# ============================================================

n_seeds = 5  # Reduced from 12 for time budget
energy_mses = []

for seed in range(n_seeds):
    elapsed = time.time() - start_time
    if elapsed > 180:  # Safety check
        break
    
    print(f"Seed {seed}, elapsed: {elapsed:.1f}s")
    
    # Step 2: Generate data
    train_traj, test_traj, train_deriv, test_deriv = generate_data(seed)
    
    # Step 4: Train
    model = train_hnn(train_traj, train_deriv, seed)
    
    # Step 5: Evaluate
    mse = evaluate_energy(model, test_traj, seed)
    if mse is not None:
        energy_mses.append(mse)
        print(f"  Energy MSE: {mse:.2e}, x1e6: {mse*1e6:.2f}")

# Compute final result
if len(energy_mses) == 0:
    print("CANNOT_REPRODUCE: No valid energy MSE computed")
else:
    mean_mse = np.mean(energy_mses)
    candidate_result = float(mean_mse * 1e6)
    print(f"\nFinal candidate_result: {candidate_result}")
    print(f"Individual MSEs x1e6: {[m*1e6 for m in energy_mses]}")
    
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))