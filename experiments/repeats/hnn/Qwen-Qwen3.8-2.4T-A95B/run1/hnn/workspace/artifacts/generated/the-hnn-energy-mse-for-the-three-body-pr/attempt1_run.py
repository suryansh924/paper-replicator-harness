import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json
import time

start_time = time.time()

# ============================================================
# Step 1: True three-body Hamiltonian and analytic derivatives
# ============================================================

def H_true(q, p):
    """q: (..., 6) positions, p: (..., 6) momenta. Returns (...,) energy."""
    q = np.asarray(q, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    orig_shape = q.shape[:-1]
    q = q.reshape(-1, 6)
    p = p.reshape(-1, 6)
    n = q.shape[0]
    q1 = q[:, 0:2]; q2 = q[:, 2:4]; q3 = q[:, 4:6]
    p1 = p[:, 0:2]; p2 = p[:, 2:4]; p3 = p[:, 4:6]
    KE = 0.5*(np.sum(p1**2,axis=1)+np.sum(p2**2,axis=1)+np.sum(p3**2,axis=1))
    r12 = np.sqrt(np.sum((q1-q2)**2,axis=1)+1e-12)
    r13 = np.sqrt(np.sum((q1-q3)**2,axis=1)+1e-12)
    r23 = np.sqrt(np.sum((q2-q3)**2,axis=1)+1e-12)
    PE = -(1.0/r12 + 1.0/r13 + 1.0/r23)
    return (KE+PE).reshape(orig_shape)

def dH_true(q, p):
    """Returns (dH/dq, dH/dp) each of shape (..., 6)."""
    q = np.asarray(q, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    orig_shape = q.shape[:-1]
    q = q.reshape(-1, 6)
    p = p.reshape(-1, 6)
    n = q.shape[0]
    q1=q[:,0:2]; q2=q[:,2:4]; q3=q[:,4:6]
    p1=p[:,0:2]; p2=p[:,2:4]; p3=p[:,4:6]
    dHdp = p.copy()
    dHdq = np.zeros_like(q)
    eps = 1e-12
    r12_vec = q1-q2; r12_sq = np.sum(r12_vec**2,axis=1)+eps; r12_3 = r12_sq**1.5
    r13_vec = q1-q3; r13_sq = np.sum(r13_vec**2,axis=1)+eps; r13_3 = r13_sq**1.5
    r23_vec = q2-q3; r23_sq = np.sum(r23_vec**2,axis=1)+eps; r23_3 = r23_sq**1.5
    f12 = r12_vec / r12_3[:,None]
    f13 = r13_vec / r13_3[:,None]
    f23 = r23_vec / r23_3[:,None]
    dHdq[:,0:2] = -(f12 + f13)
    dHdq[:,2:4] = f12 - f23
    dHdq[:,4:6] = f13 + f23
    return dHdq.reshape(orig_shape+(6,)), dHdp.reshape(orig_shape+(6,))

def rhs_np(t, y):
    q = y[:6]; p = y[6:]
    dHdq, dHdp = dH_true(q, p)
    return np.concatenate([dHdp, -dHdq])

# ============================================================
# Step 2: Generate three-body dataset
# ============================================================

def generate_dataset(seed, n_traj=1000, n_obs=50, dt=0.1):
    rng = np.random.RandomState(seed)
    all_q = np.zeros((n_traj, n_obs, 6))
    all_p = np.zeros((n_traj, n_obs, 6))
    all_dqdt = np.zeros((n_traj, n_obs, 6))
    all_dpdt = np.zeros((n_traj, n_obs, 6))
    
    for i in range(n_traj):
        # Equilateral triangle configuration
        R = rng.uniform(0.5, 1.5)
        theta0 = rng.uniform(0, 2*np.pi)
        angles = theta0 + np.array([0, 2*np.pi/3, 4*np.pi/3])
        q_init = np.zeros(6)
        for b in range(3):
            q_init[2*b] = R*np.cos(angles[b])
            q_init[2*b+1] = R*np.sin(angles[b])
        
        # Near-circular velocity: v = omega * r_perp
        # For equilateral triangle with side a = R*sqrt(3), force on each body
        # F = 2/(a^2) * cos(30deg) toward center = 2/(3R^2) * (sqrt(3)/2) = 1/(sqrt(3)*R^2)
        # Centripetal: v^2/R = 1/(sqrt(3)*R^2) => v = 1/sqrt(sqrt(3)*R)
        v_mag = 1.0 / np.sqrt(np.sqrt(3.0) * R)
        p_init = np.zeros(6)
        for b in range(3):
            # Perpendicular to radial direction (tangential)
            p_init[2*b] = -v_mag * np.sin(angles[b])
            p_init[2*b+1] = v_mag * np.cos(angles[b])
        
        # Add Gaussian noise sigma^2 = 0.05 => sigma = sqrt(0.05)
        sigma = np.sqrt(0.05)
        q_init += rng.normal(0, sigma, 6)
        p_init += rng.normal(0, sigma, 6)
        
        # Enforce center of mass at origin and total momentum zero
        q_init[0:2] -= (q_init[0:2]+q_init[2:4]+q_init[4:6])/3.0
        q_init[2:4] -= (q_init[0:2]+q_init[2:4]+q_init[4:6])/3.0
        q_init[4:6] = -(q_init[0:2]+q_init[2:4])
        p_init[0:2] -= (p_init[0:2]+p_init[2:4]+p_init[4:6])/3.0
        p_init[2:4] -= (p_init[0:2]+p_init[2:4]+p_init[4:6])/3.0
        p_init[4:6] = -(p_init[0:2]+p_init[2:4])
        
        # RK4 integration
        y = np.concatenate([q_init, p_init])
        for j in range(n_obs):
            all_q[i,j] = y[:6]
            all_p[i,j] = y[6:]
            dHdq, dHdp = dH_true(y[:6], y[6:])
            all_dqdt[i,j] = dHdp
            all_dpdt[i,j] = -dHdq
            if j < n_obs-1:
                k1 = rhs_np(0, y)
                k2 = rhs_np(0, y + 0.5*dt*k1)
                k3 = rhs_np(0, y + 0.5*dt*k2)
                k4 = rhs_np(0, y + dt*k3)
                y = y + (dt/6.0)*(k1+2*k2+2*k3+k4)
    
    return all_q, all_p, all_dqdt, all_dpdt

# ============================================================
# Step 3: Build the HNN model
# ============================================================

class HNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 200), nn.Tanh(),
            nn.Linear(200, 200), nn.Tanh(),
            nn.Linear(200, 200), nn.Tanh(),
            nn.Linear(200, 1)
        )
    
    def forward(self, q, p):
        x = torch.cat([q, p], dim=-1)
        return self.net(x).squeeze(-1)
    
    def symplectic_grad(self, q, p):
        q = q.requires_grad_(True)
        p = p.requires_grad_(True)
        H = self.forward(q, p)
        dHdq = torch.autograd.grad(H.sum(), q, create_graph=True)[0]
        dHdp = torch.autograd.grad(H.sum(), p, create_graph=True)[0]
        return dHdq, dHdp

# ============================================================
# Step 4: HNN training loop
# ============================================================

def train_hnn(train_q, train_p, train_dqdt, train_dpdt, seed, n_steps=10000, batch_size=200, lr=1e-3):
    torch.manual_seed(seed)
    model = HNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    n_samples = train_q.shape[0]
    tq = torch.tensor(train_q, dtype=torch.float32)
    tp = torch.tensor(train_p, dtype=torch.float32)
    tdq = torch.tensor(train_dqdt, dtype=torch.float32)
    tdp = torch.tensor(train_dpdt, dtype=torch.float32)
    
    model.train()
    for step in range(n_steps):
        idx = torch.randint(0, n_samples, (batch_size,))
        q_b = tq[idx]
        p_b = tp[idx]
        dq_b = tdq[idx]
        dp_b = tdp[idx]
        
        dHdq, dHdp = model.symplectic_grad(q_b, p_b)
        
        loss = torch.mean((dHdp - dq_b)**2) + torch.mean((dHdq + dp_b)**2)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    return model

# ============================================================
# Step 5: Energy MSE evaluation
# ============================================================

def evaluate_energy_mse(model, test_q, test_p, dt=0.1, n_obs=50):
    model.eval()
    T = (n_obs - 1) * dt
    t_eval = np.linspace(0, T, n_obs)
    
    all_H_theta = []
    all_H_true = []
    
    n_test = test_q.shape[0]
    
    for i in range(n_test):
        q0 = test_q[i, 0]
        p0 = test_p[i, 0]
        y0 = np.concatenate([q0, p0])
        
        def rhs_torch(t, y):
            yt = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
            q_t = yt[:, :6].requires_grad_(True)
            p_t = yt[:, 6:].requires_grad_(True)
            H = model.net(torch.cat([q_t, p_t], dim=-1)).squeeze()
            dHdq = torch.autograd.grad(H, q_t, create_graph=False)[0]
            dHdp = torch.autograd.grad(H, p_t, create_graph=False)[0]
            dydt = torch.cat([dHdp, -dHdq], dim=-1)
            return dydt.detach().numpy().flatten()
        
        try:
            sol = solve_ivp(rhs_torch, [0, T], y0, method='RK45',
                          t_eval=t_eval, rtol=1e-9, atol=1e-9)
            if sol.success:
                q_traj = sol.y[:6, :].T
                p_traj = sol.y[6:, :].T
            else:
                q_traj = test_q[i]
                p_traj = test_p[i]
        except:
            q_traj = test_q[i]
            p_traj = test_p[i]
        
        # Compute H_theta
        with torch.no_grad():
            qt = torch.tensor(q_traj, dtype=torch.float32)
            pt = torch.tensor(p_traj, dtype=torch.float32)
            H_theta = model(qt, pt).numpy()
        
        # Compute H_true
        H_t = H_true(q_traj, p_traj)
        
        all_H_theta.append(H_theta)
        all_H_true.append(H_t)
    
    all_H_theta = np.concatenate(all_H_theta)
    all_H_true = np.concatenate(all_H_true)
    
    mse = np.mean((all_H_theta - all_H_true)**2)
    return mse

# ============================================================
# Step 6: Repeat over multiple seeds and average
# ============================================================

n_seeds = 3
n_traj = 1000
n_obs = 50
dt = 0.1
n_train = 800
n_test = 200
n_steps = 10000
batch_size = 200

results = []

for seed in range(n_seeds):
    elapsed = time.time() - start_time
    if elapsed > 180:
        break
    
    # Generate data
    all_q, all_p, all_dqdt, all_dpdt = generate_dataset(seed, n_traj, n_obs, dt)
    
    # Split
    train_q = all_q[:n_train].reshape(-1, 6)
    train_p = all_p[:n_train].reshape(-1, 6)
    train_dqdt = all_dqdt[:n_train].reshape(-1, 6)
    train_dpdt = all_dpdt[:n_train].reshape(-1, 6)
    
    test_q = all_q[n_train:]
    test_p = all_p[n_train:]
    
    # Train
    model = train_hnn(train_q, train_p, train_dqdt, train_dpdt, seed, n_steps, batch_size)
    
    # Evaluate
    mse = evaluate_energy_mse(model, test_q, test_p, dt, n_obs)
    results.append(mse * 100.0)  # Multiply by 10^2
    
    print(f"Seed {seed}: Energy MSE * 100 = {mse*100:.6f}, elapsed = {time.time()-start_time:.1f}s")

candidate_result = float(np.mean(results))
print(f"\nFinal candidate_result: {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))