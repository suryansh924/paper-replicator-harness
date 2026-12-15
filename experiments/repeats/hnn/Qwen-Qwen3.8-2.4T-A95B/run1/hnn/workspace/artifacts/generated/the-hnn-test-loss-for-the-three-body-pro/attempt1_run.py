import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json
import time

start_time = time.time()

# ============================================================
# Step 1: Implement the three-body ODE system
# ============================================================

def three_body_rhs(t, state):
    """Hamilton's equations for 3-body problem in 2D.
    State: (q1x, q1y, q2x, q2y, q3x, q3y, p1x, p1y, p2x, p2y, p3x, p3y)
    """
    q = state[:6].reshape(3, 2)
    p = state[6:].reshape(3, 2)
    
    m = np.ones(3)
    g = 1.0
    
    dqdt = p / m[:, None]  # p_i / m_i
    
    dpdt = np.zeros((3, 2))
    for i in range(3):
        for j in range(3):
            if i != j:
                diff = q[i] - q[j]
                r = np.sqrt(np.sum(diff**2))
                r3 = r**3
                dpdt[i] -= g * m[i] * m[j] * diff / r3
    
    return np.concatenate([dqdt.flatten(), dpdt.flatten()])

def compute_hamiltonian(state):
    """Compute H for verification."""
    q = state[:6].reshape(3, 2)
    p = state[6:].reshape(3, 2)
    m = np.ones(3)
    g = 1.0
    
    KE = np.sum(p**2 / (2 * m[:, None]))
    PE = 0.0
    for i in range(3):
        for j in range(i+1, 3):
            diff = q[i] - q[j]
            r = np.sqrt(np.sum(diff**2))
            PE -= g * m[i] * m[j] / r
    
    return KE + PE

# Verify energy conservation on a short trajectory
np.random.seed(42)
q_init = np.array([[1.0, 0.0], [-0.5, 0.866], [-0.5, -0.866]])
p_init = np.array([[0.0, 0.5], [0.433, -0.25], [-0.433, -0.25]])
state0 = np.concatenate([q_init.flatten(), p_init.flatten()])
H0 = compute_hamiltonian(state0)

sol_check = solve_ivp(three_body_rhs, [0, 1.0], state0, method='RK45',
                      rtol=1e-9, atol=1e-9, dense_output=True)
H_end = compute_hamiltonian(sol_check.y[:, -1])
assert abs(H_end - H0) < 1e-6, f"Energy conservation failed: {abs(H_end - H0)}"
print(f"Step 1 verified: energy drift = {abs(H_end - H0):.2e}")

# ============================================================
# Step 2: Generate the dataset
# ============================================================

np.random.seed(123)
torch.manual_seed(123)

n_traj = 1000
n_obs = 50
t_span = [0, 25.0]
t_eval = np.linspace(0, 25.0, n_obs)
sigma_v = np.sqrt(0.05)  # std dev for velocity noise

all_states = []
all_dqdt = []
all_dpdt = []

for traj_idx in range(n_traj):
    # Initialize near-circular orbits with zero COM and zero total momentum
    # Place bodies in roughly equilateral configuration with some randomness
    angle_offset = np.random.uniform(0, 2*np.pi)
    radius = np.random.uniform(0.8, 1.5)
    
    q_init = np.zeros((3, 2))
    for i in range(3):
        angle = angle_offset + 2 * np.pi * i / 3
        q_init[i, 0] = radius * np.cos(angle)
        q_init[i, 1] = radius * np.sin(angle)
    
    # Near-circular velocities (perpendicular to position)
    speed = np.sqrt(1.0 / radius) * 0.5  # approximate circular speed scaled
    p_init = np.zeros((3, 2))
    for i in range(3):
        angle = angle_offset + 2 * np.pi * i / 3
        p_init[i, 0] = -speed * np.sin(angle)
        p_init[i, 1] = speed * np.cos(angle)
    
    # Add Gaussian noise to velocities
    p_init += np.random.normal(0, sigma_v, size=(3, 2))
    
    # Enforce zero COM and zero total momentum
    q_init -= q_init.mean(axis=0)
    p_init -= p_init.mean(axis=0)
    
    state0 = np.concatenate([q_init.flatten(), p_init.flatten()])
    
    # Integrate
    sol = solve_ivp(three_body_rhs, t_span, state0, method='RK45',
                    rtol=1e-9, atol=1e-9, t_eval=t_eval)
    
    if sol.status != 0 or sol.y.shape[1] < n_obs:
        # Retry with different initial conditions
        np.random.seed(traj_idx + 10000)
        angle_offset = np.random.uniform(0, 2*np.pi)
        radius = np.random.uniform(0.8, 1.5)
        q_init = np.zeros((3, 2))
        for i in range(3):
            angle = angle_offset + 2 * np.pi * i / 3
            q_init[i, 0] = radius * np.cos(angle)
            q_init[i, 1] = radius * np.sin(angle)
        speed = np.sqrt(1.0 / radius) * 0.5
        p_init = np.zeros((3, 2))
        for i in range(3):
            angle = angle_offset + 2 * np.pi * i / 3
            p_init[i, 0] = -speed * np.sin(angle)
            p_init[i, 1] = speed * np.cos(angle)
        p_init += np.random.normal(0, sigma_v, size=(3, 2))
        q_init -= q_init.mean(axis=0)
        p_init -= p_init.mean(axis=0)
        state0 = np.concatenate([q_init.flatten(), p_init.flatten()])
        sol = solve_ivp(three_body_rhs, t_span, state0, method='RK45',
                        rtol=1e-9, atol=1e-9, t_eval=t_eval)
    
    states = sol.y.T  # (n_obs, 12)
    
    # Compute analytic derivatives at each observation
    dqdt_traj = np.zeros((n_obs, 6))
    dpdt_traj = np.zeros((n_obs, 6))
    
    for k in range(n_obs):
        s = states[k]
        deriv = three_body_rhs(0, s)
        dqdt_traj[k] = deriv[:6]
        dpdt_traj[k] = deriv[6:]
    
    all_states.append(states)
    all_dqdt.append(dqdt_traj)
    all_dpdt.append(dpdt_traj)

all_states = np.array(all_states)    # (1000, 50, 12)
all_dqdt = np.array(all_dqdt)        # (1000, 50, 6)
all_dpdt = np.array(all_dpdt)        # (1000, 50, 6)

# 80/20 split
n_train = 800
n_test = 200

train_states = all_states[:n_train].reshape(-1, 12)   # (40000, 12)
train_dqdt = all_dqdt[:n_train].reshape(-1, 6)        # (40000, 6)
train_dpdt = all_dpdt[:n_train].reshape(-1, 6)        # (40000, 6)

test_states = all_states[n_train:].reshape(-1, 12)    # (10000, 12)
test_dqdt = all_dqdt[n_train:].reshape(-1, 6)         # (10000, 6)
test_dpdt = all_dpdt[n_train:].reshape(-1, 6)         # (10000, 6)

print(f"Step 2 done: train={train_states.shape}, test={test_states.shape}")
print(f"Time elapsed: {time.time()-start_time:.1f}s")

# ============================================================
# Step 3: Build the HNN model
# ============================================================

class HNN(nn.Module):
    def __init__(self):
        super(HNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 1)
        )
    
    def forward(self, x):
        return self.net(x).squeeze(-1)

model = HNN()
print("Step 3 done: HNN model built")

# ============================================================
# Step 4: Implement the HNN loss
# ============================================================

def hnn_loss(model, states, dqdt_targets, dpdt_targets):
    """Compute HNN loss using autograd for dH/dq and dH/dp."""
    states.requires_grad_(True)
    
    H = model(states)  # (batch,)
    
    # Compute gradients of H w.r.t. input
    grad_H = torch.autograd.grad(H.sum(), states, create_graph=True)[0]  # (batch, 12)
    
    dH_dq = grad_H[:, :6]   # (batch, 6)
    dH_dp = grad_H[:, 6:]   # (batch, 6)
    
    # HNN loss: ||dH/dp - dq/dt||^2 + ||dH/dq + dp/dt||^2
    loss_q = torch.mean(torch.sum((dH_dp - dqdt_targets)**2, dim=1))
    loss_p = torch.mean(torch.sum((dH_dq + dpdt_targets)**2, dim=1))
    
    return loss_q + loss_p

print("Step 4 done: HNN loss implemented")

# ============================================================
# Step 5: Train the model
# ============================================================

# Convert to tensors
train_states_t = torch.tensor(train_states, dtype=torch.float32)
train_dqdt_t = torch.tensor(train_dqdt, dtype=torch.float32)
train_dpdt_t = torch.tensor(train_dpdt, dtype=torch.float32)

test_states_t = torch.tensor(test_states, dtype=torch.float32)
test_dqdt_t = torch.tensor(test_dqdt, dtype=torch.float32)
test_dpdt_t = torch.tensor(test_dpdt, dtype=torch.float32)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
batch_size = 200
n_train_points = train_states_t.shape[0]

max_steps = 15000
min_steps = 10000
loss_history = []

for step in range(max_steps):
    # Sample a batch
    idx = torch.randint(0, n_train_points, (batch_size,))
    batch_states = train_states_t[idx]
    batch_dqdt = train_dqdt_t[idx]
    batch_dpdt = train_dpdt_t[idx]
    
    optimizer.zero_grad()
    loss = hnn_loss(model, batch_states, batch_dqdt, batch_dpdt)
    loss.backward()
    optimizer.step()
    
    loss_history.append(loss.item())
    
    if (step + 1) % 1000 == 0:
        elapsed = time.time() - start_time
        print(f"Step {step+1}, loss={loss.item():.6f}, time={elapsed:.1f}s")
    
    # Check convergence after min_steps
    if step + 1 >= min_steps:
        recent = loss_history[-500:]
        if len(recent) >= 500:
            rel_change = abs(recent[-1] - recent[0]) / (abs(recent[0]) + 1e-12)
            if rel_change < 1e-6:
                print(f"Converged at step {step+1}, rel_change={rel_change:.2e}")
                break
    
    # Time budget check
    if time.time() - start_time > 180:
        print(f"Time budget reached at step {step+1}")
        break

print(f"Step 5 done: trained for {step+1} steps, final loss={loss_history[-1]:.6f}")

# ============================================================
# Step 6: Evaluate test loss and produce the final scalar
# ============================================================

model.eval()
with torch.no_grad():
    test_states_t.requires_grad_(False)

# Need gradients for HNN loss computation, so we do it carefully
test_states_eval = test_states_t.clone().requires_grad_(True)
H_test = model(test_states_eval)
grad_H_test = torch.autograd.grad(H_test.sum(), test_states_eval, create_graph=False)[0]

dH_dq_test = grad_H_test[:, :6]
dH_dp_test = grad_H_test[:, 6:]

loss_q_test = torch.mean(torch.sum((dH_dp_test - test_dqdt_t)**2, dim=1))
loss_p_test = torch.mean(torch.sum((dH_dq_test + test_dpdt_t)**2, dim=1))
mean_test_loss = (loss_q_test + loss_p_test).item()

candidate_result = mean_test_loss * 100.0

print(f"Step 6 done: mean test loss = {mean_test_loss:.8f}")
print(f"candidate_result (×100) = {candidate_result:.8f}")
print(f"Total time: {time.time()-start_time:.1f}s")

# Write output
json.dump({"candidate_result": float(candidate_result)}, open("candidate.json", "w"))