import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import json
import time

start_time = time.time()

# Set seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# ============================================================
# Step 1: Implement the two-body ODE
# ============================================================
m1 = 1.0
m2 = 1.0
g = 1.0
mu = m1 * m2 / (m1 + m2)  # 0.5

def two_body_deriv(t, state):
    q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y = state
    # dq/dt = dH/dp = p/mu (since p_CM = 0)
    dq1x = p1x / mu
    dq1y = p1y / mu
    dq2x = p2x / mu
    dq2y = p2y / mu
    # dp/dt = -dH/dq
    # H_pot = g*m1*m2/|q1-q2|
    # dH_pot/dq1 = -g*m1*m2*(q1-q2)/|q1-q2|^3
    # dp1/dt = -dH/dq1 = g*m1*m2*(q1-q2)/|q1-q2|^3
    dx = q1x - q2x
    dy = q1y - q2y
    r = np.sqrt(dx*dx + dy*dy)
    r3 = r**3
    coeff = g * m1 * m2 / r3
    dp1x = coeff * dx
    dp1y = coeff * dy
    dp2x = -coeff * dx
    dp2y = -coeff * dy
    return np.array([dq1x, dq1y, dq2x, dq2y, dp1x, dp1y, dp2x, dp2y])

# ============================================================
# Step 2: Generate initial conditions
# ============================================================
num_candidates = 1000
initial_conditions = []
sigma = np.sqrt(0.05)

for i in range(num_candidates):
    r = np.random.uniform(0.5, 1.5)
    theta = np.random.uniform(0, 2 * np.pi)
    # Center of mass at origin: q1 = -r/2 * direction, q2 = +r/2 * direction
    q1x = -0.5 * r * np.cos(theta)
    q1y = -0.5 * r * np.sin(theta)
    q2x = 0.5 * r * np.cos(theta)
    q2y = 0.5 * r * np.sin(theta)
    # Circular orbit velocity: v = sqrt(g*(m1+m2)/r) = sqrt(2/r)
    v_circ = np.sqrt(2.0 / r)
    # Perpendicular direction to separation
    perp_x = -np.sin(theta)
    perp_y = np.cos(theta)
    # Add Gaussian noise to velocity components
    v1x = v_circ * perp_x + np.random.normal(0, sigma)
    v1y = v_circ * perp_y + np.random.normal(0, sigma)
    # p = mu * v (since p_CM = 0, p1 = mu*v1, p2 = -p1)
    p1x = mu * v1x
    p1y = mu * v1y
    p2x = -p1x
    p2y = -p1y
    initial_conditions.append(np.array([q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y]))

# ============================================================
# Step 3: Integrate trajectories
# ============================================================
num_obs = 50
# Use a shorter integration window to keep orbits near-circular and well-behaved
T_total = 2.0
t_eval = np.linspace(0, T_total, num_obs)
trajectories = []

for i in range(num_candidates):
    if len(trajectories) >= 200:
        break
    try:
        sol = solve_ivp(two_body_deriv, [0, T_total], initial_conditions[i],
                        method='RK45', t_eval=t_eval, rtol=1e-9, atol=1e-9)
        if sol.success and sol.y.shape[1] == num_obs:
            if np.all(np.isfinite(sol.y)):
                # Check that particles don't get too close (avoid singularities)
                traj = sol.y.T
                min_sep = np.inf
                for obs in traj:
                    dx = obs[0] - obs[2]
                    dy = obs[1] - obs[3]
                    sep = np.sqrt(dx*dx + dy*dy)
                    min_sep = min(min_sep, sep)
                if min_sep > 0.1:  # reject if too close
                    trajectories.append(traj)
    except Exception:
        continue

num_traj = len(trajectories)
print(f"Generated {num_traj} valid trajectories")

# ============================================================
# Step 4: Compute analytic time-derivative targets
# ============================================================
all_states = []
all_dqdt = []
all_dpdt = []

for traj in trajectories:
    for obs in traj:
        q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y = obs
        dq1x = p1x / mu
        dq1y = p1y / mu
        dq2x = p2x / mu
        dq2y = p2y / mu
        dx = q1x - q2x
        dy = q1y - q2y
        r = np.sqrt(dx*dx + dy*dy)
        r3 = r**3
        coeff = g * m1 * m2 / r3
        dp1x = coeff * dx
        dp1y = coeff * dy
        dp2x = -coeff * dx
        dp2y = -coeff * dy
        all_states.append(obs)
        all_dqdt.append([dq1x, dq1y, dq2x, dq2y])
        all_dpdt.append([dp1x, dp1y, dp2x, dp2y])

all_states = np.array(all_states, dtype=np.float64)
all_dqdt = np.array(all_dqdt, dtype=np.float64)
all_dpdt = np.array(all_dpdt, dtype=np.float64)

# ============================================================
# Step 5: Split data (80/20 over trajectories)
# ============================================================
num_train_traj = int(0.8 * num_traj)
num_train_samples = num_train_traj * num_obs

train_states = all_states[:num_train_samples]
train_dqdt = all_dqdt[:num_train_samples]
train_dpdt = all_dpdt[:num_train_samples]

test_states = all_states[num_train_samples:]
test_dqdt = all_dqdt[num_train_samples:]
test_dpdt = all_dpdt[num_train_samples:]

print(f"Train samples: {len(train_states)}, Test samples: {len(test_states)}")

# ============================================================
# Step 6: Build the HNN model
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

model = HNN()

# ============================================================
# Step 7: Implement the HNN loss
# ============================================================
def hnn_loss(model, states, dqdt, dpdt):
    states_var = states.clone().requires_grad_(True)
    H = model(states_var)
    grad_H = torch.autograd.grad(H.sum(), states_var, create_graph=True)[0]
    dH_dq = grad_H[:, :4]
    dH_dp = grad_H[:, 4:]
    # Per-sample squared norms, then mean over samples
    loss1 = torch.mean(torch.sum((dH_dp - dqdt) ** 2, dim=1))
    loss2 = torch.mean(torch.sum((dH_dq + dpdt) ** 2, dim=1))
    return loss1 + loss2

# ============================================================
# Step 8: Train the HNN
# ============================================================
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
batch_size = 200
num_steps = 10000

train_states_t = torch.tensor(train_states, dtype=torch.float64)
train_dqdt_t = torch.tensor(train_dqdt, dtype=torch.float64)
train_dpdt_t = torch.tensor(train_dpdt, dtype=torch.float64)

# Convert model to float64
model = model.double()

n_train = len(train_states_t)

for step in range(num_steps):
    idx = torch.randint(0, n_train, (batch_size,))
    batch_states = train_states_t[idx]
    batch_dqdt = train_dqdt_t[idx]
    batch_dpdt = train_dpdt_t[idx]

    optimizer.zero_grad()
    loss = hnn_loss(model, batch_states, batch_dqdt, batch_dpdt)
    loss.backward()
    optimizer.step()

    if (step + 1) % 2000 == 0:
        elapsed = time.time() - start_time
        print(f"Step {step+1}/{num_steps}, Loss: {loss.item():.8e}, Time: {elapsed:.1f}s")

# ============================================================
# Step 9: Compute the final train loss over entire training set
# ============================================================
model.eval()
with torch.enable_grad():
    final_loss = hnn_loss(model, train_states_t, train_dqdt_t, train_dpdt_t)
    raw_loss = final_loss.item()

print(f"Raw HNN train loss: {raw_loss:.10e}")

# ============================================================
# Step 10: Produce candidate_result
# ============================================================
candidate_result = float(raw_loss * 1e6)
print(f"candidate_result (loss * 1e6): {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))