import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Data Generation Pipeline
# Masses m1 = m2 = g = 1
m1 = 1.0
m2 = 1.0
g = 1.0
mu = (m1 * m2) / (m1 + m2)

# Number of trajectories: 1000 total, but spec says:
# "Generate 1000 near-circular, two-body trajectories..." 
# and then "Use fourth-order Runge-Kutta integration to find 200 trajectories of 50 observations each."
# Let's generate 200 trajectories directly as specified in the later sentence 
# ("find 200 trajectories of 50 observations each").
num_traj = 200
num_obs = 50
dt = 0.05

def two_body_derivatives(q1, q2, p1, p2):
    # q1, q2, p1, p2 are 2D vectors
    q_diff = q1 - q2
    r = np.linalg.norm(q_diff)
    # Force magnitude: F = g * m1 * m2 / r^2 (attractive force towards each other)
    # Potential V = - g * m1 * m2 / r -> grad_q1 V = g * m1 * m2 * (q1 - q2) / r^3
    # Actually Hamiltonian is: H = ... + g * m1 * m2 / |q1 - q2|^2 ? Wait, spec says:
    # "g m1 m2 / |q1 - q2|^2" - wait, let's look at the Hamiltonian:
    # H = |p_CM|^2 / (m1+m2) + (|p1|^2 + |p2|^2)/(2mu) + g * m1 * m2 / |q1 - q2|^2
    # Let's compute force = - dH/dq1
    # V = g * m1 * m2 / |q1 - q2|^2
    # dV/dq1 = g * m1 * m2 * (-2) * (q1 - q2) / |q1 - q2|^4 = - 2 g m1 m2 (q1 - q2) / r^4
    # dq1/dt = p1 / mu (since H = ... + |p1|^2/(2mu) + |p2|^2/(2mu) if we write in terms of individual momenta,
    # wait, spec says: H = |p_CM|^2/(m1+m2) + (|p1|^2+|p2|^2)/(2mu) + ...
    # Note that |p1|^2/(2mu) + |p2|^2/(2mu) + |p_CM|^2/(m1+m2) ... let's use standard Hamiltonian equations:
    # dq1/dt = dH / dp1 = p1 / mu
    # dq2/dt = dH / dp2 = p2 / mu
    # dp1/dt = -dH / dq1 = - ( d/dq1 (g m1 m2 / |q1-q2|^2) ) = 2 g m1 m2 (q1 - q2) / r^4
    # dp2/dt = -dH / dq2 = - 2 g m1 m2 (q2 - q1) / r^4
    r3 = r**3
    r4 = r**4
    
    dq1 = p1 / mu
    dq2 = p2 / mu
    dp1 = 2.0 * g * m1 * m2 * (q1 - q2) / r4
    dp2 = 2.0 * g * m1 * m2 * (q2 - q1) / r4
    return dq1, dq2, dp1, dp2

def rk4_step(q1, q2, p1, p2, dt):
    k1_q1, k1_q2, k1_p1, k1_p2 = two_body_derivatives(q1, q2, p1, p2)
    
    q1_2 = q1 + 0.5 * dt * k1_q1
    q2_2 = q2 + 0.5 * dt * k1_q2
    p1_2 = p1 + 0.5 * dt * k1_p1
    p2_2 = p2 + 0.5 * dt * k1_p2
    k2_q1, k2_q2, k2_p1, k2_p2 = two_body_derivatives(q1_2, q2_2, p1_2, p2_2)
    
    q1_3 = q1 + 0.5 * dt * k2_q1
    q2_3 = q2 + 0.5 * dt * k2_q2
    p1_3 = p1 + 0.5 * dt * k2_p1
    p2_3 = p2 + 0.5 * dt * k2_p2
    k3_q1, k3_q2, k3_p1, k3_p2 = two_body_derivatives(q1_3, q2_3, p1_3, p2_3)
    
    q1_4 = q1 + dt * k3_q1
    q2_4 = q2 + dt * k3_q2
    p1_4 = p1 + dt * k3_p1
    p2_4 = p2 + dt * k3_p2
    k4_q1, k4_q2, k4_p1, k4_p2 = two_body_derivatives(q1_4, q2_4, p1_4, p2_4)
    
    q1_next = q1 + (dt / 6.0) * (k1_q1 + 2*k2_q1 + 2*k3_q1 + k4_q1)
    q2_next = q2 + (dt / 6.0) * (k1_q2 + 2*k2_q2 + 2*k3_q2 + k4_q2)
    p1_next = p1 + (dt / 6.0) * (k1_p1 + 2*k2_p1 + 2*k3_p1 + k4_p1)
    p2_next = p2 + (dt / 6.0) * (k1_p2 + 2*k2_p2 + 2*k3_p2 + k4_p2)
    
    return q1_next, q2_next, p1_next, p2_next

trajectories = []
for i in range(num_traj):
    # Radius r in [0.5, 1.5]
    r0 = np.random.uniform(0.5, 1.5)
    # Place particles on x-axis: q1 = [-r0/2, 0], q2 = [r0/2, 0]
    q1 = np.array([-0.5 * r0, 0.0])
    q2 = np.array([0.5 * r0, 0.0])
    
    # Center of mass zero and total momentum zero
    # For circular orbit with potential V = g m1 m2 / r^2:
    # Force magnitude F = 2 g m1 m2 / r^3 (wait, d/dr (g m1 m2 / r^2) = -2 g m1 m2 / r^3)
    # Centripetal force for particle 1 around CM: F = m1 v^2 / R1
    # Here R1 = r/2, so m1 v1^2 / (r/2) = 2 g m1 m2 / r^3 => v1^2 = g m2 / r^2 ? Let's check:
    # derivative of V(r) = g m1 m2 / r^2 with respect to r is -2 g m1 m2 / r^3.
    # The force on particle 1 due to particle 2 is -dV/dr * (q1-q2)/r = -2 g m1 m2 / r^3 * (-r_vec)/r = -2 g m1 m2 r_vec / r^4.
    # Magnitude of force = 2 g m1 m2 / r^3.
    # Equating to m v^2 / R_orbit where R_orbit = r/2:
    # m1 v1^2 / (r/2) = 2 g m1 m2 / r^3 => v1^2 = g m2 / r^2.
    # Since m2 = 1, g = 1, v1_y = sqrt(1 / r^2) = 1 / r.
    v_mag = 1.0 / r0
    p1 = mu * np.array([0.0, v_mag])
    p2 = mu * np.array([0.0, -v_mag])
    
    traj_q = []
    traj_p = []
    for step in range(num_obs):
        # Flatten q1, q2 into q (4 dim) and p1, p2 into p (4 dim)
        q_concat = np.concatenate([q1, q2])
        p_concat = np.concatenate([p1, p2])
        traj_q.append(q_concat)
        traj_p.append(p_concat)
        
        q1, q2, p1, p2 = rk4_step(q1, q2, p1, p2, dt)
        
    traj_q = np.array(traj_q) # (50, 4)
    traj_p = np.array(traj_p) # (50, 4)
    
    # Add Gaussian noise scaled by sigma^2 = 0.05 (meaning sigma = sqrt(0.05) or variance = 0.05?)
    # "Gaussian noise scaled by sigma^2 = 0.05" usually means std dev = sqrt(0.05) or variance = 0.05. Let's use std = sqrt(0.05).
    noise_std = np.sqrt(0.05)
    traj_q += np.random.normal(0, noise_std, traj_q.shape)
    traj_p += np.random.normal(0, noise_std, traj_p.shape)
    
    trajectories.append((traj_q, traj_p))

# Prepare dataset: states (q, p) -> 8 dim, and derivatives (dq/dt, dp/dt)
X_list = []
Y_list = []

for traj_q, traj_p in trajectories:
    for t in range(num_obs - 1):
        q_t = traj_q[t]
        p_t = traj_p[t]
        # compute finite difference derivatives or exact derivatives at t
        q1_t, q2_t = q_t[:2], q_t[2:]
        p1_t, p2_t = p_t[:2], p_t[2:]
        dq1, dq2, dp1, dp2 = two_body_derivatives(q1_t, q2_t, p1_t, p2_t)
        dq_dt = np.concatenate([dq1, dq2])
        dp_dt = np.concatenate([dp1, dp2])
        
        state = np.concatenate([q_t, p_t])
        deriv = np.concatenate([dq_dt, dp_dt])
        X_list.append(state)
        Y_list.append(deriv)

X = np.array(X_list, dtype=np.float32)
Y = np.array(Y_list, dtype=np.float32)

# 80/20 train/test split over trajectories (160 train, 40 test)
# Since we have 200 trajectories, each with 49 transitions:
num_train_traj = 160
train_samples_per_traj = num_obs - 1
train_size = num_train_traj * train_samples_per_traj

X_train, Y_train = X[:train_size], Y[:train_size]
X_test, Y_test = X[train_size:], Y[train_size:]

# Step 2: Baseline Neural Network
# Fully-connected neural network with 3 layers, 200 hidden units, and tanh activations.
# Taking state coordinates (q, p) [8 dim] and predicting time derivatives directly [8 dim].
class BaselineNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 8)
        )
        
    def forward(self, x):
        return self.net(x)

model = BaselineNN()

# Step 3: Baseline Training
# Optimizer: Adam with learning rate 10^-3. Batch size: 200. Training duration: 10,000 gradient steps.
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

train_dataset = torch.utils.data.TensorDataset(torch.tensor(X_train), torch.tensor(Y_train))
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=200, shuffle=True, drop_last=True)

model.train()
step_count = 0
running = True
while step_count < 10000:
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        pred_y = model(batch_x)
        loss = criterion(pred_y, batch_y)
        loss.backward()
        optimizer.step()
        step_count += 1
        if step_count >= 10000:
            break

# Step 4: Baseline Evaluation
# Compute the L2 test loss over the test set trajectories for the baseline model, multiply by 10^9
model.eval()
with torch.no_grad():
    X_test_tensor = torch.tensor(X_test)
    Y_test_tensor = torch.tensor(Y_test)
    pred_test = model(X_test_tensor)
    # L2 test loss (mean squared error)
    test_loss = torch.mean((pred_test - Y_test_tensor) ** 2).item()

candidate_result = float(test_loss * 1e9)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))