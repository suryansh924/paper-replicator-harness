import json
import numpy as np
import scipy.integrate
import torch
import torch.nn as nn

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: System & Data Generation (Task 4: Two-Body Problem)
m1 = 1.0
m2 = 1.0
g = 1.0
mu = (m1 * m2) / (m1 + m2)
total_mass = m1 + m2

def hamiltonian_true(q, p):
    # q: shape (..., 4), [q1_x, q1_y, q2_x, q2_y]
    # p: shape (..., 4), [p1_x, p1_y, p2_x, p2_y]
    q1 = q[..., :2]
    q2 = q[..., 2:]
    p1 = p[..., :2]
    p2 = p[..., 2:]
    
    # Center of mass momentum
    p_cm = p1 + p2
    
    q_diff = q1 - q2
    dist_sq = torch.sum(q_diff ** 2, dim=-1, keepdim=True)
    
    term1 = torch.sum(p_cm ** 2, dim=-1, keepdim=True) / total_mass
    term2 = (torch.sum(p1 ** 2, dim=-1, keepdim=True) + torch.sum(p2 ** 2, dim=-1, keepdim=True)) / (2 * mu)
    term3 = g * (m1 * m2) / dist_sq
    
    H = term1 + term2 + term3
    return H.squeeze(-1)

def two_body_dynamics(t, y):
    # y is [q1_x, q1_y, q2_x, q2_y, p1_x, p1_y, p2_x, p2_y]
    q = y[:4]
    p = y[4:]
    
    q1 = q[:2]
    q2 = q[2:]
    p1 = p[:2]
    p2 = p[4:]
    
    q_diff = q1 - q2
    dist = np.linalg.norm(q_diff)
    dist_cube = dist ** 3
    
    # Hamilton's equations: dq/dt = dH/dp, dp/dt = -dH/dq
    # H = (p_cm^2)/M + (p1^2 + p2^2)/(2mu) + g m1 m2 / ||q1 - q2||^2
    # Wait! Spec says: H = ... + g m1 m2 / ||q1 - q2||^2
    # Let's check gradient of potential V = g m1 m2 / ||q1 - q2||^2 with respect to q1:
    # d/dq1 ( ||q1 - q2||^{-2} ) = -2 (q1 - q2) / ||q1 - q2||^4
    # Let's write out exact derivatives for scipy ODE:
    
    p_cm = p1 + p2
    
    # dq1/dt = p_cm / total_mass + p1 / mu
    dq1_dt = p_cm / total_mass + p1 / mu
    # dq2/dt = p_cm / total_mass + p2 / mu
    dq2_dt = p_cm / total_mass + p2 / mu
    
    # dV/dq1 = g * m1 * m2 * (-2) * (q1 - q2) / (||q1 - q2||^4) ? Wait, spec equation says:
    # H = ... + g m1 m2 / ||q1 - q2||^2
    # Let's be very careful. ||q1 - q2||^2 = (q1_x - q2_x)^2 + (q1_y - q2_y)^2 = R^2
    # V = g m1 m2 / R^2
    # dV/dq1 = -2 g m1 m2 (q1 - q2) / R^4
    # dp1/dt = - dH/dq1 = - dV/dq1 = 2 g m1 m2 (q1 - q2) / R^4
    # dp2/dt = - dH/dq2 = - dV/dq2 = 2 g m1 m2 (q2 - q1) / R^4
    
    R_sq = np.sum(q_diff ** 2)
    dV_dq1 = -2.0 * g * m1 * m2 * q_diff / (R_sq ** 2)
    dV_dq2 = 2.0 * g * m1 * m2 * q_diff / (R_sq ** 2)
    
    dp1_dt = -dV_dq1
    dp2_dt = -dV_dq2
    
    return np.concatenate([dq1_dt, dq2_dt, dp1_dt, dp2_dt])

# Generate 200 trajectories of 50 observations each
num_trajectories = 200
num_observations = 50
dt = 0.05
t_eval = np.arange(num_observations) * dt

trajectories = []

for i in range(num_trajectories):
    # Radius r in [0.5, 1.5]
    r = np.random.uniform(0.5, 1.5)
    # Circular orbit velocity for two body
    # For circular orbit around CM, ||q1 - q2|| = r.
    # Let q1 = [-r/2, 0], q2 = [r/2, 0]
    q1_0 = np.array([-r / 2.0, 0.0])
    q2_0 = np.array([r / 2.0, 0.0])
    
    # Gravitational force magnitude for circular orbit:
    # F = g m1 m2 / r^2 (Wait, if potential is g m1 m2 / ||q1-q2||^2, force is - dV/dr = 2 g m1 m2 / r^3)
    # Let's check force from V = g m1 m2 / r^2: F_potential = - d/dr (g m1 m2 / r^2) = 2 g m1 m2 / r^3.
    # Centripetal force for particle 1 around CM: m1 v^2 / (r/2) = ... or use standard orbital mechanics from Hamiltonian equations.
    # Let's derive velocity directly from Hamilton's equations for circular orbit (dq/dt = dH/dp):
    # p1 = mu * (dq1/dt - p_cm/total_mass)... 
    # Actually, simpler: initialize positions, and find velocities such that it's a circular orbit, or just use standard equations.
    # Spec says: "perfectly circular orbit velocities plus Gaussian noise scaled by sigma^2 = 0.05."
    # For V = alpha / r^2, let's find circular velocity. 
    # Acceleration of q1: dp1/dt = mu * d2q1/dt2 = -dV/dq1 = -2 g m1 m2 (q1 - q2) / r^4.
    # Since q1 - q2 = -r_vec, let's use the exact equations of motion:
    # v_circ = sqrt( 2 * g * m1 * m2 / (mu * r^3) ) * (r / 2) ... let's compute precisely:
    # Let's set up circular velocities:
    # Center of mass zero, total momentum zero => p1 = -p2, p_cm = 0.
    # q1 = [-r/2, 0], q2 = [r/2, 0].
    # dq1/dt = p1 / mu => p1 = mu * dq1_dt.
    # For circular motion with angular velocity omega: q1(t) = [-r/2 cos(omega t), -r/2 sin(omega t)] ...
    # Let's compute omega:
    # Equations of motion: m1 d2q1/dt2 = -dV/dq1 = -2 g m1 m2 (q1 - q2) / ||q1-q2||^4.
    # With q1 - q2 = [-r, 0], dV/dq1 = 2 g m1 m2 [-r, 0] / r^4 = -2 g m1 m2 [1/r^3, 0].
    # So m1 d2q1_x/dt2 = 2 g m1 m2 / r^3 => acceleration a = 2 g m2 / r^3.
    # For circular motion, a = omega^2 * (r/2). Thus omega^2 * (r/2) = 2 g m2 / r^3 => omega^2 = 4 g m2 / r^4 => omega = 2 sqrt(g m2) / r^2.
    omega = 2.0 * np.sqrt(g * m2) / (r ** 2)
    
    # Velocity of q1 in circular orbit: tangential velocity. Position q1 relative to CM is [-r/2, 0].
    # Velocity vector perpendicular to position: [0, -omega * r/2] for q1, and [0, omega * r/2] for q2.
    v1_0 = np.array([0.0, -omega * r / 2.0])
    v2_0 = np.array([0.0, omega * r / 2.0])
    
    p1_0 = mu * v1_0
    p2_0 = mu * v2_0
    
    y0 = np.concatenate([q1_0, q2_0, p1_0, p2_0])
    
    # Add Gaussian noise to initial velocities/momenta or positions? 
    # Spec: "radius r in [0.5, 1.5], perfectly circular orbit velocities plus Gaussian noise scaled by sigma^2 = 0.05."
    # Noise on velocities (or momenta): noise ~ N(0, sigma^2), with sigma^2 = 0.05 (so sigma = sqrt(0.05)).
    sigma = np.sqrt(0.05)
    y0[4:] += np.random.normal(0, sigma, size=4)
    # Ensure zero total momentum and zero CM to strictly follow initialization rules:
    # "initialize with center of mass zero, total momentum zero"
    p1 = y0[4:6]
    p2 = y0[6:8]
    p_total = p1 + p2
    y0[4:6] -= p_total / 2.0
    y0[6:8] -= p_total / 2.0
    
    q1 = y0[0:2]
    q2 = y0[2:4]
    q_cm = (m1 * q1 + m2 * q2) / total_mass
    y0[0:2] -= q_cm
    y0[2:4] -= q_cm
    
    # Integrate using solve_ivp with tol=10^-9 (rtol=1e-9, atol=1e-9)
    sol = scipy.integrate.solve_ivp(
        two_body_dynamics, 
        [t_eval[0], t_eval[-1]], 
        y0, 
        t_eval=t_eval, 
        rtol=1e-9, 
        atol=1e-9
    )
    
    if sol.success and sol.y.shape[1] == num_observations:
        trajectories.append(sol.y.T) # shape (50, 8)

trajectories = np.array(trajectories) # (N_traj, 50, 8)

# Step 2: 80/20 train/test split over trajectories
n_traj = trajectories.shape[0]
n_train = int(0.8 * n_traj)
train_traj = trajectories[:n_train]
test_traj = trajectories[n_train:]

# Flatten trajectories into samples (each transition or each state? 
# Spec: "total train samples = 8000" -> 160 trajectories * 50 observations = 8000 samples).
# Wait, let's check input format for HNN: input dimension is 8 (four (q, p) pairs).
train_data = train_traj.reshape(-1, 8) # (8000, 8)
test_data = test_traj.reshape(-1, 8)

# We also need target time derivatives (dq/dt, dp/dt) for the loss function (Equation 3).
def compute_derivatives(data):
    # data: shape (..., 8) -> q (4), p (4)
    q = data[..., :4]
    p = data[..., 4:]
    q1 = q[..., :2]
    q2 = q[..., 2:]
    p1 = p[..., :2]
    p2 = p[..., 2:]
    
    p_cm = p1 + p2
    dq1 = p_cm / total_mass + p1 / mu
    dq2 = p_cm / total_mass + p2 / mu
    dq = np.concatenate([dq1, dq2], axis=-1)
    
    q_diff = q1 - q2
    R_sq = np.sum(q_diff ** 2, axis=-1, keepdims=True)
    dV_dq1 = -2.0 * g * m1 * m2 * q_diff / (R_sq ** 2)
    dV_dq2 = 2.0 * g * m1 * m2 * q_diff / (R_sq ** 2)
    
    dp1 = -dV_dq1
    dp2 = -dV_dq2
    dp = np.concatenate([dp1, dp2], axis=-1)
    
    return np.concatenate([dq, dp], axis=-1) # target derivatives (dq/dt, dp/dt)

train_targets = compute_derivatives(train_data)
test_targets = compute_derivatives(test_data)

# Step 3: Model Architecture
class HNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 1)
        )
        
    def forward(self, x):
        return self.net(x)

model = HNN()

# Step 4: Custom HNN loss function (Equation 3)
# L_HNN = || dH_theta / dp - dq/dt ||^2 + || dH_theta / dq + dp/dt ||^2
# Note: input x is [q, p] of dimension 8.
# dH/dp corresponds to gradients w.r.t second half of inputs (indices 4:8).
# dH/dq corresponds to gradients w.r.t first half of inputs (indices 0:4).
def hnn_loss(model, x, target_derivs):
    # x: tensor of shape (batch_size, 8), requires_grad=True
    x = x.clone().detach().requires_grad_(True)
    H = model(x)
    
    # Compute gradients of H w.r.t x
    grads = torch.autograd.grad(
        outputs=H, 
        inputs=x, 
        grad_outputs=torch.ones_like(H), 
        create_graph=True, 
        retain_graph=True
    )[0] # shape (batch_size, 8)
    
    dq_theta = grads[..., :4]  # dH / dq
    dp_theta = grads[..., cur_indices if 'cur_indices' in locals() else slice(4, 8)] # dH / dp
    
    target_dq = target_derivs[..., :4]
    target_dp = target_derivs[..., 4:]
    
    # Equation 3:
    # dq/dt = dH/dp => loss term is || dH/dp - dq/dt ||^2
    # dp/dt = -dH/dq => dH/dq + dp/dt = 0 => loss term is || dH/dq + dp/dt ||^2
    
    loss_p = torch.sum((dp_theta - target_dq) ** 2) / x.shape[0] # wait, dq/dt corresponds to dH/dp!
    # Let's double check Hamilton's equations:
    # dq/dt = + dH/dp  =>  (dH/dp - dq/dt) = 0
    # dp/dt = - dH/dq  =>  (dH/dq + dp/dt) = 0
    # grads[..., :4] is dH/dq. grads[..., 4:] is dH/dp.
    
    dH_dq = grads[..., :4]
    dH_dp = grads[..., 4:]
    
    target_dq_dt = target_derivs[..., :4]
    target_dp_dt = target_derivs[..., 4:]
    
    term1 = dH_dp - target_dq_dt
    term2 = dH_dq + target_dp_dt
    
    loss = torch.mean(term1 ** 2) + torch.mean(term2 ** 2)
    return loss

# Step 5: Training Procedure
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
train_x = torch.tensor(train_data, dtype=torch.float32)
train_y = torch.tensor(train_targets, dtype=torch.float32)

batch_size = 200
num_steps = 10000

model.train()
for step in range(num_steps):
    # Sample batch
    indices = torch.randint(0, train_x.shape[0], (batch_size,))
    xb = train_x[indices]
    yb = train_y[indices]
    
    optimizer.zero_grad()
    loss = hnn_loss(model, xb, yb)
    loss.backward()
    optimizer.step()

# Step 6: Evaluation Metric (HNN Test Loss)
model.eval()
test_x = torch.tensor(test_data, dtype=torch.float32)
test_y = torch.tensor(test_targets, dtype=torch.float32)

with torch.no_grad():
    # To compute test loss over test set without accumulating graph memory
    # We can evaluate hnn_loss with create_graph=False or just compute gradients once
    pass

# Compute test loss explicitly with graph enabled for gradients
test_x.requires_grad_(True)
H_test = model(test_x)
test_grads = torch.autograd.grad(
    outputs=H_test,
    inputs=test_x,
    grad_outputs=torch.ones_like(H_test),
    create_graph=False
)[0]

dH_dq_test = test_grads[..., :4]
dH_dp_test = test_grads[..., 4:]
target_dq_test = test_y[..., :4]
target_dp_test = test_y[..., 4:]

term1_test = dH_dp_test - target_dq_test
term2_test = dH_dq_test + target_dp_test
test_loss = torch.mean(term1_test ** 2) + torch.mean(term2_test ** 2)

candidate_result = float(test_loss.item() * 1e9)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))