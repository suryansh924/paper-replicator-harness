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

def two_body_dynamics(t, y):
    # y is [q1_x, q1_y, q2_x, q2_y, p1_x, p1_y, p2_x, p2_y]
    q1 = y[:2]
    q2 = y[2:4]
    p1 = y[4:6]
    p2 = y[6:8]
    
    q_diff = q1 - q2
    R_sq = np.sum(q_diff ** 2)
    R = np.sqrt(R_sq)
    
    p_cm = p1 + p2
    
    dq1_dt = p_cm / total_mass + p1 / mu
    dq2_dt = p_cm / total_mass + p2 / mu
    
    # Hamiltonian Equation 6:
    # H = ||p_CM||^2 / (m1 + m2) + (||p1||^2 + ||p2||^2) / (2\mu) + g * m1 * m2 / ||q1 - q2||^2
    # Wait, let's check the potential gradient:
    # V = g * m1 * m2 / ||q1 - q2||^2
    # dV/dq1 = g * m1 * m2 * (-2) / ||q1 - q2||^3 * (q1 - q2) / ||q1 - q2|| = -2 g m1 m2 (q1 - q2) / ||q1 - q2||^4
    # Wait, in the spec:
    # H = \frac{\|p_{CM}\|_2^2}{m_1+m_2} + \frac{\|p_1\|_2^2 + \|p_2\|_2^2}{2\mu} + g \frac{m_1 m_2}{\|q_1 - q_2\|_2^2}
    # Let's verify the derivative of V w.r.t q1:
    # V(q1, q2) = g m1 m2 / ( ||q1 - q2||^2 )
    # Let D = ||q1 - q2||^2. V = g m1 m2 D^{-1}.
    # dV/dq1 = (dV/dD) * (dD/dq1) = (- g m1 m2 D^{-2}) * (2 (q1 - q2)) = - 2 g m1 m2 (q1 - q2) / ||q1 - q2||^4.
    # Therefore dp1/dt = - dH/dq1 = - dV/dq1 = 2 g m1 m2 (q1 - q2) / ||q1 - q2||^4.
    # Let's check my previous code: dV_dq1 = -2.0 * g * m1 * m2 * q_diff / (R_sq ** 2) -> wait! R_sq is ||q1 - q2||^2, so R_sq ** 2 is ||q1 - q2||^4. That's correct.
    # But wait, what about dq/dt = dH/dp?
    # H = p_cm^2 / (m1+m2) + (p1^2 + p2^2)/(2\mu) + ...
    # p_cm = p1 + p2 => p_cm^2 = (p1+p2)^2 = p1^2 + p2^2 + 2 p1.p2
    # d(p_cm^2)/dp1 = 2 p_cm. So dH/dp1 = 2 p_cm / (m1+m2) + 2 p1 / (2\mu) = 2 p_cm / (m1+m2) + p1 / mu.
    # Wait! Look at dq1_dt in my previous code: p_cm / total_mass + p1 / mu. That's missing a factor of 2 on the first term!
    # Let's re-verify: H = ||p_cm||^2 / (m1+m2) + ...
    # Let x = p_cm = p1 + p2. ||x||^2 = x . x = sum(x_i^2).
    # d/dp1 ( ||p_cm||^2 ) = 2 p_cm.
    # So dH/dp1 = 2 p_cm / (m1 + m2) + p1 / mu.
    # Similarly, dH/dp2 = 2 p_cm / (m1 + m2) + p2 / mu.
    # In my previous code, I wrote dq1_dt = p_cm / total_mass + p1 / mu (missing the factor 2 on p_cm!). That was a bug!
    
    dV_dq1 = -2.0 * g * m1 * m2 * q_diff / (R_sq ** 2)
    dV_dq2 = 2.0 * g * m1 * m2 * q_diff / (R_sq ** 2)
    
    dq1_dt = 2.0 * p_cm / total_mass + p1 / mu
    dq2_dt = 2.0 * p_cm / total_mass + p2 / mu
    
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
    r = np.random.uniform(0.5, 1.5)
    q1_0 = np.array([-r / 2.0, 0.0])
    q2_0 = np.array([r / 2.0, 0.0])
    
    omega = 2.0 * np.sqrt(g * m2) / (r ** 2)
    
    v1_0 = np.array([0.0, -omega * r / 2.0])
    v2_0 = np.array([0.0, omega * r / 2.0])
    
    p1_0 = mu * v1_0
    p2_0 = mu * v2_0
    
    y0 = np.concatenate([q1_0, q2_0, p1_0, p2_0])
    
    sigma = np.sqrt(0.05)
    y0[4:] += np.random.normal(0, sigma, size=4)
    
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
    
    sol = scipy.integrate.solve_ivp(
        two_body_dynamics, 
        [t_eval[0], t_eval[-1]], 
        y0, 
        t_eval=t_eval, 
        rtol=1e-9, 
        atol=1e-9
    )
    
    if sol.success and sol.y.shape[1] == num_observations:
        trajectories.append(sol.y.T)

trajectories = np.array(trajectories)

# Step 2: 80/20 train/test split over trajectories
n_traj = trajectories.shape[0]
n_train = int(0.8 * n_traj)
train_traj = trajectories[:n_train]
test_traj = trajectories[n_train:]

train_data = train_traj.reshape(-1, 8)
test_data = test_traj.reshape(-1, 8)

def compute_derivatives(data):
    q = data[..., :4]
    p = data[..., 4:]
    q1 = q[..., :2]
    q2 = q[..., 2:]
    p1 = p[..., :2]
    p2 = p[..., 2:]
    
    p_cm = p1 + p2
    dq1 = 2.0 * p_cm / total_mass + p1 / mu
    dq2 = 2.0 * p_cm / total_mass + p2 / mu
    dq = np.concatenate([dq1, dq2], axis=-1)
    
    q_diff = q1 - q2
    R_sq = np.sum(q_diff ** 2, axis=-1, keepdims=True)
    dV_dq1 = -2.0 * g * m1 * m2 * q_diff / (R_sq ** 2)
    dV_dq2 = 2.0 * g * m1 * m2 * q_diff / (R_sq ** 2)
    
    dp1 = -dV_dq1
    dp2 = -dV_dq2
    dp = np.concatenate([dp1, dp2], axis=-1)
    
    return np.concatenate([dq, dp], axis=-1)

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
def hnn_loss(model, x, target_derivs):
    x = x.clone().detach().requires_grad_(True)
    H = model(x)
    
    grads = torch.autograd.grad(
        outputs=H, 
        inputs=x, 
        grad_outputs=torch.ones_like(H), 
        create_graph=True, 
        retain_graph=True
    )[0]
    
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