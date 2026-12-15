import json
import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Data Simulator
# Hamiltonian: H = 0.5 * k * q^2 + p^2 / (2 * m), with k = 1, m = 1.
# Equations of motion: dq/dt = p / m = p, dp/dt = -k * q = -q.
k = 1.0
m = 1.0

def true_dynamics(t, state):
    q, p = state
    return [p / m, -k * q]

def generate_trajectories(num_traj=25, num_obs=30, dt=0.1):
    trajectories = []
    # Sample initial energies uniformly in [0.2, 1]
    # H = 0.5 * q_0^2 + 0.5 * p_0^2 = E => q_0^2 + p_0^2 = 2E
    energies = np.random.uniform(0.2, 1.0, size=num_traj)
    
    for E in energies:
        # Sample random angle
        theta = np.random.uniform(0, 2 * np.pi)
        r = np.sqrt(2 * E)
        q0 = r * np.cos(theta)
        p0 = r * np.sin(theta)
        
        t_span = (0, (num_obs - 1) * dt)
        t_eval = np.linspace(0, (num_obs - 1) * dt, num_obs)
        
        sol = solve_ivp(true_dynamics, t_span, [q0, p0], t_eval=t_eval, rtol=1e-9, atol=1e-9)
        q = sol.y[0]
        p = sol.y[1]
        
        # Add Gaussian noise with variance \sigma^2 = 0.1 (stddev = \sqrt{0.1})
        noise_std = np.sqrt(0.1)
        q_noisy = q + np.random.normal(0, noise_std, size=q.shape)
        p_noisy = p + np.random.normal(0, noise_std, size=p.shape)
        
        # True derivatives (dq/dt = p, dp/dt = -q)
        dq_dt = p
        dp_dt = -q
        
        trajectories.append({
            'q': q_noisy,
            'p': p_noisy,
            'dq_dt': dq_dt,
            'dp_dt': dp_dt,
            'q_true': q,
            'p_true': p
        })
        
    return trajectories

train_trajectories = generate_trajectories(num_traj=25, num_obs=30)

# Prepare dataset tensors for training baseline model
# Baseline NN maps input (q, p) directly to (\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})
X_list = []
Y_list = []
for traj in train_trajectories:
    for i in range(len(traj['q'])):
        X_list.append([traj['q'][i], traj['p'][i]])
        Y_list.append([traj['dq_dt'][i], traj['dp_dt'][i]])

X_train = torch.tensor(X_list, dtype=torch.float32)
Y_train = torch.tensor(Y_list, dtype=torch.float32)

# Step 2: Baseline Model Architecture
# 3 fully-connected layers, 200 hidden units, tanh activations.
class BaselineNN(nn.Module):
    def __init__(self):
        super(BaselineNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 2)
        )
        
    def forward(self, x):
        return self.net(x)

baseline_model = BaselineNN()

# Step 3: Baseline Training Loop
# Optimizer: Adam with learning rate 10^{-3}
# Batch size: Total number of training examples (full batch)
# Weight decay: 10^{-4}
# Epochs / Gradient steps: 2000 gradient steps
optimizer = optim.Adam(baseline_model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.MSELoss()

baseline_model.train()
for step in range(2000):
    optimizer.zero_grad()
    predictions = baseline_model(X_train)
    loss = criterion(predictions, Y_train)
    loss.backward()
    optimizer.step()

# Step 4: Integration & Energy Metric Evaluation
# Integrate baseline model starting from a random test point using RK4 (solve_ivp, rtol=10^{-9})
# Generate a test point
test_E = np.random.uniform(0.2, 1.0)
test_theta = np.random.uniform(0, 2 * np.pi)
q_test_0 = np.sqrt(2 * test_E) * np.cos(test_theta)
p_test_0 = np.sqrt(2 * test_E) * np.sin(test_theta)

t_span = (0, 2.9) # 30 observations spaced by dt=0.1 means max t = 2.9
t_eval = np.linspace(0, 2.9, 30)

def baseline_dynamics(t, state):
    baseline_model.eval()
    state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        deriv = baseline_model(state_tensor).numpy().squeeze(0)
    return [float(deriv[0]), float(deriv[1])]

sol_test = solve_ivp(baseline_dynamics, t_span, [q_test_0, p_test_0], t_eval=t_eval, rtol=1e-9, atol=1e-9)
q_pred = sol_test.y[0]
p_pred = sol_test.y[1]

# Compute true total energies and predicted total energies over the integrated trajectory
# H = 0.5 * q^2 + 0.5 * p^2
true_energies = 0.5 * (q_pred**2) + 0.5 * (p_pred**2)

# Wait, what is the "true" energy to compare against? 
# The true energy of the ideal mass-spring system is conserved at the initial energy E = 0.5 * q_0^2 + 0.5 * p_0^2
# Or is it computed per time step against the true trajectory from the same initial condition?
# Let's check the spec: "Compute the Mean Squared Error (MSE) between the true and predicted total energies over the integrated trajectory."
# Since it's an ideal mass-spring system, true total energy is constant E_init = 0.5 * q_test_0^2 + 0.5 * p_test_0^2 across all time steps,
# or we can simulate the true trajectory from (q_test_0, p_test_0). For an ideal mass-spring, true energy is strictly constant.
# Let's compute the true trajectory using true_dynamics to be completely rigorous and match any potential phase drift comparison:
sol_true_test = solve_ivp(true_dynamics, t_span, [q_test_0, p_test_0], t_eval=t_eval, rtol=1e-9, atol=1e-9)
q_true_traj = sol_true_test.y[0]
p_true_traj = sol_true_test.y[1]
true_energies_traj = 0.5 * (q_true_traj**2) + 0.5 * (p_true_traj**2)

pred_energies_traj = 0.5 * (q_pred**2) + 0.5 * (p_pred**2)

mse_energy = np.mean((true_energies_traj - pred_energies_traj)**2)

# Multiply by 10^3
candidate_result = float(mse_energy * (10**3))

# Step 5: Candidate Result Generation
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))