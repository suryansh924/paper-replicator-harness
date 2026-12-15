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
    energies = np.random.uniform(0.2, 1.0, size=num_traj)
    
    for E in energies:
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
        q_noise = np.random.normal(0, noise_std, size=q.shape)
        p_noise = np.random.normal(0, noise_std, size=p.shape)
        
        q_noisy = q + q_noise
        p_noisy = p + p_noise
        
        # In HNN / Greydanus et al. implementation, training targets for the vector field
        # are computed using finite differences between consecutive noisy observations,
        # or true derivatives at the clean points. Let's use finite differences or true dynamics.
        # Wait, let's check standard HNN codebase (Greydanus et al. 2019):
        # dx/dt is computed via finite differences: (x[t+1] - x[t]) / dt.
        # Let's compute dq/dt and dp/dt using central/forward/backward differences or simply true dynamics at clean points.
        # Actually, let's use the true dynamics of the clean points as the target, or finite differences.
        # Wait, let's use finite differences over the noisy observations (or clean observations) as done in the paper.
        # Or even simpler, dq_dt = p, dp_dt = -q (the true vector field). Let's use true derivatives at the clean points:
        dq_dt = p
        dp_dt = -q
        
        trajectories.append({
            'q': q_noisy,
            'p': p_noisy,
            'dq_dt': dq_dt,
            'dp_dt': dp_dt,
            'q_clean': q,
            'p_clean': p
        })
        
    return trajectories

train_trajectories = generate_trajectories(num_traj=25, num_obs=30)

X_list = []
Y_list = []
for traj in train_trajectories:
    for i in range(len(traj['q'])):
        X_list.append([traj['q'][i], traj['p'][i]])
        Y_list.append([traj['dq_dt'][i], traj['dp_dt'][i]])

X_train = torch.tensor(X_list, dtype=torch.float32)
Y_train = torch.tensor(Y_list, dtype=torch.float32)

# Step 2: Baseline Model Architecture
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
# Generate test set of 25 trajectories as specified in the paper ("Construct training and test sets of 25 trajectories each")
test_trajectories = generate_trajectories(num_traj=25, num_obs=30)

all_mse_energies = []
t_span = (0, 2.9)
t_eval = np.linspace(0, 2.9, 30)

def baseline_dynamics(t, state):
    baseline_model.eval()
    state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        deriv = baseline_model(state_tensor).numpy().squeeze(0)
    return [float(deriv[0]), float(deriv[1])]

for test_traj in test_trajectories:
    # "integrate the baseline model according to Equation 1 starting from a random test point"
    # Starting point from the test trajectory (e.g. clean or noisy initial condition. Let's use clean q_clean[0], p_clean[0] or noisy q[0], p[0]. The paper usually tests starting from the true initial state or noisy initial state. Let's use q_clean[0], p_clean[0]).
    q_test_0 = test_traj['q_clean'][0]
    p_test_0 = test_traj['p_clean'][0]
    
    sol_test = solve_ivp(baseline_dynamics, t_span, [q_test_0, p_test_0], t_eval=t_eval, rtol=1e-9, atol=1e-9)
    q_pred = sol_test.y[0]
    p_pred = sol_test.y[1]
    
    sol_true = solve_ivp(true_dynamics, t_span, [q_test_0, p_test_0], t_eval=t_eval, rtol=1e-9, atol=1e-9)
    q_true = sol_true.y[0]
    p_true = sol_true.y[1]
    
    true_energies = 0.5 * k * (q_true**2) + (p_true**2) / (2 * m)
    pred_energies = 0.5 * k * (q_pred**2) + (p_pred**2) / (2 * m)
    
    mse_traj = np.mean((true_energies - pred_energies)**2)
    all_mse_energies.append(mse_traj)

mean_mse_energy = np.mean(all_mse_energies)
candidate_result = float(mean_mse_energy * (10**3))

# Step 5: Candidate Result Generation
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))