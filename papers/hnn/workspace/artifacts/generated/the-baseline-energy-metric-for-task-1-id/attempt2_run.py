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
        q_noisy = q + np.random.normal(0, noise_std, size=q.shape)
        p_noisy = p + np.random.normal(0, noise_std, size=p.shape)
        
        # Note on regression targets:
        # In HNN literature (e.g. Greydanus et al., 2019), baseline neural networks
        # are typically trained on the noisy observations themselves or the finite differences / true derivatives.
        # However, let's use the noisy q and p for computing the input features, and training targets
        # derived from the noisy data or true dynamics. Specifically, the baseline predicts vector field at noisy states.
        # Let's check how derivatives are formed: if inputs are noisy (q_noisy, p_noisy),
        # what are the training targets for dq/dt and dp/dt?
        # Usually, dq/dt_true = p_noisy, dp/dt_true = -q_noisy based on the equations of motion evaluated at the noisy point,
        # or finite differences over the trajectory. Let's use the true vector field at the noisy states:
        # dq/dt = p_noisy, dp/dt = -q_noisy.
        dq_dt = p_noisy
        dp_dt = -q_noisy
        
        trajectories.append({
            'q': q_noisy,
            'p': p_noisy,
            'dq_dt': dq_dt,
            'dp_dt': dp_dt,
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
# To evaluate, pick a test point from the test set or generate a new test trajectory.
# The spec says: "integrate the baseline model according to Equation 1 starting from a random test point using the fourth-order Runge-Kutta integrator in scipy.integrate.solve_ivp with error tolerance set to 10^{-9}."
# "Compute the Mean Squared Error (MSE) between the true and predicted total energies over the integrated trajectory. Multiply the resulting value by 10^3."

# Let's generate a test trajectory (or test point) following the exact test set generation procedure: 25 test trajectories, let's pick the first one or a random test point.
test_trajectories = generate_trajectories(num_traj=1, num_obs=30)
test_traj = test_trajectories[0]
q_test_0 = test_traj['q'][0]
p_test_0 = test_traj['p'][0]

t_span = (0, 2.9)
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

# True trajectory from the same initial condition (without noise for true energy, or with the true dynamics)
sol_true = solve_ivp(true_dynamics, t_span, [q_test_0, p_test_0], t_eval=t_eval, rtol=1e-9, atol=1e-9)
q_true = sol_true.y[0]
p_true = sol_true.y[1]

true_energies = 0.5 * k * (q_true**2) + (p_true**2) / (2 * m)
pred_energies = 0.5 * k * (q_pred**2) + (p_pred**2) / (2 * m)

mse_energy = np.mean((true_energies - pred_energies)**2)
candidate_result = float(mse_energy * (10**3))

# Step 5: Candidate Result Generation
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))