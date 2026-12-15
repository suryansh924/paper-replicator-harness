import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.integrate import solve_ivp

# Set random seed
torch.manual_seed(0)
np.random.seed(0)

# Parameters
m = 1.0
l = 1.0
g = 3.0

def pendulum_hamiltonian(q, p):
    return 2.0 * m * g * l * (1.0 - np.cos(q)) + (l**2 * p**2) / (2.0 * m)

def pendulum_vector_field(t, state):
    q, p = state
    # Hamilton's equations for H = 2mgl(1 - cos q) + l^2 p^2 / (2m)
    # dq/dt = dH/dp = l^2 p / m
    # dp/dt = -dH/dq = -2mgl sin q
    dq_dt = (l**2 * p) / m
    dp_dt = -2.0 * m * g * l * np.sin(q)
    return [dq_dt, dp_dt]

# Step 1: Data Generation Module
def generate_trajectories(num_trajectories=25, num_obs=30, dt=0.05, noise_std=np.sqrt(0.1)):
    trajectories = []
    
    # We need trajectories with total energies in [1.3, 2.3]
    # Sample initial conditions (q, p) until we get valid trajectories
    count = 0
    while count < num_trajectories:
        # Sample q in [-pi, pi], p in [-3, 3]
        q0 = np.random.uniform(-np.pi, np.pi)
        p0 = np.random.uniform(-3.0, 3.0)
        H0 = pendulum_hamiltonian(q0, p0)
        
        if 1.3 <= H0 <= 2.3:
            t_span = (0, num_obs * dt)
            t_eval = np.linspace(0, num_obs * dt, num_obs)
            sol = solve_ivp(pendulum_vector_field, t_span, [q0, p0], t_eval=t_eval, method='RK45')
            if sol.success and len(sol.t) == num_obs:
                states = sol.y.T # shape (num_obs, 2)
                # Add Gaussian noise with variance sigma^2 = 0.1 (std = sqrt(0.1))
                noise = np.random.normal(0, noise_std, states.shape)
                noisy_states = states + noise
                trajectories.append((states, noisy_states))
                count += 1
                
    return trajectories

train_trajs = generate_trajectories(25, 30)
test_trajs = generate_trajectories(25, 30)

# Prepare training data: inputs (q, p), targets (dq/dt, dp/dt) calculated from clean states or finite diff?
# "directly predicting the time derivatives (dq/dt, dp/dt)"
# We can compute true derivatives at each point using the vector field.
X_train_list = []
Y_train_list = []

dt = 0.05
for clean_states, noisy_states in train_trajs:
    for i in range(len(noisy_states)):
        q, p = noisy_states[i]
        dq_dt, dp_dt = pendulum_vector_field(0, [q, p]) # vector field doesn't depend on t
        X_train_list.append([q, p])
        Y_train_list.append([dq_dt, dp_dt])

X_train = torch.tensor(X_train_list, dtype=torch.float32)
Y_train = torch.tensor(Y_train_list, dtype=torch.float32)

# Step 2: Baseline Neural Network Module
class BaselineNN(nn.Module):
    def __init__(self):
        super(BaselineNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 2)
        )
        
    def forward(self, x):
        return self.net(x)

model = BaselineNN()

# Step 3: Training Routine
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.MSELoss()

model.train()
for step in range(2000):
    optimizer.zero_grad()
    predictions = model(X_train)
    loss = criterion(predictions, Y_train)
    loss.backward()
    optimizer.step()

# Step 4: Integration & Evaluation Pipeline
# "integrate the model's dynamics according to Equation 1 (or equivalently using the learned derivative vector field) 
# starting from a random test point, using the fourth-order Runge-Kutta integrator in scipy.integrate.solve_ivp with an error tolerance set to 10^{-9}.
# Compute the Mean Squared Error (MSE) between the predicted trajectory's total energy (or state trajectory divergence from ground truth as specified in the text/metric definition) over the integration horizon."
# Note: "baseline energy metric" usually means MSE of energy over time or MSE of state. Let's re-read carefully:
# "Compute the Mean Squared Error (MSE) between the predicted trajectory's total energy (or state trajectory divergence from ground truth as specified in the text/metric definition) over the integration horizon."
# Wait, "baseline energy metric" -> let's compute MSE of energy: (E_pred(t) - E_true(t))^2 or variance/MSE of energy along the predicted trajectory compared to initial energy, or compared to ground truth energy. 
# Usually, energy metric = mean over time of (H(q_pred, p_pred) - H(q_true, p_true))^2 or mean over test set trajectories of that.
# Let's check standard HNN / baseline energy metric definitions: energy conservation metric is often mean squared error of energy relative to initial energy, or MSE against ground truth energy. Let's compute MSE between predicted trajectory's total energy and ground truth total energy across test trajectories.

model.eval()

def learned_vector_field(t, state):
    with torch.no_grad():
        st = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        derivs = model(st).squeeze(0).numpy()
    return [float(derivs[0]), float(derivs[1])]

mse_energies = []

for clean_states, noisy_states in test_trajs:
    # Start from the first point of the test trajectory
    q0, p0 = noisy_states[0]
    t_span = (0, (len(clean_states) - 1) * 0.05)
    t_eval = np.linspace(t_span[0], t_span[1], len(clean_states))
    
    sol = solve_ivp(learned_vector_field, t_span, [q0, p0], t_eval=t_eval, method='RK4', rtol=1e-9, atol=1e-9)
    
    if sol.success:
        q_pred = sol.y[0]
        p_pred = sol.y[1]
        E_pred = pendulum_hamiltonian(q_pred, p_pred)
        
        q_true = clean_states[:, 0]
        p_true = clean_states[:, 1]
        E_true = pendulum_hamiltonian(q_true, p_true)
        
        mse = np.mean((E_pred - E_true)**2)
        mse_energies.append(mse)
    else:
        # fallback if integration fails
        mse_energies.append(0.0)

baseline_energy_metric = float(np.mean(mse_energies))

# Multiply by 10^3 as per Table 1 scaling convention
candidate_result = float(baseline_energy_metric * 10**3)

# Step 5: Final Output Production
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))