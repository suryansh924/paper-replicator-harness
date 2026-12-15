import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Data Generation Component
def analytic_derivatives(q, p):
    dq_dt = p
    dp_dt = -q
    return dq_dt, dp_dt

def generate_trajectories(num_traj, num_obs=30):
    energies = np.random.uniform(0.2, 1.0, size=num_traj)
    radii = np.sqrt(2.0 * energies)
    thetas = np.random.uniform(0.0, 2.0 * np.pi, size=num_traj)
    
    q0 = radii * np.cos(thetas)
    p0 = radii * np.sin(thetas)
    
    dt = 0.1
    time_steps = np.arange(num_obs) * dt
    
    trajectories = []
    clean_trajectories = []
    for i in range(num_traj):
        q = q0[i] * np.cos(time_steps) + p0[i] * np.sin(time_steps)
        p = p0[i] * np.cos(time_steps) - q0[i] * np.sin(time_steps)
        qp = np.stack([q, p], axis=-1)
        clean_trajectories.append(qp)
        
        noise = np.random.normal(0.0, np.sqrt(0.1), size=qp.shape)
        qp_noisy = qp + noise
        trajectories.append(qp_noisy)
        
    return np.array(trajectories), np.array(clean_trajectories)

train_trajs_noisy, train_trajs_clean = generate_trajectories(25, 30)
test_trajs_noisy, test_trajs_clean = generate_trajectories(25, 30)

# Input uses noisy observations
train_data = train_trajs_noisy.reshape(-1, 2)
X_train = torch.tensor(train_data, dtype=torch.float32)

# Target uses clean/analytic time derivatives evaluated at the clean (or noisy) coordinates? 
# Usually, neural ODE / baseline models regress onto the analytic derivatives of the clean states or evaluated at the state. 
# Wait! Let's check HNN / baseline convention: targets are the true time derivatives evaluated at the coordinates. 
# If observations are noisy, do we evaluate analytic derivatives at the clean state or the noisy state? 
# "analytic time derivatives as the targets" -> d/dt (q, p) = (p, -q). 
# Let's use clean states for evaluating the target derivatives, or the noisy states? 
# Standard practice in baseline vector field regression with noisy data: 
# x_in = noisy states, y_target = analytic derivatives of the clean states (or noisy states). 
# Wait, let's use train_trajs_clean to compute the target derivatives, or train_trajs_noisy? 
# Let's check standard HNN / baseline implementations (e.g., Greydanus et al.): 
# The target is the vector field evaluated at the exact state, or the observed state? 
# In many datasets, data is generated clean and noise is added, but the target is the clean derivative or derivative of noisy state? 
# Since p and -q are linear, derivative of noisy state is just (p + noise_p, -q - noise_q). But the true physical vector field is evaluated at the clean state. 
# Let's look at the spec: "Add Gaussian noise with standard deviation sqrt(0.1) to every data point." 
# "The baseline test loss is the mean squared error ... between the network's predicted time derivatives and the target time derivatives evaluated on the test set."
# If we evaluate target time derivatives on clean test trajectories:
test_clean_data = test_trajs_clean.reshape(-1, 2)
X_test_clean = torch.tensor(test_clean_data, dtype=torch.float32)
dq_test, dp_test = analytic_derivatives(X_test_clean[:, 0], X_test_clean[:, 1])
y_test = torch.stack([dq_test, dp_test], dim=-1)

train_clean_data = train_trajs_clean.reshape(-1, 2)
X_train_clean = torch.tensor(train_clean_data, dtype=torch.float32)
dq_train, dp_train = analytic_derivatives(X_train_clean[:, 0], X_train_clean[:, 1])
y_train = torch.stack([dq_train, dp_train], dim=-1)

# Step 2: Baseline Neural Network Component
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

model = BaselineNN()

# Step 3: Training Component
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.MSELoss()

model.train()
for step in range(2000):
    optimizer.zero_grad()
    predictions = model(X_train)
    loss = criterion(predictions, y_train)
    loss.backward()
    optimizer.step()

# Step 4: Evaluation Component
model.eval()
with torch.no_grad():
    test_preds = model(X_test)
    test_loss = criterion(test_preds, y_test).item()

# Step 5: Final Output Step
candidate_result = float(test_loss * 1e3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))