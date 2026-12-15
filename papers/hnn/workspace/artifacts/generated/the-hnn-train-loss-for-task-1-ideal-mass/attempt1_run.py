import json
import numpy as np
import torch
import torch.nn as nn

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Dataset Generator (Task 1: Ideal Mass-Spring)
# Hamiltonian: H = 0.5 * k * q^2 + 0.5 * p^2 / m, with k=1, m=1
# H = 0.5 * q^2 + 0.5 * p^2
# Energy E = 0.5 * (q^2 + p^2)
# We sample initial coordinates with total energies uniformly distributed in [0.2, 1].
# 25 training trajectories, 30 observations per trajectory.
# Observations are concatenation of (q, p), so shape per trajectory: (30, 2)
# Gaussian noise with standard deviation sigma = sqrt(0.1) added to every data point.

num_trajectories = 25
num_observations = 30
dt = 0.05  # Time step for integrating trajectories

# To generate trajectories of mass-spring system:
# q(t) = q0 * cos(t) + p0 * sin(t)
# p(t) = p0 * cos(t) - q0 * sin(t)
# Here m=1, k=1, so omega = sqrt(k/m) = 1.

train_data = []
for _ in range(num_trajectories):
    # Sample energy uniformly in [0.2, 1]
    E = np.random.uniform(0.2, 1.0)
    # Sample angle theta uniformly in [0, 2*pi]
    theta = np.random.uniform(0, 2 * np.pi)
    # q = sqrt(2E/k) * cos(theta), p = sqrt(2E*m) * sin(theta) since k=1, m=1:
    q0 = np.sqrt(2.0 * E) * np.cos(theta)
    p0 = np.sqrt(2.0 * E) * np.sin(theta)

    traj = []
    for step in range(num_observations):
        t = step * dt
        q = q0 * np.cos(t) + p0 * np.sin(t)
        p = p0 * np.cos(t) - q0 * np.sin(t)
        traj.append([q, p])
    traj = np.array(traj)  # shape (30, 2)
    train_data.append(traj)

train_data = np.array(train_data)  # shape (25, 30, 2)

# True time derivatives for the mass-spring system:
# dq/dt = p / m = p
# dp/dt = -k * q = -q
# Let's compute finite differences or analytical derivatives for the targets (dq/dt, dp/dt).
# Paper specifies HNN loss: L_HNN = || dH/dp - dq/dt ||_2^2 + || dH/dq + dp/dt ||_2^2
# Here dq/dt and dp/dt are the time derivatives of the states.
# For the ideal mass-spring system: dq/dt = p, dp/dt = -q.
# Let's compute dq/dt and dp/dt at each observation point.
# Alternatively, use central differences along the trajectory, or analytical derivatives since we know the true dynamics.
# Let's use analytical derivatives for the exact velocities: dq/dt = p, dp/dt = -q.
# Wait, let's check if the dataset points themselves have noise added.
# "Add Gaussian noise with standard deviation sigma^2 = 0.1 (or sigma = sqrt(0.1)) to every data point."
# Noise is added to (q, p). Should the derivatives be computed from the noisy data or analytical?
# Usually, target derivatives are either analytical or finite difference of noisy trajectories. 
# Let's check HNN standard implementation (Greydanus et al.):
# They use finite differences on the noisy trajectories for dq/dt and dp/dt, or analytical if known. 
# For mass-spring, dq/dt and dp/dt can be computed via central difference on the noisy trajectory:
# dq_dt[i] = (q[i+1] - q[i-1]) / (2*dt), etc. Or forward/backward differences at boundaries.
# Let's check standard HNN repo implementation for mass-spring:
# They generate clean trajectories, add noise, then compute finite differences (or use known derivatives).
# Actually, let's compute finite differences from the noisy trajectories as is standard in HNN codebase for general tasks, 
# or check if dq/dt = p_noisy, dp/dt = -q_noisy. Let's use finite differences on noisy trajectories to be fully faithful to data-driven HNN.

noise_sigma = np.sqrt(0.1)
noisy_train_data = train_data + np.random.normal(0, noise_sigma, train_data.shape)

# Compute finite differences for dq/dt and dp/dt
# shape of noisy_train_data: (25, 30, 2)
dq_dt = np.zeros_like(noisy_train_data[..., 0])
dp_dt = np.zeros_like(noisy_train_data[..., 1])

for i in range(num_trajectories):
    q_traj = noisy_train_data[i, :, 0]
    p_traj = noisy_train_data[i, :, 1]
    # Central differences for interior, forward/backward for ends
    dq_dt[i, 1:-1] = (q_traj[2:] - q_traj[:-2]) / (2 * dt)
    dq_dt[i, 0] = (q_traj[1] - q_traj[0]) / dt
    dq_dt[i, -1] = (q_traj[-1] - q_traj[-2]) / dt

    dp_dt[i, 1:-1] = (p_traj[2:] - p_traj[:-2]) / (2 * dt)
    dp_dt[i, 0] = (p_traj[1] - p_traj[0]) / dt
    dp_dt[i, -1] = (p_traj[-1] - p_traj[-2]) / dt

# Flatten all observations into full batch: 25 * 30 = 750 samples
inputs = noisy_train_data.reshape(-1, 2)  # (750, 2)
targets_dq_dt = dq_dt.reshape(-1, 1)      # (750, 1)
targets_dp_dt = dp_dt.reshape(-1, 1)      # (750, 1)

inputs_tensor = torch.tensor(inputs, dtype=torch.float32)
targets_dq_dt_tensor = torch.tensor(targets_dq_dt, dtype=torch.float32)
targets_dp_dt_tensor = torch.tensor(targets_dp_dt, dtype=torch.float32)


# Step 2: HNN Model
# 3 layers, 200 hidden units, tanh activations, mapping inputs (q, p) to a scalar H_theta(q, p).
class HNN(nn.Module):
    def __init__(self):
        super(HNN, self).__init__()
        self.fc1 = nn.Linear(2, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 1)
        self.activation = nn.Tanh()

    def forward(self, x):
        out = self.activation(self.fc1(x))
        out = self.activation(self.fc2(out))
        out = self.fc3(out)
        return out

model = HNN()


# Step 3: Loss Function and Autograd
# Symplectic gradient targets: dq/dt = dH/dp and dp/dt = -dH/dq.
# Loss function (Equation 3): L_HNN = || dH/dp - dq/dt ||_2^2 + || dH/dq + dp/dt ||_2^2.
def compute_loss(model, inputs, dq_dt_true, dp_dt_true):
    inputs.requires_grad_(True)
    H = model(inputs)
    
    # Compute gradients dH / d(q, p)
    grads = torch.autograd.grad(
        H, inputs, 
        grad_outputs=torch.ones_like(H), 
        create_graph=True, 
        retain_graph=True
    )[0]
    
    dH_dq = grads[:, 0:1]
    dH_dp = grads[:, 1:2]
    
    # Symplectic equations: dq/dt = dH/dp, dp/dt = -dH/dq
    # L_HNN = || dH/dp - dq/dt ||^2 + || dH/dq - (-dp/dt) ||^2 = || dH/dp - dq/dt ||^2 + || dH/dq + dp/dt ||^2
    diff_q = dH_dp - dq_dt_true
    diff_p = dH_dq + dp_dt_true
    
    loss = torch.sum(diff_q ** 2) + torch.sum(diff_p ** 2)
    # Note: Mean or sum? Equation 3 in HNN paper usually uses MSE or sum of squared errors. 
    # Let's check standard HNN implementation loss: torch.mean(diff_q**2 + diff_p**2) or sum?
    # Usually MSE loss is torch.mean((dH_dp - dq_dt)**2) + torch.mean((dH_dq + dp_dt)**2) or sum divided by batch size.
    # Let's use mean (MSE) as standard for neural network loss functions.
    loss = torch.mean(diff_q ** 2) + torch.mean(diff_p ** 2)
    return loss


# Step 4: Trainer
# Optimizer: Adam with learning rate 10^-3.
# Weight decay: 10^-4.
# Batch size: Total number of examples in the training set (full batch = 750).
# Training duration: 2000 gradient steps.

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

model.train()
for step in range(2000):
    optimizer.zero_grad()
    loss = compute_loss(model, inputs_tensor, targets_dq_dt_tensor, targets_dp_dt_tensor)
    loss.backward()
    optimizer.step()


# Step 5: Evaluation and Final Output
# Compute the final train loss over the training dataset, multiply by 10^3, and write out this single scalar as candidate_result.
model.eval()
with torch.no_grad():
    final_loss_tensor = compute_loss(model, inputs_tensor, targets_dq_dt_tensor, targets_dp_dt_tensor)
    final_loss = final_loss_tensor.item()

candidate_result = float(final_loss * 1e3)

# Write output to disk exactly as specified
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))