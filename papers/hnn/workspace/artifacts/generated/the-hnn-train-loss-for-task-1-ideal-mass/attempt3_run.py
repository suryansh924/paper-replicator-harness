import json
import numpy as np
import torch
import torch.nn as nn

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Dataset Generator (Task 1: Ideal Mass-Spring)
num_trajectories = 25
num_observations = 30
dt = 0.05  # Time step for integrating trajectories

train_data = []
for _ in range(num_trajectories):
    E = np.random.uniform(0.2, 1.0)
    theta = np.random.uniform(0, 2 * np.pi)
    q0 = np.sqrt(2.0 * E) * np.cos(theta)
    p0 = np.sqrt(2.0 * E) * np.sin(theta)

    traj = []
    for step in range(num_observations):
        t = step * dt
        q = q0 * np.cos(t) + p0 * np.sin(t)
        p = p0 * np.cos(t) - q0 * np.sin(t)
        traj.append([q, p])
    traj = np.array(traj)
    train_data.append(traj)

train_data = np.array(train_data)

noise_sigma = np.sqrt(0.1)
noisy_train_data = train_data + np.random.normal(0, noise_sigma, train_data.shape)

dq_dt = np.zeros_like(noisy_train_data[..., 0])
dp_dt = np.zeros_like(noisy_train_data[..., 1])

for i in range(num_trajectories):
    q_traj = noisy_train_data[i, :, 0]
    p_traj = noisy_train_data[i, :, 1]
    dq_dt[i, 1:-1] = (q_traj[2:] - q_traj[:-2]) / (2 * dt)
    dq_dt[i, 0] = (q_traj[1] - q_traj[0]) / dt
    dq_dt[i, -1] = (q_traj[-1] - q_traj[-2]) / dt

    dp_dt[i, 1:-1] = (p_traj[2:] - p_traj[:-2]) / (2 * dt)
    dp_dt[i, 0] = (p_traj[1] - p_traj[0]) / dt
    dp_dt[i, -1] = (p_traj[-1] - p_traj[-2]) / dt

inputs = noisy_train_data.reshape(-1, 2)
targets_dq_dt = dq_dt.reshape(-1, 1)
targets_dp_dt = dp_dt.reshape(-1, 1)

inputs_tensor = torch.tensor(inputs, dtype=torch.float32, requires_grad=True)
targets_dq_dt_tensor = torch.tensor(targets_dq_dt, dtype=torch.float32)
targets_dp_dt_tensor = torch.tensor(targets_dp_dt, dtype=torch.float32)


# Step 2: HNN Model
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
def compute_loss(model, inputs, dq_dt_true, dp_dt_true, create_graph=False):
    H = model(inputs)
    
    grads = torch.autograd.grad(
        H, inputs, 
        grad_outputs=torch.ones_like(H), 
        create_graph=create_graph, 
        retain_graph=True
    )[0]
    
    dH_dq = grads[:, 0:1]
    dH_dp = grads[:, 1:2]
    
    diff_q = dH_dp - dq_dt_true
    diff_p = dH_dq + dp_dt_true
    
    loss = torch.mean(diff_q ** 2) + torch.mean(diff_p ** 2)
    return loss


# Step 4: Trainer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

model.train()
for step in range(2000):
    optimizer.zero_grad()
    loss = compute_loss(model, inputs_tensor, targets_dq_dt_tensor, targets_dp_dt_tensor, create_graph=True)
    loss.backward()
    optimizer.step()


# Step 5: Evaluation and Final Output
model.eval()
with torch.no_grad():
    # When evaluating without gradient tracking for create_graph, inputs_tensor doesn't need create_graph=True,
    # but since inputs_tensor has requires_grad=True, torch.autograd.grad works if we don't wrap in torch.no_grad()
    # or if we allow grad tracking. To compute final loss with no_grad, we can temporarily enable grad or just compute it normally.
    pass

# We compute final loss using create_graph=False (no need to backprop through it)
final_loss_tensor = compute_loss(model, inputs_tensor, targets_dq_dt_tensor, targets_dp_dt_tensor, create_graph=False)
final_loss = final_loss_tensor.item()

candidate_result = float(final_loss * 1e3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))