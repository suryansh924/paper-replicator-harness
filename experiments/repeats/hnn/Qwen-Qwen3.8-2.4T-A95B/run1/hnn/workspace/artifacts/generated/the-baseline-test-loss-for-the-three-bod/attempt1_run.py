import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json
import time

start_time = time.time()

# ============================================================
# Step 1: Three-body Hamiltonian and equations of motion
# ============================================================

def three_body_rhs(t, state):
    """Compute time derivatives for three-body problem.
    State: [q1x, q1y, p1x, p1y, q2x, q2y, p2x, p2y, q3x, q3y, p3x, p3y]
    m_i = 1, g = 1
    """
    q = state[0:6].reshape(3, 2)  # positions
    p = state[6:12].reshape(3, 2)  # momenta
    
    dqdt = p.copy()  # dq/dt = p/m = p (m=1)
    dpdt = np.zeros((3, 2))
    
    for i in range(3):
        for j in range(3):
            if i != j:
                diff = q[i] - q[j]
                r = np.sqrt(np.sum(diff**2))
                dpdt[i] -= diff / (r**3)  # -dV/dq_i = -g*m_i*m_j*(q_i-q_j)/|q_i-q_j|^3
    
    deriv = np.zeros(12)
    deriv[0:6] = dqdt.flatten()
    deriv[6:12] = dpdt.flatten()
    return deriv

def compute_derivatives(states):
    """Compute analytic time derivatives for a batch of states."""
    N = states.shape[0]
    derivs = np.zeros((N, 12))
    for k in range(N):
        derivs[k] = three_body_rhs(0, states[k])
    return derivs

# ============================================================
# Step 2: Trajectory integrator
# ============================================================

def integrate_trajectory(initial_state, n_obs=50, t_span=1.0):
    """Integrate a single trajectory and return n_obs evenly-spaced observations."""
    t_eval = np.linspace(0, t_span, n_obs)
    sol = solve_ivp(three_body_rhs, (0, t_span), initial_state, 
                    method='RK45', t_eval=t_eval, rtol=1e-9, atol=1e-9)
    if sol.success:
        return sol.y.T  # shape (n_obs, 12)
    else:
        return None

# ============================================================
# Step 3: Dataset generation
# ============================================================

def generate_initial_conditions(rng):
    """Generate initial conditions for three-body problem.
    Near-circular/bounded configurations with COM at origin, total momentum zero.
    Gaussian velocity noise with sigma^2 = 0.05.
    """
    sigma = np.sqrt(0.05)
    
    # Equilateral triangle configuration with random radius
    radius = rng.uniform(0.5, 1.5)
    angles = np.array([0, 2*np.pi/3, 4*np.pi/3]) + rng.uniform(0, 2*np.pi)
    
    q = np.zeros((3, 2))
    for i in range(3):
        q[i, 0] = radius * np.cos(angles[i])
        q[i, 1] = radius * np.sin(angles[i])
    
    # Circular velocity for equilateral triangle: v = sqrt(g*m/(r*sqrt(3)))
    # For equilateral with side length s = r*sqrt(3), circular orbit speed
    # v_circ = sqrt(g / (r * sqrt(3))) approximately
    v_circ = np.sqrt(1.0 / (radius * np.sqrt(3)))
    
    p = np.zeros((3, 2))
    for i in range(3):
        # Tangential velocity for circular orbit
        p[i, 0] = -v_circ * np.sin(angles[i])
        p[i, 1] = v_circ * np.cos(angles[i])
    
    # Add Gaussian noise to velocities
    p += sigma * rng.standard_normal((3, 2))
    
    # Center of mass at origin
    q -= q.mean(axis=0)
    
    # Total momentum zero
    p -= p.mean(axis=0)
    
    state = np.zeros(12)
    state[0:6] = q.flatten()
    state[6:12] = p.flatten()
    return state

def generate_dataset(n_traj=1000, n_obs=50, seed=42):
    """Generate the full dataset."""
    rng = np.random.RandomState(seed)
    
    all_states = []
    all_derivs = []
    
    attempts = 0
    max_attempts = n_traj * 5
    
    while len(all_states) < n_traj and attempts < max_attempts:
        attempts += 1
        init_state = generate_initial_conditions(rng)
        traj = integrate_trajectory(init_state, n_obs=n_obs, t_span=1.0)
        
        if traj is not None and np.all(np.isfinite(traj)):
            # Check for collisions (very small distances)
            valid = True
            for k in range(n_obs):
                q = traj[k, 0:6].reshape(3, 2)
                for i in range(3):
                    for j in range(i+1, 3):
                        dist = np.sqrt(np.sum((q[i] - q[j])**2))
                        if dist < 0.01:
                            valid = False
                            break
                    if not valid:
                        break
                if not valid:
                    break
            
            if valid:
                all_states.append(traj)
    
    # If we don't have enough, pad with what we have
    n_traj_actual = len(all_states)
    
    states = np.array(all_states)  # (n_traj, n_obs, 12)
    
    # Compute analytic derivatives
    derivs = np.zeros_like(states)
    for i in range(n_traj_actual):
        derivs[i] = compute_derivatives(states[i])
    
    return states, derivs, n_traj_actual

# ============================================================
# Step 4: Baseline neural network
# ============================================================

class BaselineNet(nn.Module):
    def __init__(self):
        super(BaselineNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 12)
        )
    
    def forward(self, x):
        return self.net(x)

# ============================================================
# Step 5: Training loop
# ============================================================

def train_model(train_X, train_Y, n_steps=10000, batch_size=200, lr=1e-3, seed=0):
    """Train the baseline model."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = BaselineNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    train_X_t = torch.tensor(train_X, dtype=torch.float32)
    train_Y_t = torch.tensor(train_Y, dtype=torch.float32)
    
    n_train = train_X_t.shape[0]
    
    model.train()
    for step in range(n_steps):
        # Sample batch
        idx = torch.randint(0, n_train, (batch_size,))
        batch_X = train_X_t[idx]
        batch_Y = train_Y_t[idx]
        
        pred = model(batch_X)
        loss = criterion(pred, batch_Y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    return model

# ============================================================
# Step 6: Test loss evaluation
# ============================================================

def evaluate_test_loss(model, test_X, test_Y):
    """Compute mean L2 test loss."""
    model.eval()
    with torch.no_grad():
        test_X_t = torch.tensor(test_X, dtype=torch.float32)
        test_Y_t = torch.tensor(test_Y, dtype=torch.float32)
        pred = model(test_X_t)
        # Mean squared error over all points and dimensions
        loss = torch.mean(torch.sum((pred - test_Y_t)**2, dim=1))
    return loss.item()

# ============================================================
# Step 7: Run experiment over multiple seeds and report
# ============================================================

def run_experiment(data_seed=42, n_seeds=10, n_steps=10000):
    """Run the full experiment."""
    # Generate dataset once
    print("Generating dataset...")
    states, derivs, n_traj = generate_dataset(n_traj=1000, n_obs=50, seed=data_seed)
    print(f"Generated {n_traj} trajectories")
    
    # Reshape: (n_traj * n_obs, 12)
    X = states.reshape(-1, 12)
    Y = derivs.reshape(-1, 12)
    
    # 80/20 train/test split over trajectories
    n_train_traj = int(n_traj * 0.8)
    
    train_X = states[:n_train_traj].reshape(-1, 12)
    train_Y = derivs[:n_train_traj].reshape(-1, 12)
    test_X = states[n_train_traj:].reshape(-1, 12)
    test_Y = derivs[n_train_traj:].reshape(-1, 12)
    
    print(f"Train: {train_X.shape[0]} points, Test: {test_X.shape[0]} points")
    
    test_losses = []
    
    for seed in range(n_seeds):
        elapsed = time.time() - start_time
        if elapsed > 200:
            print(f"Time limit approaching, stopping at seed {seed}")
            break
        
        print(f"Training seed {seed+1}/{n_seeds}...")
        model = train_model(train_X, train_Y, n_steps=n_steps, batch_size=200, lr=1e-3, seed=seed)
        test_loss = evaluate_test_loss(model, test_X, test_Y)
        test_losses.append(test_loss)
        print(f"  Test loss: {test_loss:.6f}, Test loss x 100: {test_loss*100:.4f}")
    
    mean_test_loss = np.mean(test_losses)
    result = mean_test_loss * 100  # multiply by 10^2
    print(f"\nMean test loss x 10^2 over {len(test_losses)} seeds: {result:.6f}")
    return result

# Run with reduced steps if needed for time
n_steps = 10000
n_seeds = 10

# Check time budget - reduce if needed
result = run_experiment(data_seed=42, n_seeds=n_seeds, n_steps=n_steps)

candidate_result = float(result)
print(f"\ncandidate_result = {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))