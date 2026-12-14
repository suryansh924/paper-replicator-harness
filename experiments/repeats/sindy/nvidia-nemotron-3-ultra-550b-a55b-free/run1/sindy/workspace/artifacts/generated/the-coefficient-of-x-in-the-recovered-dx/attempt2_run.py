import numpy as np
import json

# 1. Load data
try:
    data = np.genfromtxt('data.csv', delimiter=',', skip_header=1)
except Exception as e:
    print(f"CANNOT_REPRODUCE: Failed to load data.csv: {e}")
    exit(1)

if data.shape[1] != 7:
    print(f"CANNOT_REPRODUCE: data.csv must have 7 columns, got {data.shape[1]}")
    exit(1)

t = data[:, 0]
x = data[:, 1]
y = data[:, 2]
z = data[:, 3]
dx = data[:, 4]
dy = data[:, 5]
dz = data[:, 6]
m = len(t)

# 2. Extract state and derivative
X = np.column_stack((x, y, z))  # m x 3
dx_vec = dx.reshape(-1, 1)      # m x 1

# 3. Build polynomial library up to degree 5, lexicographic order (by total degree then descending lexicographic)
exponents = []
for total_deg in range(6):  # 0 to 5 inclusive
    for i in range(total_deg, -1, -1):
        for j in range(total_deg - i, -1, -1):
            k = total_deg - i - j
            exponents.append((i, j, k))
p = len(exponents)
if p != 56:
    print(f"CANNOT_REPRODUCE: Expected 56 library columns, got {p}")
    exit(1)

Theta = np.zeros((m, p))
for idx, (i, j, k) in enumerate(exponents):
    Theta[:, idx] = (x ** i) * (y ** j) * (z ** k)

# 4. Normalize library columns
norms = np.linalg.norm(Theta, axis=0)  # shape (p,)
if np.any(norms == 0):
    print("CANNOT_REPRODUCE: Zero column norm encountered")
    exit(1)
Theta_norm = Theta / norms

# 5. Initial least-squares
xi, _, _, _ = np.linalg.lstsq(Theta_norm, dx_vec, rcond=None)
xi = xi.flatten()  # shape (p,)

# 6. Sequential thresholding loop
lam = 0.05
max_iter = 20
prev_active = None
for it in range(max_iter):
    # Identify small coefficients
    small = np.abs(xi) < lam
    xi[small] = 0.0
    active = xi != 0.0
    if prev_active is not None and np.array_equal(active, prev_active):
        break
    prev_active = active.copy()
    if not np.any(active):
        break
    # Re-solve on active set
    xi_active, _, _, _ = np.linalg.lstsq(Theta_norm[:, active], dx_vec, rcond=None)
    xi = np.zeros(p)
    xi[active] = xi_active.flatten()

# 7. Rescale coefficients
xi_unscaled = xi / norms

# 8. Extract target coefficient: monomial x -> exponent (1,0,0)
try:
    idx_x = exponents.index((1, 0, 0))
except ValueError:
    print("CANNOT_REPRODUCE: Monomial x not found in library")
    exit(1)

candidate_result = float(xi_unscaled[idx_x])

# Write output
with open("candidate.json", "w") as f:
    json.dump({"candidate_result": candidate_result}, f)