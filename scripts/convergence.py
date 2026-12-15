import math
import numpy as np
import torch
import matplotlib.pyplot as plt
from nodes.solvers import euler, rk4

f = lambda t, z: -z
z0 = torch.tensor([1.0], dtype=torch.float64)
exact = math.exp(-1.0)

ns = [2**k for k in range(1, 9)]      # 2, 4, ..., 256 steps
hs = np.array([1 / n for n in ns])

plt.figure(figsize=(6, 4))
for solver, name in [(euler, "Euler"), (rk4, "RK4")]:
    errs = np.array([abs(solver(f, z0, 0.0, 1.0, n).item() - exact) for n in ns])
    slope = np.polyfit(np.log(hs), np.log(errs), 1)[0]
    plt.loglog(hs, errs, "o-", label=f"{name} (slope {slope:.2f})")

plt.xlabel("step size h")
plt.ylabel("error at t = 1")
plt.title("Convergence on dz/dt = -z")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("results/convergence.png", dpi=150)
print("saved results/convergence.png")