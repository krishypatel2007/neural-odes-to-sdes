import math
import torch
from torchdiffeq import odeint

class CountedDecay:
    def __init__(self):
        self.nfe = 0

    def __call__(self, t, z):
        self.nfe += 1
        return -z

z0 = torch.tensor([1.0], dtype = torch.float64)
t = torch.tensor([0.0, 1.0], dtype=torch.float64)
exact = math.exp(-1.0)
tolerances = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2]

print(f"{'tol':>8} {'NFE':>6} {'error':>10}")
for tol in tolerances:
    f = CountedDecay()
    out = odeint(f, z0,t ,rtol=tol, atol=tol, method="dopri5")
    nfe = f.nfe
    error = abs(out[-1].item() - exact)
    print(f"{tol:>8.0e} {nfe:>6} {error:>10.2e}")

