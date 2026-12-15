def euler(f, z0, t0, t1, n_steps):
    h = (t1 - t0) / n_steps
    z, t = z0, t0
    for _ in range(n_steps):
        z = z + h * f(t,z)
        t = t + h            # note dont use += here since it changes the tensor in place ie changes z0 as well
    return z  # z at time t1

def rk4(f, z0, t0, t1, n_steps):
    h = (t1 - t0) / n_steps
    z, t = z0, t0
    for _ in range(n_steps):
        k1 = f(t, z)
        k2 = f(t + h / 2, z + h / 2 * k1)
        k3 = f(t + h / 2, z + h / 2 * k2)
        k4 = f(t + h, z + h * k3)
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t + h
    return z