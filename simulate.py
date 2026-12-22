import numpy as np

DT = 0.05  # time step (s)
A = 8.0    # deceleration limit (m/s^2)
D0 = 60.0
GAMMA = 0.95
D_K, V_K = 10.0, 10.0  # K is known a priori to be safe

D_GRID = np.linspace(0.25, 110.0, 441)
V_GRID = np.linspace(0.0, 42.0, 337)
N_STEPS = int(np.ceil(V_GRID[-1] / (A * DT))) + 2


def step(d, v):
    return d - v * DT, np.maximum(v - A * DT, 0.0)


def trajectories(d, v):
    ds, vs = [d], [v]
    for _ in range(N_STEPS):
        d, v = step(d, v)
        ds.append(d)
        vs.append(v)
    return np.stack(ds), np.stack(vs)


def safety_margin(d):
    return np.where(d <= 0, 1.0, -np.minimum(d / D0, 1.0))


def in_K(d, v):
    return (d >= D_K) & (v <= V_K)

def least_solution(h, c, gamma):
    V = h[-1] if gamma == 1 else np.maximum(h[-1], c[-1])
    for k in range(len(h) - 2, -1, -1):
        V = np.maximum(h[k], (1 - gamma) * c[k] + gamma * V)
    return V

def main():
    d0, v0 = np.meshgrid(D_GRID, V_GRID)
    d, v = trajectories(d0, v0)
    assert (v[-1] == 0).all(), "N_STEPS too short to reach rest"

    doomed = (d <= 0).any(axis=0)
    assert not (in_K(d0, v0) & doomed).any(), "K must be safe"

    h = safety_margin(d)
    values = {
        "zero": least_solution(h, np.zeros_like(h), GAMMA),
        "h": least_solution(h, h, GAMMA),
        "undiscounted": least_solution(h, np.zeros_like(h), 1.0),
        "known": least_solution(h, np.where(in_K(d, v), -1.0, 0.0), GAMMA),
    }

    safe = ~doomed
    print(f"{'payoff':>13} {'safe certified':>15} {'doomed certified':>17} {'mean V on safe':>15}")
    for name, V in values.items():
        cert = V <= 0
        print(f"{name:>13} {cert[safe].mean():15.3f} {cert[doomed].mean():17.3f} {V[safe].mean():15.3f}")

    np.savez_compressed("values.npz", d=D_GRID, v=V_GRID, doomed=doomed,
                        **{f"V_{k}": V for k, V in values.items()})


if __name__ == "__main__":
    main()
