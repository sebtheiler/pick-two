# Pick Two: Soundness, Depth, and Contraction in Learned Hamilton–Jacobi Safety Values

[![](https://img.shields.io/badge/arXiv-2612.35355-b31b1b.svg)](https://arxiv.org/abs/2612.35355)

This repo has code for the numerical experiments attached to my paper
*Pick Two: Soundness, Depth, and Contraction in Learned Hamilton–Jacobi
Safety Values* ([arXiv:2612.35355](https://arxiv.org/abs/2612.35355v1)),
which is a draft of my master's thesis. The simulation is written
literately, in Emacs Org mode, and follows from the rest of this
document (or `pick-two.org`, on GitHub).

My thesis studies the discounted safety Bellman inequality

``` math
V(x)\ \ge\ \max\Big\{\,h(x),\ (1-\gamma)\,c(x) + \gamma\,V\big(f(x)\big)\Big\}.
```

Many safety values in the literature are least solutions of this
inequality with different choices of *running payoff* $`c`$ and discount
$`\gamma`$. This simulation computes four such least solutions for
different running payoffs and discounts. The solutions are computed
exactly; they are not learned/approximated.

| $`c`$               | $`\gamma`$ | exact | deep | contractive |
|---------------------|------------|-------|------|-------------|
| $`c=0`$             | 0.95       | yes   | no   | yes         |
| $`c=h`$             | 0.95       | no    | yes  | yes         |
| –                   | 1          | yes   | yes  | no          |
| $`c=-\mathbf{1}_K`$ | 0.95       | yes   | yes  | yes         |

The four values in the table differ only in their running payoff and
discount. The running payoff is irrelevant when $`\gamma = 1`$.

`<<values>>=`

``` python
h = safety_margin(d)
values = {
    "zero": least_solution(h, np.zeros_like(h), GAMMA),
    "h": least_solution(h, h, GAMMA),
    "undiscounted": least_solution(h, np.zeros_like(h), 1.0),
    "known": least_solution(h, np.where(in_K(d, v), -1.0, 0.0), GAMMA),
}
```

# Running

The only dependencies are NumPy and Matplotlib. Run

``` bash
python simulate.py
python plot.py
```

![](figures/di_trilemma.png)

# Simulation Setup

Consider a point mass at a distance $`d`$ from a wall, moving toward it
with speed $`v \ge 0`$ in discrete time. Colliding with the wall is
failure, so the mass follows the optimal policy of braking at its
deceleration limit. The safety margin of the current state is
$`h(d) = -\min\{d/D_0, 1\}`$ for $`d > 0`$ and $`h(d) = 1`$ for
$`d \le 0`$. The fourth backup uses a rectangular region
$`K = \{d \ge D_K, v \le V_K\}`$ known a priori to be safe.

``` python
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
```

We simulate every state until it comes to rest or reaches the wall.

`<<simulate>>=`

``` python
d0, v0 = np.meshgrid(D_GRID, V_GRID)
d, v = trajectories(d0, v0)
assert (v[-1] == 0).all(), "N_STEPS too short to reach rest"
```

A state is doomed if its trajectory reaches the wall. We check that
$`K`$ is indeed safe.

`<<K_safe>>=`

``` python
doomed = (d <= 0).any(axis=0)
assert not (in_K(d0, v0) & doomed).any(), "K must be safe"
```

We compute the least solution of the DSBI with backward recursion along
the mass's trajectories. At the final, absorbing state, the least
solution is $`\max\{h, c\}`$, or $`h`$ when $`\gamma = 1`$. This is
exact, so it is not an artifact of limited approximation due to
learning.

``` python
def least_solution(h, c, gamma):
    V = h[-1] if gamma == 1 else np.maximum(h[-1], c[-1])
    for k in range(len(h) - 2, -1, -1):
        V = np.maximum(h[k], (1 - gamma) * c[k] + gamma * V)
    return V
```

A value certifies a state if $`V(x) \le 0`$.

``` python
def main():
    <<simulate>>

    <<K_safe>>

    <<values>>

    safe = ~doomed
    print(f"{'payoff':>13} {'safe certified':>15} {'doomed certified':>17} {'mean V on safe':>15}")
    for name, V in values.items():
        cert = V <= 0
        print(f"{name:>13} {cert[safe].mean():15.3f} {cert[doomed].mean():17.3f} {V[safe].mean():15.3f}")

    np.savez_compressed("values.npz", d=D_GRID, v=V_GRID, doomed=doomed,
                        **{f"V_{k}": V for k, V in values.items()})


if __name__ == "__main__":
    main()
```

`plot.py` reads `values.npz` and produces the figures.
