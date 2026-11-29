import numpy as np
import matplotlib.pyplot as plt

T = 140
N, M = 14000, 100000 # paper said ensemble size 10^5

dt = T / N
eps = 0.046
k1 = 0.048
k2 = 0.025

t = np.linspace(0, T, N+1)

rng = np.random.default_rng()
dW = np.sqrt(dt) * rng.standard_normal((M, N))

def Langevin2(h0, dW, dt):
    M, N = dW.shape

    h = np.empty((M, N + 1))

    h[:, 0] = h0
    for n in range(N):
        # h[:, n+1] = h[:, n] + dt * (eps/(h[:, n]) - k1) + np.sqrt(2*k2) * dW[:, n]
        b = h[:, n] + np.sqrt(2 * k2) * dW[:, n] - dt * k1
        h[:, n+1] = 0.5 * (b + np.sqrt(b**2 + 4 * eps * dt))

    return h

def Langevin(h0, dt):

    h = np.full((M, N+1), h0, dtype=float)
    h[:, 0] = h0
    for n in range(N):
        dW = np.sqrt(dt) * rng.standard_normal(M)
        b = h[:, n] + np.sqrt(2 * k2) * dW - dt * k1
        h[:, n+1] = 0.5 * (b + np.sqrt(b**2 + 4 * eps * dt))

    return h

htest = Langevin(0, dt)
# htest2 = Langevin2(0, dW, dt)

# fig, axes = plt.subplots(2, 1, figsize=(10, 6))

# fig.tight_layout()
# # ax.plot(t, htest[1, :])

# for _ in range(0, M):
#     axes[0].plot(t, htest[_, :])

# # for _ in range(0, M):
# #     axes[1].plot(t, htest2[_, :])
# axes[0].set_xlabel(r"$t$")
# axes[0].set_ylabel(r"$h$")
# # axes[1].set_xlabel(r"$t$")
# # axes[1].set_ylabel(r"$h$")

# plt.show()

from scipy.special import gamma
from scipy.optimize import curve_fit

g_analytic = lambda h, q, H: (H**(1+q) * gamma(1 + q))**(-1) * h**q * np.exp(-h/H)

harray = htest[:, -1]

dens, edges = np.histogram(harray, bins=200, density=True)
centres = 0.5 * (edges[1:] + edges[:-1])

(q_fit, H_fit), _ = curve_fit(g_analytic, centres, dens, p0=[eps / k2, k2 / k1])

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.scatter(centres, dens, marker="o",
    s=50,
    facecolors='none',
    edgecolors='red',
    linewidths=0.5)
ax.set_xlabel(r"$h(m)$")
ax.set_ylabel(r"$g(h)$ $(m^{-1})$")

ax.plot(centres, g_analytic(centres, q_fit, H_fit))
plt.show()

