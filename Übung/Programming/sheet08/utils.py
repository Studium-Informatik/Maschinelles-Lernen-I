import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import scipy.optimize
from sklearn.datasets import load_breast_cancer

# Colors of the lecture: label -1 blue, label +1 red
NEG = (0.12, 0.32, 0.75)
POS = (0.80, 0.15, 0.15)
BOUNDED = (0.85, 0.50, 0.05)
GRAY = '0.65'
REGIONS = ListedColormap([(0.86, 0.90, 0.97), (0.98, 0.88, 0.87)])
LIM = (-3.4, 3.4)


# ─── kernels and quadratic program solver ──────────────────────────────────

def linear_kernel(X1, X2):
    """Linear kernel matrix k(x, x') = x^T x' of shape (N1, N2)."""
    return X1 @ X2.T


def gaussian_kernel(X1, X2, s):
    """Gaussian kernel matrix k(x, x') = exp(-||x - x'||^2 / (2 s^2))
    of shape (N1, N2) for rows of X1 (N1, d) and X2 (N2, d)."""
    sq = ((X1 ** 2).sum(axis=1)[:, None]
          + (X2 ** 2).sum(axis=1)[None, :]
          - 2 * X1 @ X2.T)
    return np.exp(-np.maximum(sq, 0.0) / (2 * s ** 2))


def qp(P, q, G=None, h=None, A=None, b=None):
    """Solve the convex quadratic program
        min_z  1/2 z^T P z + q^T z   s.t.  G z <= h,  A z = b
    and return the solution vector z of shape (N,)."""
    P = np.asarray(P, dtype=float)
    P = 0.5 * (P + P.T)
    q = np.asarray(q, dtype=float).reshape(-1)
    n = P.shape[0]
    cons = []
    if G is not None:
        G = np.asarray(G, dtype=float)
        h = np.asarray(h, dtype=float).reshape(-1)
        cons.append({
            'type': 'ineq',
            'fun': lambda z, G=G, h=h: h - G @ z,
            'jac': lambda z, G=G: -G,
        })
    if A is not None:
        A = np.asarray(A, dtype=float)
        if A.ndim == 1:
            A = A.reshape(1, -1)
        b = np.asarray(b, dtype=float).reshape(-1)
        cons.append({
            'type': 'eq',
            'fun': lambda z, A=A, b=b: A @ z - b,
            'jac': lambda z, A=A: A,
        })
    res = scipy.optimize.minimize(
        lambda z: 0.5 * z @ (P @ z) + q @ z,
        np.zeros(n),
        jac=lambda z: P @ z + q,
        constraints=cons,
        method='SLSQP',
        options={'maxiter': 500, 'ftol': 1e-10},
    )
    return res.x


# ─── datasets ──────────────────────────────────────────────────────────────

def two_clouds_outliers(N=40, seed=1):
    """Two clouds (y = -1 blue, y = +1 red, as in week 7) plus two outliers
    inside the opposite clouds, so no line separates the data."""
    rng = np.random.default_rng(seed)
    y = np.where(rng.random(N) < 0.5, 1.0, -1.0)
    normal = np.array([0.96, 0.28])
    X = np.zeros((N, 2))
    for i in range(N):
        while True:
            if y[i] < 0:
                x = np.array([-1.3, -0.2]) + rng.standard_normal(2) * [0.35, 1.1]
            else:
                x = np.array([1.4, 0.5]) + rng.standard_normal(2) * 0.55
            if y[i] * (normal @ x) >= 0.3 and np.abs(x).max() < 3:
                break
        X[i] = x
    X = np.vstack([X, [[1.2, 0.3], [-1.3, 0.45]]])
    y = np.concatenate([y, [-1.0, 1.0]])
    return X, y


def disc_and_ring(N, noise=0.0, seed=0):
    """N points from a disc of radius 1 (y = +1, red) and a ring between
    radii 1.6 and 2.6 (y = -1, blue), optionally perturbed by Gaussian noise."""
    rng = np.random.default_rng(seed)
    y = np.where(rng.random(N) < 0.5, 1.0, -1.0)
    u = rng.random(N)
    radius = np.where(y > 0, np.sqrt(u),
                      np.sqrt(1.6 ** 2 + u * (2.6 ** 2 - 1.6 ** 2)))
    angle = 2 * np.pi * rng.random(N)
    X = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    return X + noise * rng.standard_normal((N, 2)), y


def breast_cancer(n_train=120, seed=0):
    """UCI Wisconsin Breast Cancer dataset (30 features, y in {-1, +1}),
    split into training and test sets and standardized using the training
    mean and standard deviation."""
    data = load_breast_cancer()
    X = data['data']
    y = np.where(data['target'] == 1, 1.0, -1.0)
    perm = np.random.default_rng(seed).permutation(len(X))
    X_tr, y_tr = X[perm[:n_train]], y[perm[:n_train]]
    X_te, y_te = X[perm[n_train:]], y[perm[n_train:]]
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    return (X_tr - mean) / std, y_tr, (X_te - mean) / std, y_te


# ─── plotting helpers ──────────────────────────────────────────────────────

_G = np.linspace(*LIM, 120)
_M1, _M2 = np.meshgrid(_G, _G)
GRID = np.stack([_M1.ravel(), _M2.ravel()], axis=1)


def _frame(ax, title=None, ticks=False):
    ax.set_aspect('equal')
    ax.set_xlim(*LIM)
    ax.set_ylim(*LIM)
    if ticks:
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)


def plot_points(ax, X, y, title=None, ticks=True):
    for label, color in ((-1, NEG), (1, POS)):
        ax.plot(*X[y == label].T, 'o', ms=5, color=color, mec='w', mew=0.6,
                zorder=5)
    _frame(ax, title, ticks=ticks)


def plot_sv_regimes(ax, X, y, alpha, C, title=None):
    """Highlight the three KKT regimes: alpha = 0 (faded), 0 < alpha < C
    (black ring), and alpha = C (orange square)."""
    tol = 1e-4 * C
    free = (alpha > tol) & (alpha < C - tol)
    bounded = alpha >= C - tol
    inactive = ~(free | bounded)
    for label, color in ((-1, NEG), (1, POS)):
        m = inactive & (y == label)
        if np.any(m):
            ax.plot(*X[m].T, 'o', ms=4.5, color=color, alpha=0.35,
                    mec='none', zorder=3)
        m = ~inactive & (y == label)
        if np.any(m):
            ax.plot(*X[m].T, 'o', ms=5.5, color=color, mec='w', mew=0.6,
                    zorder=5)
    if np.any(free):
        ax.plot(*X[free].T, 'o', ms=11, mfc='none', mec='k', mew=1.4,
                zorder=6, label=f'free SV ({free.sum()})')
    if np.any(bounded):
        ax.plot(*X[bounded].T, 's', ms=11, mfc='none', mec=BOUNDED, mew=1.6,
                zorder=7, label=f'bounded SV ({bounded.sum()})')
    ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
    _frame(ax, title, ticks=False)


def plot_svm(ax, X, y, alpha, C, decision_fn, title=None):
    """Decision regions, boundary f = 0 (solid), margins f = +-1 (dashed),
    and the three KKT support-vector regimes."""
    V = np.asarray(decision_fn(GRID), dtype=float).reshape(_M1.shape)
    top = float(np.abs(V).max()) + 1.0
    ax.contourf(_G, _G, V, levels=[-top, 0.0, top], cmap=REGIONS, zorder=0)
    if V.min() < 0.0 < V.max():
        ax.contour(_G, _G, V, levels=[0.0], colors='k', linewidths=1.4,
                   zorder=3)
    if V.min() < -1.0 and V.max() > 1.0:
        ax.contour(_G, _G, V, levels=[-1.0, 1.0], colors='k', linewidths=0.8,
                   linestyles='--', zorder=3)
    plot_sv_regimes(ax, X, y, alpha, C, title=title)


def plot_bc_heatmaps(s_values, C_values, acc_test, sv_frac):
    """Two side-by-side heatmaps over (s, C): test accuracy and SV fraction."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for ax, grid, title, cmap, fmt_str in (
        (axes[0], 100 * acc_test, 'Test accuracy (%)', 'Blues', '{:.1f}'),
        (axes[1], 100 * sv_frac, 'Support vectors (% of N)', 'Oranges', '{:.0f}'),
    ):
        im = ax.imshow(grid, cmap=cmap, aspect='auto')
        ax.set_xticks(range(len(C_values)))
        ax.set_xticklabels([f'{c:g}' for c in C_values])
        ax.set_yticks(range(len(s_values)))
        ax.set_yticklabels([f'{s:g}' for s in s_values])
        ax.set_xlabel('$C$')
        ax.set_ylabel('kernel width $s$')
        ax.set_title(title, fontsize=10)
        mid = 0.5 * (grid.min() + grid.max())
        for i in range(len(s_values)):
            for j in range(len(C_values)):
                color = 'w' if grid[i, j] > mid else 'k'
                ax.text(j, i, fmt_str.format(grid[i, j]),
                        ha='center', va='center', color=color, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    plt.show()
