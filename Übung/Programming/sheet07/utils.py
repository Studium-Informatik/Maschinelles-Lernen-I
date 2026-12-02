import numpy
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.optimize import linprog, minimize
from sklearn.svm import LinearSVC

# the colors of the lecture: label -1 blue, label +1 red; points that take
# no part in a figure are gray
NEG = (.12, .32, .75)
POS = (.80, .15, .15)
GRAY = '0.75'
REGIONS = ListedColormap([(.86, .90, .97), (.98, .88, .87)])
LIM = (-3.4, 3.4)                 # all figures show this square of the plane


# ─── data ──────────────────────────────────────────────────────────────────

def two_clouds(N, seed=0):
    """Task A: N points of two clouds, y = -1 (blue) on the left and y = +1
    (red) on the right, each with probability 1/2. A line separates them.
    Returns X (shape (N, 2)) and y (shape (N,))."""
    rng = numpy.random.default_rng(seed)
    y = numpy.where(rng.random(N) < .5, 1, -1)
    normal = numpy.array([.96, .28])              # the clouds keep 0.3 away from
    X = numpy.zeros((N, 2))                       # the line normal^T x = 0
    for i in range(N):
        while True:
            if y[i] < 0:                          # a long, tilted cloud
                x = numpy.array([-1.3, -.2]) + rng.standard_normal(2) * [.35, 1.1]
            else:                                 # a round cloud
                x = numpy.array([1.4, .5]) + rng.standard_normal(2) * .55
            if y[i] * (normal @ x) >= .3 and numpy.abs(x).max() < 3:
                break
        X[i] = x
    return X, y


def disc_and_ring(N, noise=0.0, seed=0):
    """Task B: N points, each with probability 1/2 from a disc of radius 1
    (y = +1, red) or from the ring between the radii 1.6 and 2.6 around it
    (y = -1, blue), uniform in area. No line separates them. With noise > 0,
    Gaussian noise of this standard deviation is added to both coordinates,
    and the two classes overlap. Returns X (shape (N, 2)) and y (shape (N,))."""
    rng = numpy.random.default_rng(seed)
    y = numpy.where(rng.random(N) < .5, 1, -1)
    u = rng.random(N)
    radius = numpy.where(y > 0, numpy.sqrt(u), numpy.sqrt(1.6 ** 2 + u * (2.6 ** 2 - 1.6 ** 2)))
    angle = 2 * numpy.pi * rng.random(N)
    X = numpy.stack([radius * numpy.cos(angle), radius * numpy.sin(angle)], axis=1)
    return X + noise * rng.standard_normal((N, 2)), y


# ─── given classifiers ─────────────────────────────────────────────────────

def separate(X, y):
    """A hyperplane that separates the rows of X (shape (N, d)) with the
    labels y (shape (N,), entries -1 or +1): the pair (w, b) with
    y_i (w^T x_i + b) > 0 for all i, or None if no hyperplane does.

    A linear program: maximize t subject to y_i (w^T x_i + b) >= t and
    -1 <= w_j <= 1. The points are separable if and only if t > 0."""
    N, d = X.shape
    c = numpy.zeros(d + 2)
    c[-1] = -1                                    # variables (w, b, t)
    A = numpy.concatenate([-y[:, None] * X, -y[:, None], numpy.ones((N, 1))], axis=1)
    bounds = [(-1, 1)] * d + [(None, None), (None, 1)]
    res = linprog(c, A_ub=A, b_ub=numpy.zeros(N), bounds=bounds, method='highs')
    scale = max(1.0, numpy.abs(X).max())
    if res.status != 0 or res.x[-1] <= 1e-7 * scale:
        return None
    return res.x[:d], res.x[d]


def perceptron(X, y, max_epochs=1000):
    """The perceptron of week 4, started at w = 0, b = 0, with the labels
    y in {-1, +1}: it stops as soon as no training point is on the wrong
    side. Returns (w, b)."""
    w, b = numpy.zeros(X.shape[1]), 0.0
    for epoch in range(max_epochs):
        updated = False
        for x_k, y_k in zip(X, y):
            if y_k * (w @ x_k + b) <= 0:
                w, b, updated = w + y_k * x_k, b + y_k, True
        if not updated:
            break
    return w, b


def fisher(X, y):
    """The Fisher discriminant of week 4 with the threshold halfway
    between the projected class means. Returns (w, b)."""
    X1, X2 = X[y < 0], X[y > 0]
    m1, m2 = X1.mean(axis=0), X2.mean(axis=0)
    S_W = (X1 - m1).T @ (X1 - m1) + (X2 - m2).T @ (X2 - m2)
    w = numpy.linalg.solve(S_W, m2 - m1)
    w = w / numpy.linalg.norm(w)
    return w, -w @ (m1 + m2) / 2


def largest_margin(X, y):
    """The separating hyperplane with the largest margin (the topic of next
    week): minimize ||w||^2 subject to y_i (w^T x_i + b) >= 1. Returns
    (w, b), or None if the points are not separable."""
    start = separate(X, y)
    if start is None:
        return None
    w, b = start
    scale = (y * (X @ w + b)).min()
    v0 = numpy.append(w, b) / scale
    cons = dict(type='ineq', fun=lambda v: y * (X @ v[:-1] + v[-1]) - 1,
                jac=lambda v: y[:, None] * numpy.c_[X, numpy.ones(len(X))])
    res = minimize(lambda v: 0.5 * v[:-1] @ v[:-1], v0,
                   jac=lambda v: numpy.append(v[:-1], 0), constraints=[cons],
                   method='SLSQP', options=dict(ftol=1e-12, maxiter=500))
    return res.x[:-1], res.x[-1]


def monomials(X, p):
    """All monomials x_1^i x_2^j with 1 <= i + j <= p of the rows (x_1, x_2)
    of X (shape (N, 2)): an array of shape (N, p (p + 3) / 2)."""
    cols = [X[:, 0] ** (deg - j) * X[:, 1] ** j
            for deg in range(1, p + 1) for j in range(deg + 1)]
    return numpy.stack(cols, axis=1)


def polynomial_classifier(X, y, p, C=100):
    """A classifier from the class of polynomials of degree p in the two
    inputs: a linear support vector machine (sklearn) on the monomials up
    to degree p. Returns the function f: f(X) has shape (N,), and the
    classifier decides sign(f(x))."""
    scale = numpy.abs(X).max()                    # keeps the high powers small

    def features(X):
        return monomials(X / scale, p)

    svm = LinearSVC(C=C, dual=False, max_iter=10000).fit(features(X), y)
    return lambda X: svm.decision_function(features(X))


def gaussian_kernel(X1, X2, s):
    # kernel matrix of shape (N1, N2) with the entries
    # k(x, x') = exp(-||x - x'||^2 / (2 s^2))
    # for the rows x of X1 (shape (N1, d)) and the rows x' of X2 (shape (N2, d))
    sq = (X1 ** 2).sum(axis=1)[:, None] + (X2 ** 2).sum(axis=1)[None, :] - 2 * X1 @ X2.T
    return numpy.exp(-numpy.maximum(sq, 0) / (2 * s ** 2))


# ─── figures ───────────────────────────────────────────────────────────────

def new_axes(ncols=1, nrows=1, width=4.2, **kwargs):
    """A grid of square panels."""
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, (width + .35) * nrows),
                             squeeze=False, **kwargs)
    return fig, axes


def plot_points(ax, X, y=None, title=None, ms=4, background=None, hollow=False,
                labels=True):
    """The points X (shape (N, 2)) in the plane. With labels y in {-1, +1}
    they are blue and red (rings if `hollow`), without labels black; the
    points in `background` are drawn in gray behind them."""
    if background is not None:
        ax.plot(*background.T, 'o', ms=3, color=GRAY, mew=0, zorder=1)
    style = dict(ms=ms, mew=.7, zorder=4, ls='none', marker='o')
    if y is None:
        ax.plot(*X.T, color='k', mec='w', **style)
    else:
        for label, color in ((-1, NEG), (1, POS)):
            if hollow:
                ax.plot(*X[y == label].T, mfc='none', mec=color, **style)
            else:
                ax.plot(*X[y == label].T, color=color, mec='w', **style)
    ax.set_aspect('equal')
    ax.set_xlim(*LIM); ax.set_ylim(*LIM)
    if labels:
        ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$')
    else:
        ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)


def plot_line(ax, w, b, margin=None, color='k', **kwargs):
    """The line w^T x + b = 0 and, if a margin is given, the two parallel
    lines at this distance on either side."""
    w = numpy.asarray(w, dtype=float)
    norm = numpy.linalg.norm(w)
    point = -b * w / norm ** 2
    along = numpy.array([-w[1], w[0]]) / norm
    s = numpy.array([-1, 1]) * 100
    ax.plot(*(point[:, None] + along[:, None] * s), color=color, lw=1.5, zorder=3, **kwargs)
    if margin is not None:
        for side in (-1, 1):
            shifted = point + side * margin * w / norm
            ax.plot(*(shifted[:, None] + along[:, None] * s), color=color, lw=.8,
                    ls='--', zorder=3)


def plot_regions(ax, f, boundary=True, margin=False):
    """Shade the regions where the function f is negative (blue) and
    positive (red); f takes an array of points of shape (M, 2). With
    `margin`, the dashed lines are f = -1 and f = +1."""
    g = numpy.linspace(*LIM, 250)
    G1, G2 = numpy.meshgrid(g, g)
    values = f(numpy.c_[G1.ravel(), G2.ravel()]).reshape(G1.shape)
    top = numpy.abs(values).max() + 1
    ax.contourf(G1, G2, values, levels=[-top, 0, top], cmap=REGIONS, zorder=0)
    if boundary and values.min() < 0 < values.max():
        ax.contour(G1, G2, values, levels=[0], colors='k', linewidths=1.2, zorder=3)
    if margin:
        ax.contour(G1, G2, values, levels=[-1, 1], colors='k', linewidths=.7,
                   linestyles='--', zorder=3)


def plot_srm(ax, degrees, vc_dims, train_errors, bounds, test_errors, title=None):
    """The picture of structural risk minimization: training error,
    confidence term, their sum (the bound) and the test error over the
    nested classes. A triangle marks the smallest bound."""
    best = numpy.argmin(bounds)
    ax.plot(degrees, bounds - train_errors, ':', color='k', label='confidence term')
    ax.plot(degrees, bounds, '--', color='k', label='bound = training error + confidence term')
    ax.plot(degrees, test_errors, 'o-', color='0.6', mfc='w', label='test error')
    ax.plot(degrees, train_errors, 'o-', color='k', label='training error')
    ax.plot(degrees[best], bounds[best], 'v', color='k', ms=9)
    ax.set_xticks(degrees, [f'{p}\n{d}' for p, d in zip(degrees, vc_dims)])
    ax.set_xlabel('degree $p$ (first row), VC dimension $d$ (second row)')
    ax.set_ylim(0, 1.3)
    if title:
        ax.set_title(title, fontsize=10)


def all_labelings(N):
    """All 2^N labelings of N points with -1 and +1, an array of shape
    (2^N, N). The first half are those in which the last point is -1."""
    return numpy.array([[1 if (k >> i) & 1 else -1 for i in range(N)]
                        for k in range(2 ** N)])


def plot_labelings(X, labelings=None, features=None, background=None, ncols=4,
                   width=2.6, reference=None):
    """One panel per labeling of the points X (shape (N, 2)) with -1 (blue)
    and +1 (red); `labelings` is an array of shape (M, N), by default all
    2^N labelings. Where a separating boundary exists, the panel shows the
    one with the largest margin and the decision on both sides; where none
    exists, the panel is gray. `features` maps the points to the space in
    which a hyperplane is sought (default: the points themselves, i.e. a
    line in the plane). With a labeling `reference`, the points whose
    label differs from it get a ring."""
    N = len(X)
    if features is None:
        features = lambda P: P
    if labelings is None:
        labelings = all_labelings(N)
    F = features(X)
    nrows = (len(labelings) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, width * nrows),
                             squeeze=False)
    ms = 7 if width >= 2 else 5.5
    for ax, y in zip(axes.flat, labelings):
        y = numpy.asarray(y)
        if abs(y.sum()) == N:                      # all labels equal
            plot_regions(ax, lambda P: numpy.full(len(P), float(y[0])))
        elif separate(F, y) is None:
            ax.set_facecolor('0.8')
            ax.text(.03, .93, 'not possible', transform=ax.transAxes, va='top', fontsize=9)
        else:
            w, b = largest_margin(F, y)
            plot_regions(ax, lambda P: features(P) @ w + b)
        plot_points(ax, X, y, ms=ms, background=background, labels=False)
        if reference is not None:
            changed = y != numpy.asarray(reference)
            ax.plot(*X[changed].T, 'o', ms=ms + 8, mfc='none', mec='k', mew=1.3, zorder=5)
    for ax in axes.flat[len(labelings):]:
        ax.axis('off')
    fig.subplots_adjust(wspace=.05, hspace=.08)
    plt.show()


def plane_in_box(w, b, lo, hi):
    """The corners of the polygon in which the plane w^T z + b = 0 cuts the
    box with the corners lo and hi (each of shape (3,)), in order."""
    corners = []
    for axis in range(3):
        o1, o2 = [a for a in range(3) if a != axis]
        for c1 in (lo[o1], hi[o1]):
            for c2 in (lo[o2], hi[o2]):
                t = -(b + w[o1] * c1 + w[o2] * c2) / w[axis]
                if lo[axis] <= t <= hi[axis]:
                    corner = numpy.zeros(3)
                    corner[o1], corner[o2], corner[axis] = c1, c2, t
                    corners.append(corner)
    corners = numpy.array(corners)
    center = corners.mean(axis=0)
    normal = w / numpy.linalg.norm(w)
    e1 = corners[0] - center
    e1 = e1 - (e1 @ normal) * normal
    e2 = numpy.cross(normal, e1)
    angles = numpy.arctan2((corners - center) @ e2, (corners - center) @ e1)
    return corners[numpy.argsort(angles)]


def plot_feature_space(ax, Phi, y, w, b, elev=10, turn=9):
    """The points Phi (shape (N, 3)) with their labels in a 3D plot
    (`ax` needs projection='3d'), with the plane w^T z + b = 0. The camera
    looks almost along the plane, `turn` degrees away from it, so that the
    plane is a narrow band with the two sides to its left and right."""
    lo, hi = Phi.min(axis=0), Phi.max(axis=0)
    lo, hi = lo - .04 * (hi - lo), hi + .04 * (hi - lo)

    # the camera direction at this elevation that lies in the plane (in the
    # coordinates of the box, whose sides are 4 : 4 : 3), turned a little
    normal = w * (hi - lo) / numpy.array([4, 4, 3])
    e = numpy.radians(elev)
    c = numpy.clip(-normal[2] * numpy.tan(e) / numpy.hypot(normal[0], normal[1]), -1, 1)
    azim = numpy.degrees(numpy.arctan2(normal[1], normal[0]) + numpy.arccos(c)) + turn
    a = numpy.radians(azim)
    camera = numpy.array([numpy.cos(e) * numpy.cos(a), numpy.cos(e) * numpy.sin(a), numpy.sin(e)])
    near = numpy.sign(Phi @ w + b) == numpy.sign(normal @ camera)

    def points(side, zorder):
        for label, color in ((-1, NEG), (1, POS)):
            ax.plot(*Phi[side & (y == label)].T, 'o', ms=4.5, color=color, mec='w', mew=.4,
                    zorder=zorder)

    # drawn from back to front: behind the plane, the plane, in front of it
    ax.computed_zorder = False
    points(~near, 1)
    ax.add_collection3d(Poly3DCollection([plane_in_box(w, b, lo, hi)], facecolor='0.45',
                                         alpha=.45, edgecolor='k', lw=1, zorder=2))
    points(near, 3)
    ax.set_xlabel('$x_1^2$'); ax.set_ylabel(r'$\sqrt{2}\,x_1 x_2$', labelpad=16); ax.set_zlabel('$x_2^2$')
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.locator_params(nbins=5)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((4, 4, 3), zoom=.98)
    ax.set_title('feature space with the plane', fontsize=10)
