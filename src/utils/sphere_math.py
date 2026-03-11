"""Differential geometry utilities for S^2 (unit sphere in R^3)."""

import numpy as np
from scipy.stats import vonmises_fisher


def normalize(v):
    """Normalize vector(s) to unit length."""
    v = np.asarray(v, dtype=float)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-12, 1.0, norm)
    return v / norm


def exp_map(p, v, t=1.0):
    """Exponential map on S^2: walk from p along tangent vector v for time t.

    p must be a unit vector on S^2.
    v must be tangent to S^2 at p (i.e. v . p = 0).
    """
    p = np.asarray(p, dtype=float)
    v = np.asarray(v, dtype=float)
    v_norm = np.linalg.norm(v)
    if v_norm < 1e-10:
        return p.copy()
    angle = v_norm * t
    return np.cos(angle) * p + np.sin(angle) * (v / v_norm)


def log_map(p, q):
    """Logarithmic map on S^2: tangent vector at p pointing toward q.

    Returns the tangent vector v in T_p(S^2) such that exp_p(v) = q.
    Handles the antipodal case by returning an arbitrary tangent vector of length pi.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    dot = np.clip(np.dot(p, q), -1.0, 1.0)
    theta = np.arccos(dot)
    if theta < 1e-10:
        return np.zeros(3)
    proj = q - dot * p
    proj_norm = np.linalg.norm(proj)
    if proj_norm < 1e-10:
        # Antipodal case: pick an arbitrary tangent direction
        arbitrary = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(p, arbitrary)) > 0.9:
            arbitrary = np.array([0.0, 1.0, 0.0])
        tangent = arbitrary - np.dot(arbitrary, p) * p
        tangent = tangent / np.linalg.norm(tangent)
        return np.pi * tangent
    return theta * (proj / proj_norm)


def geodesic_interpolation(p, q, t):
    """Geodesic path from p to q: x_t = exp_p(t * log_p(q))."""
    return exp_map(p, log_map(p, q), t)


def geodesic_velocity(p, q, t):
    """Conditional velocity u_t(x_t | x_1) = log_{x_t}(x_1) / (1 - t).

    This is the tangent vector at x_t pointing toward q, scaled by 1/(1-t).
    Clamped to avoid numerical instability as t -> 1.
    """
    t_safe = min(t, 0.995)
    x_t = geodesic_interpolation(p, q, t_safe)
    return log_map(x_t, q) / (1.0 - t_safe)


def project_tangent(p, v):
    """Project vector v onto tangent plane at p on S^2."""
    p = np.asarray(p, dtype=float)
    v = np.asarray(v, dtype=float)
    return v - np.dot(v, p) * p


def tangent_basis(p):
    """Return two orthonormal tangent vectors (e1, e2) at point p on S^2."""
    p = np.asarray(p, dtype=float)
    # Pick a vector not parallel to p
    if abs(p[0]) < 0.9:
        aux = np.array([1.0, 0.0, 0.0])
    else:
        aux = np.array([0.0, 1.0, 0.0])
    e1 = aux - np.dot(aux, p) * p
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(p, e1)
    e2 = e2 / np.linalg.norm(e2)
    return e1, e2


def great_circle_curve(p, q, n_points=100):
    """Return array of points along great circle from p to q."""
    return np.array([geodesic_interpolation(p, q, t) for t in np.linspace(0, 1, n_points)])


def straight_line_points(p, q, n_points=100):
    """Return array of points along Euclidean straight line from p to q."""
    return np.array([(1 - t) * p + t * q for t in np.linspace(0, 1, n_points)])


def uniform_sphere_samples(n, seed=None):
    """Sample n points uniformly on S^2."""
    rng = np.random.default_rng(seed)
    pts = rng.standard_normal((n, 3))
    return pts / np.linalg.norm(pts, axis=1, keepdims=True)


def concentrated_samples(center, kappa, n, seed=None):
    """Von Mises-Fisher samples around center with concentration kappa.

    Uses scipy's vonmises_fisher distribution.
    """
    center = np.asarray(center, dtype=float)
    center = center / np.linalg.norm(center)
    dist = vonmises_fisher(mu=center, kappa=kappa)
    return dist.rvs(n, random_state=seed)


def geodesic_distance(p, q):
    """Great-circle distance between p and q on S^2."""
    dot = np.clip(np.dot(p, q), -1.0, 1.0)
    return np.arccos(dot)
