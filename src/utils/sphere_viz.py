"""Visualization helpers for spherical geometry in manim."""

import numpy as np
from manim import (
    Sphere, Dot3D, Arrow3D, Surface, VGroup, ParametricFunction,
    DEGREES, PI, TAU,
)

from .styles import (
    SPHERE_RADIUS, SPHERE_OPACITY, SPHERE_RESOLUTION, SPHERE_COLOR,
    SPHERE_STROKE_WIDTH, SPHERE_STROKE_COLOR,
    DOT_RADIUS, DOT_RESOLUTION, DOT_RADIUS_LARGE,
    SOURCE_COLOR, TARGET_COLOR, GEODESIC_COLOR, VELOCITY_COLOR,
    TANGENT_PLANE_COLOR, ARROW_SCALE,
)
from .sphere_math import (
    great_circle_curve, tangent_basis, geodesic_interpolation,
    geodesic_velocity, normalize, uniform_sphere_samples,
    concentrated_samples,
)


def make_sphere(radius=SPHERE_RADIUS, opacity=SPHERE_OPACITY, resolution=SPHERE_RESOLUTION):
    """Create a translucent sphere for visualization."""
    return Sphere(
        radius=radius,
        resolution=resolution,
        fill_opacity=opacity,
        checkerboard_colors=[SPHERE_COLOR, SPHERE_COLOR],
        stroke_width=SPHERE_STROKE_WIDTH,
        stroke_color=SPHERE_STROKE_COLOR,
    )


def make_dot(point, color=SOURCE_COLOR, radius=DOT_RADIUS, sphere_radius=SPHERE_RADIUS):
    """Create a Dot3D on the sphere surface."""
    pos = np.array(point, dtype=float)
    pos = pos / np.linalg.norm(pos) * sphere_radius
    return Dot3D(
        point=pos,
        color=color,
        radius=radius,
        resolution=DOT_RESOLUTION,
    )


def make_dot_cloud(points, color=SOURCE_COLOR, radius=DOT_RADIUS, sphere_radius=SPHERE_RADIUS):
    """Create a VGroup of Dot3D objects from an array of unit vectors."""
    dots = VGroup()
    for p in points:
        dots.add(make_dot(p, color=color, radius=radius, sphere_radius=sphere_radius))
    return dots


def make_geodesic_curve(p, q, sphere_radius=SPHERE_RADIUS, color=GEODESIC_COLOR,
                        stroke_width=3, n_points=100):
    """Create a ParametricFunction tracing the great circle from p to q."""
    p_unit = np.array(p, dtype=float)
    p_unit = p_unit / np.linalg.norm(p_unit)
    q_unit = np.array(q, dtype=float)
    q_unit = q_unit / np.linalg.norm(q_unit)

    def curve_func(t):
        pt = geodesic_interpolation(p_unit, q_unit, t)
        return pt * sphere_radius

    return ParametricFunction(
        curve_func,
        t_range=[0, 1, 1.0 / n_points],
        color=color,
        stroke_width=stroke_width,
    )


def make_straight_line_curve(p, q, sphere_radius=SPHERE_RADIUS, color=None,
                             stroke_width=3, n_points=100):
    """Create a ParametricFunction tracing the Euclidean line from p to q."""
    from .styles import WRONG_PATH_COLOR
    if color is None:
        color = WRONG_PATH_COLOR
    p_scaled = np.array(p, dtype=float)
    p_scaled = p_scaled / np.linalg.norm(p_scaled) * sphere_radius
    q_scaled = np.array(q, dtype=float)
    q_scaled = q_scaled / np.linalg.norm(q_scaled) * sphere_radius

    def line_func(t):
        return (1 - t) * p_scaled + t * q_scaled

    return ParametricFunction(
        line_func,
        t_range=[0, 1, 1.0 / n_points],
        color=color,
        stroke_width=stroke_width,
    )


def make_tangent_plane(p, size=0.8, sphere_radius=SPHERE_RADIUS, opacity=0.25):
    """Create a small tangent plane surface at point p on the sphere."""
    p_unit = np.array(p, dtype=float)
    p_unit = p_unit / np.linalg.norm(p_unit)
    e1, e2 = tangent_basis(p_unit)
    center = p_unit * sphere_radius

    plane = Surface(
        lambda u, v: center + u * e1 * sphere_radius + v * e2 * sphere_radius,
        u_range=[-size, size],
        v_range=[-size, size],
        resolution=(2, 2),
        fill_opacity=opacity,
        fill_color=TANGENT_PLANE_COLOR,
        stroke_width=0.5,
        stroke_color=TANGENT_PLANE_COLOR,
        checkerboard_colors=False,
    )
    return plane


def make_velocity_arrow(position, velocity, sphere_radius=SPHERE_RADIUS,
                        color=VELOCITY_COLOR, scale=ARROW_SCALE):
    """Create an Arrow3D representing a tangent velocity vector on the sphere."""
    pos = np.array(position, dtype=float)
    vel = np.array(velocity, dtype=float)
    # Scale the velocity for visual clarity
    vel_scaled = vel * scale * sphere_radius
    start = pos * sphere_radius if np.linalg.norm(pos) < 1.5 else pos
    end = start + vel_scaled
    return Arrow3D(
        start=start,
        end=end,
        color=color,
        thickness=0.015,
        height=0.15,
        base_radius=0.06,
    )
