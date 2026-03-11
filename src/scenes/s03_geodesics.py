"""Scene 3: Geodesics and the Exponential Map."""

import numpy as np
from manim import (
    ThreeDScene, Dot3D, Arrow3D, MathTex, VGroup,
    FadeIn, FadeOut, Create, Write, MoveAlongPath,
    ValueTracker,
    DEGREES, UP, DOWN, config,
)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.sphere_viz import (
    make_sphere, make_dot, make_geodesic_curve,
    make_tangent_plane, make_velocity_arrow,
)
from src.utils.sphere_math import (
    log_map, exp_map, geodesic_interpolation, tangent_basis,
)
from src.utils.styles import (
    DEFAULT_PHI, DEFAULT_THETA,
    SOURCE_COLOR, TARGET_COLOR, GEODESIC_COLOR, VELOCITY_COLOR,
    DOT_RADIUS_LARGE, SPHERE_RADIUS, WHITE,
)

SCENE_DURATION = 20.6


class GeodesicsScene(ThreeDScene):
    def construct(self):
        sphere = make_sphere(opacity=0.15)
        self.set_camera_orientation(phi=DEFAULT_PHI, theta=DEFAULT_THETA)
        self.add(sphere)

        # Points
        p = np.array([0.0, 0.0, 1.0])
        q_unit = np.array([1.0, 0.0, 0.0])

        dot_p = make_dot(p, color=SOURCE_COLOR, radius=DOT_RADIUS_LARGE)
        dot_q = make_dot(q_unit, color=TARGET_COLOR, radius=DOT_RADIUS_LARGE)

        self.play(FadeIn(dot_p), run_time=0.5)

        # --- Part A: Tangent plane and log map ---
        tplane = make_tangent_plane(p, size=0.6, opacity=0.2)
        self.play(FadeIn(tplane), run_time=1)

        # Show tangent vector (log map)
        v = log_map(p, q_unit)
        arrow = make_velocity_arrow(p, v, color=VELOCITY_COLOR, scale=0.6)
        self.play(Create(arrow), run_time=1)

        # Equation: v = log_p(q)
        eq_log = MathTex(r"v = \log_p(q) \in T_pS^2", font_size=36, color=WHITE)
        eq_log.move_to(UP * 3 + DOWN * 0.2)
        self.add_fixed_in_frame_mobjects(eq_log)
        self.play(Write(eq_log), run_time=1)
        self.wait(1.5)

        # --- Part B: Exp map — trace the geodesic ---
        self.play(FadeIn(dot_q), run_time=0.5)

        geodesic = make_geodesic_curve(p, q_unit, color=GEODESIC_COLOR, stroke_width=3)
        self.play(Create(geodesic), run_time=2)

        # Equation: q = exp_p(v)
        eq_exp = MathTex(r"q = \exp_p(v)", font_size=36, color=WHITE)
        eq_exp.next_to(eq_log, DOWN, buff=0.3)
        self.add_fixed_in_frame_mobjects(eq_exp)
        self.play(Write(eq_exp), run_time=1)
        self.wait(1.5)

        # Clean up first part
        self.play(
            FadeOut(eq_log), FadeOut(eq_exp), FadeOut(tplane), FadeOut(arrow),
            run_time=1,
        )

        # --- Part C: Geodesic interpolation with moving dot ---
        eq_interp = MathTex(
            r"x_t = \exp_{x_0}\!\bigl(t \cdot \log_{x_0}(x_1)\bigr)",
            font_size=36, color=WHITE,
        )
        eq_interp.move_to(UP * 3)
        self.add_fixed_in_frame_mobjects(eq_interp)
        self.play(Write(eq_interp), run_time=1)

        # Animated dot along geodesic
        t_tracker = ValueTracker(0)
        moving_dot = Dot3D(
            point=p * SPHERE_RADIUS,
            color=GEODESIC_COLOR,
            radius=DOT_RADIUS_LARGE,
            resolution=(4, 4),
        )

        def update_dot(mob):
            t = t_tracker.get_value()
            pos = geodesic_interpolation(p, q_unit, t)
            mob.move_to(pos * SPHERE_RADIUS)

        moving_dot.add_updater(update_dot)
        self.add(moving_dot)

        self.play(t_tracker.animate.set_value(1), run_time=4, rate_func=lambda t: t)

        moving_dot.remove_updater(update_dot)

        remaining = SCENE_DURATION - 17 - 1
        self.wait(max(remaining, 1))

        self.play(
            FadeOut(moving_dot), FadeOut(geodesic),
            FadeOut(dot_p), FadeOut(dot_q), FadeOut(eq_interp),
            run_time=1,
        )
