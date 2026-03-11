"""Scene 5: Conditional Flows — The Training Signal."""

import numpy as np
from manim import (
    ThreeDScene, Dot3D, Arrow3D, MathTex, VGroup,
    FadeIn, FadeOut, Write, Create,
    ValueTracker,
    DEGREES, UP, DOWN, LEFT, RIGHT, config,
    linear,
)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.sphere_viz import make_sphere, make_dot, make_geodesic_curve
from src.utils.sphere_math import (
    geodesic_interpolation, geodesic_velocity,
    uniform_sphere_samples,
)
from src.utils.styles import (
    DEFAULT_PHI, DEFAULT_THETA, AMBIENT_ROTATION_RATE,
    SOURCE_COLOR, TARGET_COLOR, VELOCITY_COLOR, GEODESIC_COLOR,
    DOT_RADIUS, DOT_RADIUS_LARGE, SPHERE_RADIUS, WHITE,
)

SCENE_DURATION = 22.6
N_SOURCE = 8


class ConditionalFlowScene(ThreeDScene):
    def construct(self):
        sphere = make_sphere(opacity=0.12)
        self.set_camera_orientation(phi=DEFAULT_PHI, theta=DEFAULT_THETA)
        self.begin_ambient_camera_rotation(rate=0.02)
        self.add(sphere)

        # Target point
        x1 = np.array([0.0, 0.0, 1.0])
        dot_x1 = make_dot(x1, color=TARGET_COLOR, radius=DOT_RADIUS_LARGE)

        # Source points
        source_pts = uniform_sphere_samples(N_SOURCE, seed=7)
        source_dots = VGroup()
        for pt in source_pts:
            source_dots.add(make_dot(pt, color=SOURCE_COLOR, radius=DOT_RADIUS))

        self.play(FadeIn(dot_x1), run_time=0.5)

        # Label x1
        x1_label = MathTex(r"x_1", font_size=30, color=TARGET_COLOR)
        x1_label.move_to(UP * 3.5 + DOWN * 0.3)
        self.add_fixed_in_frame_mobjects(x1_label)
        self.play(FadeIn(source_dots), Write(x1_label), run_time=1)

        # Draw geodesic curves
        geodesics = VGroup()
        for pt in source_pts:
            curve = make_geodesic_curve(pt, x1, color=GEODESIC_COLOR, stroke_width=2)
            geodesics.add(curve)

        self.play(Create(geodesics), run_time=2)

        # Equation 1: definition
        eq1 = MathTex(
            r"u_t(x_t \mid x_1) = \tfrac{d}{dt}\exp_{x_0}\!\bigl(t \cdot \log_{x_0}(x_1)\bigr)",
            font_size=28, color=WHITE,
        )
        eq1.move_to(DOWN * 3)
        self.add_fixed_in_frame_mobjects(eq1)
        self.play(Write(eq1), run_time=1.5)
        self.wait(1.5)

        # Equation 2: closed form
        eq2 = MathTex(
            r"= \frac{\log_{x_t}(x_1)}{1 - t}",
            font_size=28, color=WHITE,
        )
        eq2.next_to(eq1, RIGHT, buff=0.2)
        self.add_fixed_in_frame_mobjects(eq2)
        self.play(Write(eq2), run_time=1)

        # Animate dots moving along geodesics with velocity arrows
        t_tracker = ValueTracker(0)

        moving_dots = VGroup()
        for pt in source_pts:
            d = Dot3D(
                point=pt * SPHERE_RADIUS,
                color=SOURCE_COLOR,
                radius=DOT_RADIUS,
                resolution=(4, 4),
            )
            moving_dots.add(d)

        arrows = VGroup()
        for _ in range(N_SOURCE):
            a = Arrow3D(
                start=np.array([0, 0, 0]),
                end=np.array([0.001, 0, 0]),
                color=VELOCITY_COLOR,
                thickness=0.012,
                height=0.1,
                base_radius=0.04,
            )
            arrows.add(a)

        self.add(moving_dots, arrows)

        def update_moving(mob):
            t = t_tracker.get_value()
            t_c = min(t, 0.95)
            for i, d in enumerate(mob):
                pos = geodesic_interpolation(source_pts[i], x1, t_c)
                d.move_to(pos * SPHERE_RADIUS)

        def update_arrows(mob):
            t = t_tracker.get_value()
            t_c = min(t, 0.92)
            for i in range(N_SOURCE):
                pos = geodesic_interpolation(source_pts[i], x1, t_c)
                vel = geodesic_velocity(source_pts[i], x1, t_c)
                vel_norm = np.linalg.norm(vel)
                if vel_norm > 0.05:
                    vel_dir = vel / vel_norm * min(vel_norm, 1.5)
                    start = pos * SPHERE_RADIUS
                    end = start + vel_dir * 0.35
                    new_a = Arrow3D(
                        start=start, end=end,
                        color=VELOCITY_COLOR,
                        thickness=0.012,
                        height=0.1,
                        base_radius=0.04,
                    )
                    mob[i].become(new_a)

        moving_dots.add_updater(update_moving)
        arrows.add_updater(update_arrows)

        # Stretch flow to fill narration
        flow_time = SCENE_DURATION - 7.5 - 1.5 - 1
        self.play(
            t_tracker.animate.set_value(1),
            run_time=max(flow_time, 5),
            rate_func=linear,
        )

        moving_dots.remove_updater(update_moving)
        arrows.remove_updater(update_arrows)

        self.wait(0.5)

        self.play(
            FadeOut(geodesics), FadeOut(moving_dots), FadeOut(arrows),
            FadeOut(source_dots), FadeOut(dot_x1), FadeOut(x1_label),
            FadeOut(eq1), FadeOut(eq2),
            run_time=1.5,
        )
