"""Scene 4: The Flow Matching Idea — uniform → target distribution."""

import numpy as np
from manim import (
    ThreeDScene, Dot3D, Arrow3D, MathTex, Text, VGroup, Rectangle,
    DecimalNumber,
    FadeIn, FadeOut, Write, Create,
    ValueTracker,
    DEGREES, UP, DOWN, LEFT, RIGHT, config,
    linear,
)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.sphere_viz import make_sphere, make_velocity_arrow
from src.utils.sphere_math import (
    geodesic_interpolation, geodesic_velocity,
    uniform_sphere_samples, concentrated_samples,
)
from src.utils.styles import (
    DEFAULT_PHI, DEFAULT_THETA, AMBIENT_ROTATION_RATE,
    SOURCE_COLOR, TARGET_COLOR, VELOCITY_COLOR,
    SPHERE_RADIUS, WHITE, GREY, time_color,
)

SCENE_DURATION = 23.8
N_DOTS = 80
N_ARROWS = 10  # show velocity arrows on a subset


class FlowMatchingIdeaScene(ThreeDScene):
    def construct(self):
        sphere = make_sphere(opacity=0.12)
        self.set_camera_orientation(phi=DEFAULT_PHI, theta=DEFAULT_THETA)
        self.begin_ambient_camera_rotation(rate=0.02)
        self.add(sphere)

        # Source: uniform, Target: two vMF clusters
        rng = np.random.default_rng(42)
        source_pts = uniform_sphere_samples(N_DOTS, seed=42)
        target_pts = np.vstack([
            concentrated_samples(np.array([0.0, 0.0, 1.0]), 20, N_DOTS // 2, seed=10),
            concentrated_samples(np.array([0.0, 1.0, -0.3]), 20, N_DOTS // 2, seed=20),
        ])

        # Create dots
        dots = VGroup()
        for i in range(N_DOTS):
            d = Dot3D(
                point=source_pts[i] * SPHERE_RADIUS,
                color=SOURCE_COLOR,
                radius=0.04,
                resolution=(4, 4),
            )
            dots.add(d)

        self.play(FadeIn(dots), run_time=1)

        # Equation
        eq = MathTex(
            r"v_\theta(t, x) : [0,1] \times S^2 \to TS^2",
            font_size=32, color=WHITE,
        )
        eq.move_to(UP * 3.3)
        self.add_fixed_in_frame_mobjects(eq)
        self.play(Write(eq), run_time=1)

        # Progress bar pinned to frame
        bar_bg = Rectangle(width=4, height=0.15, color=GREY, fill_opacity=0.3, stroke_width=1)
        bar_bg.move_to(DOWN * 3.3)
        bar_fill = Rectangle(width=0.01, height=0.15, color=SOURCE_COLOR, fill_opacity=0.8, stroke_width=0)
        bar_fill.move_to(bar_bg.get_left(), aligned_edge=LEFT)
        t_label = DecimalNumber(0, num_decimal_places=2, font_size=24, color=WHITE)
        t_label.next_to(bar_bg, RIGHT, buff=0.2)
        t_text = Text("t = ", font_size=24, color=WHITE)
        t_text.next_to(t_label, LEFT, buff=0.1)

        self.add_fixed_in_frame_mobjects(bar_bg, bar_fill, t_label, t_text)

        # Time tracker
        t_tracker = ValueTracker(0)

        # Velocity arrows (on a subset of dots)
        arrow_indices = rng.choice(N_DOTS, N_ARROWS, replace=False)
        arrows = VGroup()
        for _ in range(N_ARROWS):
            a = Arrow3D(
                start=np.array([0, 0, 0]),
                end=np.array([0.001, 0, 0]),
                color=VELOCITY_COLOR,
                thickness=0.012,
                height=0.1,
                base_radius=0.04,
            )
            arrows.add(a)

        self.add(arrows)

        # Updaters
        def update_dots(mob):
            t = t_tracker.get_value()
            for i, d in enumerate(mob):
                pos = geodesic_interpolation(source_pts[i], target_pts[i], t)
                d.move_to(pos * SPHERE_RADIUS)
                d.set_color(time_color(t))

        def update_bar(mob):
            t = t_tracker.get_value()
            mob.stretch_to_fit_width(max(0.01, t * 4))
            mob.move_to(bar_bg.get_left(), aligned_edge=LEFT)
            mob.set_color(time_color(t))

        def update_t_label(mob):
            mob.set_value(t_tracker.get_value())

        def update_arrows(mob):
            t = t_tracker.get_value()
            t_clamped = min(t, 0.95)
            for j, idx in enumerate(arrow_indices):
                pos = geodesic_interpolation(source_pts[idx], target_pts[idx], t_clamped)
                vel = geodesic_velocity(source_pts[idx], target_pts[idx], t_clamped)
                vel_norm = np.linalg.norm(vel)
                if vel_norm > 0.05:
                    vel_dir = vel / vel_norm * min(vel_norm, 1.5)
                    start = pos * SPHERE_RADIUS
                    end = start + vel_dir * 0.4
                    new_arrow = Arrow3D(
                        start=start, end=end,
                        color=VELOCITY_COLOR,
                        thickness=0.012,
                        height=0.1,
                        base_radius=0.04,
                    )
                    mob[j].become(new_arrow)

        dots.add_updater(update_dots)
        bar_fill.add_updater(update_bar)
        t_label.add_updater(update_t_label)
        arrows.add_updater(update_arrows)

        # Animate flow — stretch to fill narration time
        flow_time = SCENE_DURATION - 2 - 1.5 - 1  # setup - cleanup - padding
        self.play(
            t_tracker.animate.set_value(1),
            run_time=max(flow_time, 8),
            rate_func=linear,
        )

        dots.remove_updater(update_dots)
        bar_fill.remove_updater(update_bar)
        t_label.remove_updater(update_t_label)
        arrows.remove_updater(update_arrows)

        self.wait(0.5)

        self.play(
            FadeOut(dots), FadeOut(arrows), FadeOut(eq),
            FadeOut(bar_bg), FadeOut(bar_fill), FadeOut(t_label), FadeOut(t_text),
            run_time=1.5,
        )
