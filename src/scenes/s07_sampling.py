"""Scene 7: Sampling — The Payoff. Uniform → target via ODE integration."""

import numpy as np
from manim import (
    ThreeDScene, Dot3D, MathTex, Text, VGroup, Rectangle,
    DecimalNumber, ParametricFunction,
    FadeIn, FadeOut, Write, Create,
    ValueTracker,
    DEGREES, UP, DOWN, LEFT, RIGHT, config,
    linear,
)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.sphere_viz import make_sphere
from src.utils.sphere_math import (
    geodesic_interpolation,
    uniform_sphere_samples, concentrated_samples,
)
from src.utils.styles import (
    DEFAULT_PHI, DEFAULT_THETA,
    SOURCE_COLOR, TARGET_COLOR,
    SPHERE_RADIUS, WHITE, GREY, GEODESIC_COLOR,
    time_color_gradient,
)

SCENE_DURATION = 19.8
N_DOTS = 120
N_TRAILS = 8  # show trajectory trails for a few points


class SamplingScene(ThreeDScene):
    def construct(self):
        sphere = make_sphere(opacity=0.10)
        self.set_camera_orientation(phi=DEFAULT_PHI, theta=DEFAULT_THETA)
        self.begin_ambient_camera_rotation(rate=0.03)
        self.add(sphere)

        # Source: uniform, Target: 3 vMF clusters
        source_pts = uniform_sphere_samples(N_DOTS, seed=123)
        target_pts = np.vstack([
            concentrated_samples(np.array([0.0, 0.0, 1.0]), 25, N_DOTS // 3, seed=30),
            concentrated_samples(np.array([0.8, 0.6, 0.0]), 25, N_DOTS // 3, seed=31),
            concentrated_samples(np.array([-0.5, 0.3, -0.8]), 25,
                                 N_DOTS - 2 * (N_DOTS // 3), seed=32),
        ])

        # Create dots
        dots = VGroup()
        for i in range(N_DOTS):
            d = Dot3D(
                point=source_pts[i] * SPHERE_RADIUS,
                color=SOURCE_COLOR,
                radius=0.035,
                resolution=(4, 4),
            )
            dots.add(d)

        self.play(FadeIn(dots), run_time=1)
        self.wait(0.5)

        # Equation
        eq = MathTex(
            r"x_1 = x_0 + \int_0^1 v_\theta(t, x_t)\, dt",
            font_size=32, color=WHITE,
        )
        eq.move_to(UP * 3.3)
        self.add_fixed_in_frame_mobjects(eq)
        self.play(Write(eq), run_time=1)

        # Progress bar
        bar_bg = Rectangle(width=4, height=0.15, color=GREY, fill_opacity=0.3, stroke_width=1)
        bar_bg.move_to(DOWN * 3.3)
        bar_fill = Rectangle(width=0.01, height=0.15, color=SOURCE_COLOR, fill_opacity=0.8, stroke_width=0)
        bar_fill.move_to(bar_bg.get_left(), aligned_edge=LEFT)
        t_label = DecimalNumber(0, num_decimal_places=2, font_size=24, color=WHITE)
        t_text = Text("t = ", font_size=24, color=WHITE)
        t_text.next_to(bar_bg, RIGHT, buff=0.3)
        t_label.next_to(t_text, RIGHT, buff=0.1)

        self.add_fixed_in_frame_mobjects(bar_bg, bar_fill, t_label, t_text)

        # Trail curves for a few particles
        rng = np.random.default_rng(42)
        trail_indices = rng.choice(N_DOTS, N_TRAILS, replace=False)
        trail_colors = [GEODESIC_COLOR] * N_TRAILS

        trails = VGroup()
        for j, idx in enumerate(trail_indices):
            curve = ParametricFunction(
                lambda t, _i=idx: geodesic_interpolation(
                    source_pts[_i], target_pts[_i], t
                ) * SPHERE_RADIUS,
                t_range=[0, 1, 0.02],
                color=GEODESIC_COLOR,
                stroke_width=1.5,
                stroke_opacity=0.5,
            )
            trails.add(curve)

        self.play(Create(trails), run_time=1)

        # Time tracker + updaters
        t_tracker = ValueTracker(0)

        def update_dots(mob):
            t = t_tracker.get_value()
            for i, d in enumerate(mob):
                pos = geodesic_interpolation(source_pts[i], target_pts[i], t)
                d.move_to(pos * SPHERE_RADIUS)
                d.set_color(time_color_gradient(t))

        def update_bar(mob):
            t = t_tracker.get_value()
            mob.stretch_to_fit_width(max(0.01, t * 4))
            mob.move_to(bar_bg.get_left(), aligned_edge=LEFT)
            mob.set_color(time_color_gradient(t))

        def update_t_label(mob):
            mob.set_value(t_tracker.get_value())

        dots.add_updater(update_dots)
        bar_fill.add_updater(update_bar)
        t_label.add_updater(update_t_label)

        # Main flow animation — stretch to fill narration
        flow_time = SCENE_DURATION - 3.5 - 1.5 - 1.5  # setup - cleanup - hold
        self.play(
            t_tracker.animate.set_value(1),
            run_time=max(flow_time, 8),
            rate_func=linear,
        )

        dots.remove_updater(update_dots)
        bar_fill.remove_updater(update_bar)
        t_label.remove_updater(update_t_label)

        # Hold on final result with camera rotation
        self.wait(1)

        self.play(
            FadeOut(dots), FadeOut(trails), FadeOut(eq),
            FadeOut(bar_bg), FadeOut(bar_fill), FadeOut(t_label), FadeOut(t_text),
            run_time=1.5,
        )
