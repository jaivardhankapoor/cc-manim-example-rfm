"""Scene 6: Training — show loss alignment."""

import numpy as np
from manim import (
    ThreeDScene, Dot3D, Arrow3D, MathTex, Text, VGroup,
    FadeIn, FadeOut, Write, Transform,
    DEGREES, UP, DOWN, LEFT, RIGHT, config,
)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.sphere_viz import make_sphere, make_dot
from src.utils.sphere_math import (
    geodesic_interpolation, geodesic_velocity,
    uniform_sphere_samples, concentrated_samples, normalize,
    project_tangent,
)
from src.utils.styles import (
    DEFAULT_PHI, DEFAULT_THETA,
    SOURCE_COLOR, TARGET_COLOR, GEODESIC_COLOR, PREDICTED_COLOR, VELOCITY_COLOR,
    DOT_RADIUS, DOT_RADIUS_LARGE, SPHERE_RADIUS, WHITE, ORANGE, GREEN,
)

SCENE_DURATION = 17.9
N_POINTS = 6


class TrainingScene(ThreeDScene):
    def construct(self):
        sphere = make_sphere(opacity=0.12)
        self.set_camera_orientation(phi=DEFAULT_PHI, theta=DEFAULT_THETA)
        self.add(sphere)

        # Training loss equation
        eq_loss = MathTex(
            r"\mathcal{L} = \mathbb{E}_{t, x_0, x_1}"
            r"\bigl\|v_\theta(t, x_t) - u_t(x_t \mid x_1)\bigr\|^2",
            font_size=30, color=WHITE,
        )
        eq_loss.move_to(UP * 3.3)
        self.add_fixed_in_frame_mobjects(eq_loss)
        self.play(Write(eq_loss), run_time=1.5)

        # Sample some points at t=0.5 along geodesics
        rng = np.random.default_rng(99)
        source_pts = uniform_sphere_samples(N_POINTS, seed=99)
        target_pts = concentrated_samples(np.array([0.0, 0.0, 1.0]), 15, N_POINTS, seed=99)
        t_val = 0.5

        # Compute x_t and true velocity
        x_ts = []
        true_vels = []
        for i in range(N_POINTS):
            x_t = geodesic_interpolation(source_pts[i], target_pts[i], t_val)
            u_t = geodesic_velocity(source_pts[i], target_pts[i], t_val)
            x_ts.append(x_t)
            true_vels.append(u_t)

        # Show points
        dots = VGroup()
        for x_t in x_ts:
            dots.add(make_dot(x_t, color=WHITE, radius=DOT_RADIUS))
        self.play(FadeIn(dots), run_time=0.5)

        # True velocity arrows (green)
        true_arrows = VGroup()
        for i in range(N_POINTS):
            vel = true_vels[i]
            vel_norm = np.linalg.norm(vel)
            if vel_norm > 0.01:
                vel_dir = vel / vel_norm * min(vel_norm, 1.2)
                start = x_ts[i] * SPHERE_RADIUS
                end = start + vel_dir * 0.45
                a = Arrow3D(start=start, end=end, color=GREEN,
                            thickness=0.015, height=0.12, base_radius=0.05)
            else:
                a = Arrow3D(start=np.zeros(3), end=np.array([0.001, 0, 0]),
                            color=GREEN, thickness=0.015, height=0.12, base_radius=0.05)
            true_arrows.add(a)

        # Labels
        true_label = MathTex(r"u_t", font_size=28, color=GREEN)
        true_label.move_to(DOWN * 3 + LEFT * 2)
        pred_label = MathTex(r"v_\theta", font_size=28, color=ORANGE)
        pred_label.move_to(DOWN * 3 + RIGHT * 2)
        self.add_fixed_in_frame_mobjects(true_label, pred_label)

        self.play(FadeIn(true_arrows), Write(true_label), Write(pred_label), run_time=1)

        # Predicted velocity arrows — start random, converge to true
        # Generate initial random predictions
        pred_directions = []
        for i in range(N_POINTS):
            rand_v = rng.standard_normal(3)
            rand_v = project_tangent(x_ts[i], rand_v)
            rand_v = rand_v / np.linalg.norm(rand_v) * np.linalg.norm(true_vels[i])
            pred_directions.append(rand_v)

        pred_arrows = VGroup()
        for i in range(N_POINTS):
            vel = pred_directions[i]
            vel_norm = np.linalg.norm(vel)
            if vel_norm > 0.01:
                vel_dir = vel / vel_norm * min(vel_norm, 1.2)
                start = x_ts[i] * SPHERE_RADIUS
                end = start + vel_dir * 0.45
                a = Arrow3D(start=start, end=end, color=ORANGE,
                            thickness=0.015, height=0.12, base_radius=0.05)
            else:
                a = Arrow3D(start=np.zeros(3), end=np.array([0.001, 0, 0]),
                            color=ORANGE, thickness=0.015, height=0.12, base_radius=0.05)
            pred_arrows.add(a)

        self.play(FadeIn(pred_arrows), run_time=0.5)

        # Animate convergence over 3 "training steps"
        before_label = Text("Before Training", font_size=24, color=ORANGE)
        before_label.move_to(DOWN * 2.5)
        self.add_fixed_in_frame_mobjects(before_label)
        self.play(FadeIn(before_label), run_time=0.3)
        self.wait(1.5)
        self.play(FadeOut(before_label), run_time=0.3)

        for step in range(3):
            alpha = (step + 1) / 3.0
            new_pred_arrows = VGroup()
            for i in range(N_POINTS):
                interp_vel = (1 - alpha) * pred_directions[i] + alpha * true_vels[i]
                vel_norm = np.linalg.norm(interp_vel)
                if vel_norm > 0.01:
                    vel_dir = interp_vel / vel_norm * min(vel_norm, 1.2)
                    start = x_ts[i] * SPHERE_RADIUS
                    end = start + vel_dir * 0.45
                    a = Arrow3D(start=start, end=end,
                                color=ORANGE if alpha < 0.9 else GREEN,
                                thickness=0.015, height=0.12, base_radius=0.05)
                else:
                    a = Arrow3D(start=np.zeros(3), end=np.array([0.001, 0, 0]),
                                color=ORANGE, thickness=0.015, height=0.12, base_radius=0.05)
                new_pred_arrows.add(a)
            self.play(Transform(pred_arrows, new_pred_arrows), run_time=1.2)

        after_label = Text("After Training", font_size=24, color=GREEN)
        after_label.move_to(DOWN * 2.5)
        self.add_fixed_in_frame_mobjects(after_label)
        self.play(FadeIn(after_label), run_time=0.3)

        remaining = SCENE_DURATION - 10 - 2
        self.wait(max(remaining, 1))

        self.play(
            FadeOut(dots), FadeOut(true_arrows), FadeOut(pred_arrows),
            FadeOut(eq_loss), FadeOut(true_label), FadeOut(pred_label),
            FadeOut(after_label),
            run_time=1.5,
        )
