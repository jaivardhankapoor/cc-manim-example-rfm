"""Scene 8: Outro — summary and citation."""

import numpy as np
from manim import (
    ThreeDScene, MathTex, Text, VGroup,
    FadeIn, FadeOut,
    DEGREES, UP, DOWN, config,
)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.sphere_viz import make_sphere, make_dot_cloud
from src.utils.sphere_math import concentrated_samples
from src.utils.styles import (
    DEFAULT_PHI, DEFAULT_THETA, AMBIENT_ROTATION_RATE,
    TARGET_COLOR, WHITE,
)

SCENE_DURATION = 12.8


class OutroScene(ThreeDScene):
    def construct(self):
        sphere = make_sphere(opacity=0.15)
        self.set_camera_orientation(phi=DEFAULT_PHI, theta=DEFAULT_THETA)
        self.begin_ambient_camera_rotation(rate=AMBIENT_ROTATION_RATE)
        self.add(sphere)

        # Final distribution on sphere
        pts = np.vstack([
            concentrated_samples(np.array([0.0, 0.0, 1.0]), 25, 40, seed=50),
            concentrated_samples(np.array([0.8, 0.6, 0.0]), 25, 40, seed=51),
        ])
        dots = make_dot_cloud(pts, color=TARGET_COLOR, radius=0.04)
        self.add(dots)

        # Title
        title = Text(
            "Riemannian Flow Matching",
            font_size=40,
            color=WHITE,
        )
        title.move_to(UP * 2.8)
        self.add_fixed_in_frame_mobjects(title)

        # Key equations
        eq = MathTex(
            r"x_t = \exp_{x_0}(t \cdot \log_{x_0}(x_1))",
            font_size=30, color=WHITE,
        )
        eq.move_to(DOWN * 2.5)
        self.add_fixed_in_frame_mobjects(eq)

        # Citation
        cite = Text(
            "Chen & Lipman, 2023",
            font_size=24,
            color=WHITE,
            slant="ITALIC",
        )
        cite.move_to(DOWN * 3.2)
        self.add_fixed_in_frame_mobjects(cite)

        # Fade everything in
        title.set_opacity(0)
        eq.set_opacity(0)
        cite.set_opacity(0)

        self.play(
            title.animate.set_opacity(1),
            eq.animate.set_opacity(1),
            run_time=1.5,
        )
        self.play(cite.animate.set_opacity(1), run_time=1)

        self.wait(SCENE_DURATION - 4)

        self.play(
            FadeOut(title), FadeOut(eq), FadeOut(cite),
            FadeOut(dots),
            run_time=1.5,
        )
