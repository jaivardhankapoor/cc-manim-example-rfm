"""Scene 1: Why Spheres? — Show sphere with labeled data examples."""

import numpy as np
from manim import (
    ThreeDScene, Text, VGroup, FadeIn, FadeOut,
    DEGREES, UP, DOWN, LEFT, RIGHT, UL, UR, DL, DR, config,
)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.sphere_viz import make_sphere, make_dot_cloud
from src.utils.sphere_math import concentrated_samples
from src.utils.styles import (
    DEFAULT_PHI, DEFAULT_THETA, AMBIENT_ROTATION_RATE,
    GREEN, ORANGE, RED, BLUE, WHITE,
)

SCENE_DURATION = 17.7


class WhySpheresScene(ThreeDScene):
    def construct(self):
        sphere = make_sphere(opacity=0.2)
        self.set_camera_orientation(phi=DEFAULT_PHI, theta=DEFAULT_THETA)
        self.begin_ambient_camera_rotation(rate=AMBIENT_ROTATION_RATE)
        self.add(sphere)

        # Three clusters of data on the sphere
        clusters = [
            (np.array([0.0, 0.0, 1.0]), 15, GREEN, "Molecular\nOrientations"),
            (np.array([1.0, 0.0, 0.0]), 15, ORANGE, "Wind Patterns\non Earth"),
            (np.array([0.0, 1.0, -0.3]), 15, BLUE, "Neural State\nDirections"),
        ]

        all_dots = VGroup()
        labels = []
        for center, kappa, color, label_text in clusters:
            pts = concentrated_samples(center, kappa, 40, seed=hash(label_text) % 2**31)
            dots = make_dot_cloud(pts, color=color, radius=0.04)
            all_dots.add(dots)

            label = Text(label_text, font_size=24, color=color)
            labels.append(label)

        # Pin labels to frame
        positions = [UL + DOWN * 0.5 + RIGHT * 0.5,
                     UR + DOWN * 0.5 + LEFT * 0.5,
                     DL + UP * 0.5 + RIGHT * 0.5]
        for label, pos in zip(labels, positions):
            label.move_to(pos * 2.5)
            self.add_fixed_in_frame_mobjects(label)
            label.set_opacity(0)

        # Animate
        self.play(FadeIn(all_dots), run_time=1.5)

        for label in labels:
            self.play(label.animate.set_opacity(1), run_time=1.0)
            self.wait(2.5)

        remaining = SCENE_DURATION - 1.5 - len(labels) * 3.5 - 2
        self.wait(max(remaining, 1))
        self.play(
            FadeOut(all_dots),
            *[FadeOut(l) for l in labels],
            run_time=1.5,
        )
