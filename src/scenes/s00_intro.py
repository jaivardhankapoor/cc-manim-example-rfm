"""Scene 0: Title card — rotating sphere with glowing dots."""

import numpy as np
from manim import (
    ThreeDScene, MathTex, Text, VGroup, FadeIn, FadeOut,
    Write, DEGREES, UP, DOWN, config,
)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.sphere_viz import make_sphere, make_dot_cloud
from src.utils.sphere_math import uniform_sphere_samples
from src.utils.styles import (
    DEFAULT_PHI, DEFAULT_THETA, AMBIENT_ROTATION_RATE,
    SOURCE_COLOR, GOLD, WHITE,
)

# Duration can be overridden by render.py
SCENE_DURATION = 4.4


class IntroScene(ThreeDScene):
    def construct(self):
        # Sphere with scattered dots
        sphere = make_sphere(opacity=0.2)
        pts = uniform_sphere_samples(60, seed=42)
        dots = make_dot_cloud(pts, color=SOURCE_COLOR, radius=0.04)

        self.set_camera_orientation(phi=DEFAULT_PHI, theta=DEFAULT_THETA)
        self.begin_ambient_camera_rotation(rate=AMBIENT_ROTATION_RATE)

        self.add(sphere, dots)

        # Title text pinned to frame
        title = Text(
            "Flow Matching on\nSpherical Manifolds",
            font_size=48,
            color=WHITE,
        ).move_to(DOWN * 0.5)
        self.add_fixed_in_frame_mobjects(title)
        title.set_opacity(0)

        self.play(title.animate.set_opacity(1), run_time=1.5)
        self.wait(max(SCENE_DURATION - 3, 0.5))
        self.play(FadeOut(title), run_time=1)
        self.wait(0.3)
