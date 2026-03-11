"""Scene 2: The Problem — Straight Lines Fail on the sphere."""

import numpy as np
from manim import (
    ThreeDScene, Dot3D, MathTex, Text, VGroup,
    FadeIn, FadeOut, Create, MoveAlongPath,
    DEGREES, UP, DOWN, config,
)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.sphere_viz import (
    make_sphere, make_dot, make_geodesic_curve, make_straight_line_curve,
)
from src.utils.styles import (
    DEFAULT_PHI, DEFAULT_THETA, AMBIENT_ROTATION_RATE,
    SOURCE_COLOR, TARGET_COLOR, GEODESIC_COLOR, WRONG_PATH_COLOR,
    DOT_RADIUS_LARGE, SPHERE_RADIUS, WHITE, RED,
)

SCENE_DURATION = 16.5


class TheProblemScene(ThreeDScene):
    def construct(self):
        sphere = make_sphere(opacity=0.2)
        self.set_camera_orientation(phi=DEFAULT_PHI, theta=DEFAULT_THETA)
        self.begin_ambient_camera_rotation(rate=0.02)
        self.add(sphere)

        # Two well-separated points on the sphere
        p = np.array([0.0, 0.0, 1.0])   # north pole
        q = np.array([1.0, 0.0, 0.0])   # equator

        dot_p = make_dot(p, color=SOURCE_COLOR, radius=DOT_RADIUS_LARGE)
        dot_q = make_dot(q, color=TARGET_COLOR, radius=DOT_RADIUS_LARGE)

        self.play(FadeIn(dot_p), FadeIn(dot_q), run_time=1)

        # --- Straight line (WRONG) ---
        straight_line = make_straight_line_curve(p, q, color=WRONG_PATH_COLOR, stroke_width=4)

        self.play(Create(straight_line), run_time=1.5)

        # Animate dot along straight line
        moving_dot_bad = Dot3D(
            point=np.array(p) * SPHERE_RADIUS,
            color=RED,
            radius=DOT_RADIUS_LARGE,
            resolution=(4, 4),
        )
        self.play(MoveAlongPath(moving_dot_bad, straight_line, run_time=2.5))

        # Warning text
        warning = Text("This path leaves the sphere!", font_size=30, color=RED)
        warning.move_to(UP * 3)
        self.add_fixed_in_frame_mobjects(warning)
        self.play(FadeIn(warning), run_time=0.5)
        self.wait(1.5)

        # Clean up bad path
        self.play(
            FadeOut(straight_line), FadeOut(moving_dot_bad), FadeOut(warning),
            run_time=1,
        )

        # --- Geodesic (CORRECT) ---
        geodesic = make_geodesic_curve(p, q, color=GEODESIC_COLOR, stroke_width=4)

        self.play(Create(geodesic), run_time=1.5)

        # Animate dot along geodesic
        moving_dot_good = Dot3D(
            point=np.array(p) * SPHERE_RADIUS,
            color=GEODESIC_COLOR,
            radius=DOT_RADIUS_LARGE,
            resolution=(4, 4),
        )
        self.play(MoveAlongPath(moving_dot_good, geodesic, run_time=2.5))

        # Success text
        success = Text("Geodesic stays on the surface!", font_size=30, color=GEODESIC_COLOR)
        success.move_to(UP * 3)
        self.add_fixed_in_frame_mobjects(success)
        self.play(FadeIn(success), run_time=0.5)

        remaining = SCENE_DURATION - 12.5 - 1
        self.wait(max(remaining, 1))

        self.play(
            FadeOut(geodesic), FadeOut(moving_dot_good),
            FadeOut(dot_p), FadeOut(dot_q), FadeOut(success),
            run_time=1,
        )
