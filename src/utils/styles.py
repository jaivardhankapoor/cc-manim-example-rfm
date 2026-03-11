"""Shared visual styles and constants for the explainer video."""

from manim import (
    BLUE, BLUE_D, BLUE_E, RED, RED_D, GREEN, YELLOW, YELLOW_D,
    ORANGE, WHITE, GREY, BLACK, GOLD,
    DEGREES, interpolate_color, color_gradient,
)

# ── Sphere appearance ──────────────────────────────────────────────────────
SPHERE_OPACITY = 0.15
SPHERE_OPACITY_MED = 0.25
SPHERE_RESOLUTION = (32, 32)
SPHERE_RADIUS = 2.0
SPHERE_COLOR = BLUE_E
SPHERE_STROKE_WIDTH = 0.3
SPHERE_STROKE_COLOR = BLUE_D

# ── Dot sizes ──────────────────────────────────────────────────────────────
DOT_RADIUS = 0.06
DOT_RADIUS_LARGE = 0.10
DOT_RESOLUTION = (4, 4)  # low-poly for performance

# ── Colors ─────────────────────────────────────────────────────────────────
SOURCE_COLOR = BLUE
TARGET_COLOR = RED
GEODESIC_COLOR = GREEN
WRONG_PATH_COLOR = RED_D
VELOCITY_COLOR = YELLOW_D
PREDICTED_COLOR = ORANGE
TANGENT_PLANE_COLOR = YELLOW
EQUATION_COLOR = WHITE

# ── Camera defaults ────────────────────────────────────────────────────────
DEFAULT_PHI = 70 * DEGREES
DEFAULT_THETA = -45 * DEGREES
AMBIENT_ROTATION_RATE = 0.03  # radians per second

# ── Arrow sizing ───────────────────────────────────────────────────────────
ARROW_SCALE = 0.5
ARROW_THICKNESS = 0.02

# ── Color interpolation ───────────────────────────────────────────────────
def time_color(t, c0=BLUE, c1=RED):
    """Interpolate between two colors based on time t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    return interpolate_color(c0, c1, t)


# Pre-computed color gradient for efficiency
TIME_GRADIENT = color_gradient([BLUE, YELLOW, RED], 50)

def time_color_gradient(t):
    """Get color from blue->yellow->red gradient at time t in [0,1]."""
    t = max(0.0, min(1.0, t))
    idx = int(t * (len(TIME_GRADIENT) - 1))
    return TIME_GRADIENT[idx]
