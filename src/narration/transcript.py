"""Full transcript with per-scene text and timing hints."""

SCENES = [
    {
        "id": "s00_intro",
        "text": "Flow matching on spherical manifolds.",
        "duration_hint": 8,
    },
    {
        "id": "s01_why_spheres",
        "text": (
            "Many kinds of data live naturally on the sphere. "
            "Molecular orientations, wind patterns on Earth, "
            "directions in neural state space. "
            "Whenever your data has unit norm or represents directions, "
            "it lives on a spherical manifold, not in flat Euclidean space."
        ),
        "duration_hint": 20,
    },
    {
        "id": "s02_the_problem",
        "text": (
            "If you try to interpolate between two points on the sphere "
            "using a straight line in 3D, the path cuts through the interior. "
            "The interpolated points aren't on the sphere anymore. "
            "We need paths that stay on the surface. Geodesics."
        ),
        "duration_hint": 25,
    },
    {
        "id": "s03_geodesics",
        "text": (
            "On the sphere, the exponential map takes a tangent vector at a point "
            "and walks along the surface in that direction. "
            "The result traces a great circle. "
            "The logarithmic map does the inverse. "
            "Given two points, it returns the tangent vector that connects them. "
            "Together, these give us geodesic interpolation."
        ),
        "duration_hint": 30,
    },
    {
        "id": "s04_flow_matching_idea",
        "text": (
            "The idea of flow matching is simple: "
            "learn a time-dependent velocity field that transports a simple distribution, "
            "like uniform on the sphere, into your target distribution. "
            "At time zero, points are spread uniformly. "
            "At time one, they've concentrated into the target pattern. "
            "The velocity field tells each point which direction to move at each moment."
        ),
        "duration_hint": 35,
    },
    {
        "id": "s05_conditional_flow",
        "text": (
            "To train the model, we use conditional flows. "
            "Pick a target sample x one. "
            "The conditional flow sends any starting point toward x one along a geodesic. "
            "The conditional velocity at x t points toward x one, "
            "scaled by one over one minus t. "
            "The training loss is simple: predict this velocity vector "
            "given the current position and time."
        ),
        "duration_hint": 35,
    },
    {
        "id": "s06_training",
        "text": (
            "Training is straightforward. "
            "Sample a data point, a noise point, and a random time. "
            "Interpolate along the geodesic to get x t, compute the target velocity, "
            "and regress. Over training, the predicted velocity field "
            "aligns with the true conditional velocities."
        ),
        "duration_hint": 20,
    },
    {
        "id": "s07_sampling",
        "text": (
            "At inference time, sample uniformly on the sphere, "
            "then integrate the learned velocity field forward in time. "
            "Points flow along the surface, following the learned dynamics, "
            "and converge to the target distribution. "
            "No straight lines through the interior. "
            "Everything stays on the manifold."
        ),
        "duration_hint": 25,
    },
    {
        "id": "s08_outro",
        "text": (
            "This is Riemannian Flow Matching. "
            "A simple, simulation-free way to learn generative models "
            "on the sphere and other manifolds. "
            "For details, see Chen and Lipman, 2023."
        ),
        "duration_hint": 10,
    },
]
