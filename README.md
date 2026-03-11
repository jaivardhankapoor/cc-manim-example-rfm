# Riemannian Flow Matching — Explainer Video

> **This is a quick experiment in using [Claude Code](https://docs.anthropic.com/en/docs/claude-code) to generate narrated math explainer videos from scratch.** The entire project — scene scripts, differential geometry utilities, TTS narration pipeline, and render orchestration — was produced in a single Claude Code session. It's rough around the edges and not meant as a polished production; the point is to show what's possible when you point an AI coding agent at manim + OpenAI TTS and give it a paper to explain.

A ~2.5 minute animated explainer of [Riemannian Flow Matching](https://arxiv.org/abs/2302.03660) (Chen & Lipman, 2023), built with [manim](https://www.manim.community/) and narrated with OpenAI TTS.

## What it covers

1. **Why spheres** — data with unit norm lives on S², not in flat space
2. **Straight lines fail** — Euclidean interpolation leaves the manifold
3. **Geodesics & the exponential map** — great circles, log/exp maps, geodesic interpolation
4. **Flow matching idea** — learn a velocity field transporting uniform → target on S²
5. **Conditional flows** — geodesic-based training signal with closed-form velocity
6. **Training** — MSE regression on conditional velocities
7. **Sampling** — ODE integration on the sphere at inference time

## Quick start

```bash
# Install dependencies
uv sync

# Render everything (TTS + manim + ffmpeg combine)
uv run python src/render.py -q l          # low quality, fast
uv run python src/render.py -q m          # 720p30
uv run python src/render.py -q h          # 1080p60

# Render a single scene
uv run python src/render.py --scene s02_the_problem -q l

# Skip TTS (reuse existing audio)
uv run python src/render.py --skip-tts -q m
```

Requires `OPENAI_API_KEY` env var for TTS generation. Use `--skip-tts` to skip narration if you don't have one.

## Project structure

```
src/
├── scenes/             # One manim Scene class per video segment
│   ├── s00_intro.py
│   ├── s01_why_spheres.py
│   ├── s02_the_problem.py
│   ├── s03_geodesics.py
│   ├── s04_flow_matching_idea.py
│   ├── s05_conditional_flow.py
│   ├── s06_training.py
│   ├── s07_sampling.py
│   └── s08_outro.py
├── utils/
│   ├── sphere_math.py  # exp_map, log_map, geodesic interpolation, vMF sampling
│   ├── sphere_viz.py   # Dot clouds, geodesic curves, tangent planes, arrows
│   └── styles.py       # Colors, sizes, camera defaults
├── narration/
│   ├── transcript.py   # Per-scene narration text
│   └── generate_tts.py # OpenAI TTS API → per-scene MP3 files
└── render.py           # Master pipeline: TTS → manim → ffmpeg → final.mp4

output/
├── audio/              # Generated TTS audio (committed)
└── final.mp4           # Combined video with narration (committed)
```

## How it works

1. **TTS first** — `generate_tts.py` calls the OpenAI TTS API for each scene's narration, producing per-scene MP3 files and a `timings.json` with actual audio durations
2. **Manim render** — each scene's duration is tuned to match its audio, then rendered individually via `manim render`
3. **ffmpeg stitch** — per-scene video + audio are combined (with a 0.5s narration delay), then all scenes are concatenated into `output/final.mp4`

## Dependencies

- Python 3.12+
- [manim](https://docs.manim.community/) (Community Edition)
- numpy, scipy, openai, pillow
- ffmpeg (system install)

## References

- Chen, R. T. Q., & Lipman, Y. (2023). *Riemannian Flow Matching on General Geometries*. arXiv:2302.03660
