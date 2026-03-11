"""Master render script: generate TTS, render scenes, combine with ffmpeg."""

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
SCENES_OUT = OUTPUT_DIR / "scenes"
AUDIO_DIR = OUTPUT_DIR / "audio"
TIMINGS_PATH = OUTPUT_DIR / "timings.json"

# Scene definitions: (scene_id, module_path, class_name)
SCENE_DEFS = [
    ("s00_intro", "src/scenes/s00_intro.py", "IntroScene"),
    ("s01_why_spheres", "src/scenes/s01_why_spheres.py", "WhySpheresScene"),
    ("s02_the_problem", "src/scenes/s02_the_problem.py", "TheProblemScene"),
    ("s03_geodesics", "src/scenes/s03_geodesics.py", "GeodesicsScene"),
    ("s04_flow_matching_idea", "src/scenes/s04_flow_matching_idea.py", "FlowMatchingIdeaScene"),
    ("s05_conditional_flow", "src/scenes/s05_conditional_flow.py", "ConditionalFlowScene"),
    ("s06_training", "src/scenes/s06_training.py", "TrainingScene"),
    ("s07_sampling", "src/scenes/s07_sampling.py", "SamplingScene"),
    ("s08_outro", "src/scenes/s08_outro.py", "OutroScene"),
]


def step_generate_tts():
    """Step 1: Generate TTS audio and get actual durations."""
    print("\n=== Step 1: Generating TTS audio ===")
    result = subprocess.run(
        [sys.executable, "src/narration/generate_tts.py"],
        cwd=str(PROJECT_ROOT),
    )
    if result.returncode != 0:
        print("WARNING: TTS generation failed. Continuing with default durations.")
        return None

    with open(TIMINGS_PATH) as f:
        timings = json.load(f)
    print(f"Timings: {timings}")
    return timings


def step_render_scenes(quality="m"):
    """Step 2: Render each manim scene."""
    print(f"\n=== Step 2: Rendering manim scenes (quality: -{quality}) ===")
    SCENES_OUT.mkdir(parents=True, exist_ok=True)

    for scene_id, module_path, class_name in SCENE_DEFS:
        print(f"\nRendering {scene_id} ({class_name})...")
        cmd = [
            sys.executable, "-m", "manim", "render",
            f"-q{quality}",
            "--disable_caching",
            "--media_dir", str(OUTPUT_DIR / "manim_media"),
            str(PROJECT_ROOT / module_path),
            class_name,
        ]
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        if result.returncode != 0:
            print(f"ERROR: Failed to render {scene_id}")
            continue

    # Find rendered files and copy/symlink to output/scenes/
    _collect_rendered_videos(quality)


def _collect_rendered_videos(quality):
    """Find manim output videos and link them into output/scenes/."""
    quality_map = {"l": "480p15", "m": "720p30", "h": "1080p60"}
    quality_dir = quality_map.get(quality, "720p30")
    media_dir = OUTPUT_DIR / "manim_media" / "videos"

    for scene_id, module_path, class_name in SCENE_DEFS:
        module_name = Path(module_path).stem
        # Manim outputs to media/videos/<module_name>/<quality>/<ClassName>.mp4
        video_path = media_dir / module_name / quality_dir / f"{class_name}.mp4"
        if not video_path.exists():
            # Try partial quality match
            parent = media_dir / module_name
            if parent.exists():
                for d in parent.iterdir():
                    candidate = d / f"{class_name}.mp4"
                    if candidate.exists():
                        video_path = candidate
                        break

        out_path = SCENES_OUT / f"{scene_id}.mp4"
        if video_path.exists():
            # Copy to output/scenes/
            subprocess.run(["cp", str(video_path), str(out_path)])
            print(f"  {scene_id}: {out_path}")
        else:
            print(f"  WARNING: Video not found for {scene_id} (looked at {video_path})")


def step_combine_audio():
    """Step 3: Overlay per-scene audio onto video."""
    print("\n=== Step 3: Combining audio and video ===")

    for scene_id, _, _ in SCENE_DEFS:
        video_path = SCENES_OUT / f"{scene_id}.mp4"
        audio_path = AUDIO_DIR / f"{scene_id}.mp3"
        out_path = SCENES_OUT / f"{scene_id}_narrated.mp4"

        if not video_path.exists():
            print(f"  Skipping {scene_id}: no video")
            continue

        if audio_path.exists():
            # Combine video + audio
            cmd = [
                "ffmpeg", "-y",
                "-i", str(video_path),
                "-i", str(audio_path),
                "-c:v", "copy",
                "-c:a", "aac",
                "-shortest",
                str(out_path),
            ]
            subprocess.run(cmd, capture_output=True)
            print(f"  {scene_id}: narrated -> {out_path}")
        else:
            # No audio — just copy with silent audio track
            cmd = [
                "ffmpeg", "-y",
                "-i", str(video_path),
                "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                "-c:v", "copy",
                "-c:a", "aac",
                "-shortest",
                str(out_path),
            ]
            subprocess.run(cmd, capture_output=True)
            print(f"  {scene_id}: silent -> {out_path}")


def step_concat_final():
    """Step 4: Concatenate all narrated scenes into final video."""
    print("\n=== Step 4: Concatenating final video ===")

    filelist_path = SCENES_OUT / "filelist.txt"
    with open(filelist_path, "w") as f:
        for scene_id, _, _ in SCENE_DEFS:
            narrated = SCENES_OUT / f"{scene_id}_narrated.mp4"
            if narrated.exists():
                f.write(f"file '{narrated.name}'\n")

    final_path = OUTPUT_DIR / "final.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(filelist_path),
        "-c", "copy",
        str(final_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print(f"\nFinal video: {final_path}")
    else:
        print(f"ERROR concatenating: {result.stderr}")
        # Try re-encoding
        print("Trying re-encode concat...")
        cmd2 = [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(filelist_path),
            "-c:v", "libx264", "-crf", "23",
            "-c:a", "aac",
            str(final_path),
        ]
        result2 = subprocess.run(cmd2, capture_output=True, text=True)
        if result2.returncode == 0:
            print(f"\nFinal video (re-encoded): {final_path}")
        else:
            print(f"ERROR: {result2.stderr}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Render flow matching explainer video")
    parser.add_argument("-q", "--quality", default="m", choices=["l", "m", "h"],
                        help="Render quality: l=480p, m=720p, h=1080p")
    parser.add_argument("--skip-tts", action="store_true",
                        help="Skip TTS generation")
    parser.add_argument("--skip-render", action="store_true",
                        help="Skip manim rendering")
    parser.add_argument("--skip-audio", action="store_true",
                        help="Skip audio combination")
    parser.add_argument("--scene", type=str, default=None,
                        help="Render only a specific scene (e.g. s02_the_problem)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SCENES_OUT.mkdir(parents=True, exist_ok=True)

    if not args.skip_tts:
        step_generate_tts()

    if not args.skip_render:
        if args.scene:
            # Render just one scene
            global SCENE_DEFS
            SCENE_DEFS = [s for s in SCENE_DEFS if s[0] == args.scene]
        step_render_scenes(quality=args.quality)

    if not args.skip_audio:
        step_combine_audio()

    step_concat_final()


if __name__ == "__main__":
    main()
