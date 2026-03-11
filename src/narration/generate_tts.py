"""Generate TTS audio for each scene using OpenAI's TTS API."""

import json
import subprocess
from pathlib import Path

from openai import OpenAI

# Add parent dirs to path for imports
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.narration.transcript import SCENES


OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "output" / "audio"
TIMINGS_PATH = OUTPUT_DIR.parent / "timings.json"


def get_audio_duration(filepath: Path) -> float:
    """Get duration of an audio file in seconds using ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_format", str(filepath),
        ],
        capture_output=True, text=True,
    )
    info = json.loads(result.stdout)
    return float(info["format"]["duration"])


def generate_all(voice: str = "onyx", model: str = "tts-1-hd"):
    """Generate TTS audio for every scene and write timings.json."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenAI()  # uses OPENAI_API_KEY env var
    timings = {}

    for scene in SCENES:
        scene_id = scene["id"]
        text = scene["text"]
        out_path = OUTPUT_DIR / f"{scene_id}.mp3"

        print(f"Generating TTS for {scene_id}...")
        response = client.audio.speech.create(
            model=model,
            voice=voice,
            input=text,
        )
        response.stream_to_file(str(out_path))

        duration = get_audio_duration(out_path)
        timings[scene_id] = duration
        print(f"  -> {out_path.name}: {duration:.2f}s")

    # Write timings
    with open(TIMINGS_PATH, "w") as f:
        json.dump(timings, f, indent=2)
    print(f"\nTimings written to {TIMINGS_PATH}")

    return timings


if __name__ == "__main__":
    generate_all()
