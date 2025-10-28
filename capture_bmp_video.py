"""
Utility script to capture BMP frames from a network camera and assemble them into an MP4.

Requirements:
    pip install requests opencv-python
    pip install google-generativeai python-dotenv  # required for --explain
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import requests

try:  # Prefer python-dotenv for local development, but fall back gracefully.
    from dotenv import load_dotenv  # type: ignore
except ImportError:  # python-dotenv is optional; skip .env loading if unavailable.
    load_dotenv = None  # type: ignore


def fetch_bmp_frame(url: str, timeout: float) -> np.ndarray:
    """Download a BMP image and decode it into an OpenCV BGR frame."""
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()

    # Convert the response body into a numpy buffer so OpenCV can decode it.
    buffer = np.frombuffer(response.content, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Unable to decode BMP data from response.")
    return frame


def collect_frames(url: str, frame_count: int, interval: float, timeout: float) -> List[np.ndarray]:
    """Poll the camera at the requested cadence and collect frames."""
    frames: List[np.ndarray] = []
    for idx in range(frame_count):
        frame_start = time.perf_counter()
        frame = fetch_bmp_frame(url, timeout=timeout)
        frames.append(frame)

        # Maintain the capture interval while accounting for time spent downloading.
        elapsed = time.perf_counter() - frame_start
        sleep_time = max(0.0, interval - elapsed)
        if idx != frame_count - 1 and sleep_time > 0:
            time.sleep(sleep_time)
    return frames


def write_video(frames: List[np.ndarray], dest: Path, fps: float) -> None:
    """Write the collected frames to an MP4 file using OpenCV."""
    if not frames:
        raise ValueError("No frames to write.")

    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dest), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {dest}")

    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def _wait_for_file_ready(genai_module, file_obj, timeout: float = 300.0, poll: float = 2.0):
    """Poll Google until the uploaded file reaches the ACTIVE state."""
    deadline = time.time() + timeout

    def _state_name(f):
        state = getattr(f, "state", None)
        return getattr(state, "name", state)

    current = file_obj
    while True:
        state = _state_name(current)
        if state == "ACTIVE":
            return current
        if state in {"FAILED", "CANCELLED"}:
            raise RuntimeError(f"Google AI reported upload state {state} for file {current.name}.")
        if time.time() >= deadline:
            raise TimeoutError(f"Timed out waiting for Google AI file {current.name} to become ACTIVE.")
        time.sleep(poll)
        current = genai_module.get_file(current.name)


def explain_video_with_google(video_path: Path, prompt: str, model_name: str) -> str:
    """Upload the video to Google Gemini and return the generated explanation."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to your environment or .env file."
        )

    # Lazy import so the recording flow works even without the dependency.
    try:
        import google.generativeai as genai
    except ImportError as exc:
        raise RuntimeError(
            "google-generativeai is not installed. Install it with "
            "'pip install google-generativeai'."
        ) from exc

    genai.configure(api_key=api_key)
    upload = genai.upload_file(path=str(video_path))
    upload = _wait_for_file_ready(genai, upload)
    model = genai.GenerativeModel(model_name=model_name)
    try:
        response = model.generate_content(
            [prompt, upload],
            request_options={"timeout": 600},
        )
    finally:
        try:
            genai.delete_file(upload.name)
        except Exception:
            pass

    if getattr(response, "text", None):
        return response.text.strip()

    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
            text = getattr(part, "text", "")
            if text:
                return text.strip()

    raise RuntimeError("Google AI did not return any explanation text.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture BMP snapshots from a camera and create an MP4 video."
    )
    parser.add_argument(
        "--url",
        default="http://192.168.1.13/bmp",
        help="URL to fetch the BMP image from each second.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=60,
        help="Number of frames to capture before assembling the video.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.5,
        help="Seconds between frame captures.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="HTTP timeout in seconds for downloading each BMP frame.",
    )
    parser.add_argument(
        "--output-dir",
        default="captures",
        help="Directory where the timestamped video folder will be stored.",
    )
    parser.add_argument(
        "--filename",
        default="capture.mp4",
        help="Filename for the generated video.",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Ask Google Gemini to describe the generated video.",
    )
    parser.add_argument(
        "--prompt",
        default="Explain what is happening in this video.",
        help="Prompt to send to Google Gemini when --explain is used.",
    )
    parser.add_argument(
        "--model",
        default="gemini-2.5-pro",
        help="Google Gemini model to use for explanations.",
    )
    return parser.parse_args()


def main() -> None:
    if load_dotenv:
        load_dotenv()

    args = parse_args()

    frames = collect_frames(args.url, args.frames, args.interval, args.timeout)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    video_path = output_dir / args.filename
    fps = max(0.1, 1.0 / args.interval if args.interval > 0 else 1.0)
    write_video(frames, video_path, fps)

    print(f"Wrote {len(frames)} frames to {video_path}")

    if args.explain:
        print("Requesting explanation from Google Gemini...")
        try:
            explanation = explain_video_with_google(video_path, args.prompt, args.model)
        except Exception as exc:  # Surface API issues without hiding details.
            raise SystemExit(f"Failed to explain video with Google AI: {exc}") from exc

        print("\nGoogle Gemini explanation:\n")
        print(explanation)


if __name__ == "__main__":
    main()
