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
import threading
import time
from pathlib import Path
from queue import Empty, Queue
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from actions_db import (
    create_response,
    format_existing_actions,
    initialize as initialize_actions_db,
    list_actions,
    record_tool_result,
)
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


def capture_video_once(
    url: str,
    frame_count: int,
    interval: float,
    timeout: float,
    output_root: Path,
    filename: str,
) -> Path:
    """Capture a single video segment and persist it to disk."""
    frames = collect_frames(url, frame_count, interval, timeout)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    video_dir = output_root / timestamp
    video_dir.mkdir(parents=True, exist_ok=True)

    video_path = video_dir / filename
    fps = max(0.1, 1.0 / interval if interval > 0 else 1.0)
    write_video(frames, video_path, fps)
    print(f"Wrote {len(frames)} frames to {video_path}")
    return video_path


def capture_worker(
    url: str,
    frame_count: int,
    interval: float,
    timeout: float,
    output_root: Path,
    filename: str,
    video_queue: Queue,
    stop_event: threading.Event,
) -> None:
    """Continuously capture videos and enqueue them for downstream processing."""
    while not stop_event.is_set():
        try:
            video_path = capture_video_once(
                url,
                frame_count,
                interval,
                timeout,
                output_root,
                filename,
            )
        except Exception as exc:
            print(f"Capture worker encountered an error: {exc}")
            time.sleep(1.0)
            continue

        try:
            video_queue.put(video_path, timeout=1.0)
        except Exception as exc:
            print(f"Failed to enqueue video {video_path}: {exc}")


def process_video_with_google(video_path: Path, prompt: str, model_name: str) -> None:
    """Send a video for Gemini explanation and handle resulting actions."""
    print("Requesting explanation from Google Gemini...")
    try:
        explanation = explain_video_with_google(video_path, prompt, model_name)
    except Exception as exc:
        print(f"Failed to explain video with Google AI: {exc}")
        return

    print("\nGoogle Gemini explanation:\n")
    print(explanation)

    try:
        handle_actions_with_google(explanation, model_name)
    except Exception as exc:
        print(f"Failed to process actions with Google AI: {exc}")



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


def _extract_function_calls(response) -> List[Tuple[str, Dict[str, str]]]:
    """Collect tool calls from a Gemini response."""
    calls: List[Tuple[str, Dict[str, str]]] = []
    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
            function_call = getattr(part, "function_call", None)
            if not function_call:
                continue
            args_dict = {}
            args = getattr(function_call, "args", {}) or {}
            if hasattr(args, "items"):
                iterator = args.items()
            else:
                iterator = args
            for key, value in iterator:
                args_dict[key] = value
            calls.append((function_call.name, args_dict))
    return calls


def _extract_text_response(response) -> Optional[str]:
    """Return the first text part from the Gemini response if available."""
    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
            text = getattr(part, "text", None)
            if text:
                return text.strip()
    return None


def handle_actions_with_google(explanation: str, model_name: str) -> None:
    """Invoke Gemini tool calls to create or associate actions using the explanation text."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to your environment or .env file."
        )

    try:
        import google.generativeai as genai
    except ImportError as exc:
        raise RuntimeError(
            "google-generativeai is not installed. Install it with "
            "'pip install google-generativeai'."
        ) from exc

    initialize_actions_db()
    response_record = create_response(explanation)
    existing_actions = list_actions()

    prompt_header = (
        "You should create or associate actions based on what is explained in the input text, "
        "these are the existing actions:\n"
        f"{format_existing_actions(existing_actions)}\n"
        "Or create your own if you cannot find an appropiate action to use."
    )
    user_message = f"{prompt_header}\n\n---\n\nExplanation:\n{explanation.strip()}"

    tools = [
        {
            "function_declarations": [
                {
                    "name": "create_action",
                    "description": "Create a new action when none of the existing options match.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "id": {
                                "type": "STRING",
                                "description": "Unique identifier (slug) for the new action.",
                            },
                            "title": {
                                "type": "STRING",
                                "description": "Human-readable label describing the action.",
                            },
                        },
                        "required": ["id", "title"],
                    },
                },
                {
                    "name": "associate_to_action",
                    "description": "Associate the explanation with an existing action by incrementing its usage count.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "id": {
                                "type": "STRING",
                                "description": "Identifier of the action that best fits the explanation.",
                            }
                        },
                        "required": ["id"],
                    },
                },
            ]
        }
    ]

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name=model_name, tools=tools)
    chat = model.start_chat()

    print("\nRequesting action suggestions from Google Gemini...\n")
    response = chat.send_message(
        user_message,
        tool_config={"function_calling_config": {"mode": "AUTO"}},
    )

    while True:
        calls = _extract_function_calls(response)
        if not calls:
            break

        for name, arguments in calls:
            try:
                result = record_tool_result((name, arguments), response_id=response_record.response_id)
                payload = {
                    "status": "success",
                    "action": {
                        "id": result.action_id,
                        "title": result.title,
                        "count": result.count,
                    },
                    "response": {
                        "id": response_record.response_id,
                    },
                }
                if name == "create_action":
                    print(
                        f"Created new action '{result.title}' ({result.action_id}) "
                        f"and associated it with response {response_record.response_id}."
                    )
                else:
                    print(
                        f"Associated response {response_record.response_id} with action "
                        f"'{result.title}' ({result.action_id}); new count: {result.count}."
                    )
            except Exception as exc:  # Capture DB validation feedback for Gemini.
                payload = {
                    "status": "error",
                    "message": str(exc),
                }
                print(f"Failed to process tool '{name}': {exc}")

            tool_response = {
                "role": "tool",
                "parts": [
                    {
                        "function_response": {
                            "name": name,
                            "response": payload,
                        }
                    }
                ],
            }

            response = chat.send_message(
                tool_response,
                tool_config={"function_calling_config": {"mode": "AUTO"}},
            )

    final_text = _extract_text_response(response)
    if final_text:
        print("\nGoogle Gemini action summary:\n")
        print(final_text)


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

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    video_queue: Queue = Queue()
    stop_event = threading.Event()
    worker = threading.Thread(
        target=capture_worker,
        args=(
            args.url,
            args.frames,
            args.interval,
            args.timeout,
            output_root,
            args.filename,
            video_queue,
            stop_event,
        ),
        daemon=True,
    )
    worker.start()

    print("Started continuous capture. Press Ctrl+C to stop.")

    try:
        while True:
            try:
                video_path = video_queue.get(timeout=1.0)
            except Empty:
                if stop_event.is_set() and not worker.is_alive():
                    break
                continue

            print(f"\nQueued {video_path} for processing.")
            try:
                if args.explain:
                    process_video_with_google(video_path, args.prompt, args.model)
            finally:
                video_queue.task_done()
    except KeyboardInterrupt:
        print("\nKeyboard interrupt received; stopping capture.")
    finally:
        stop_event.set()
        worker.join()

        # Flush any remaining videos in the queue before exiting.
        while True:
            try:
                video_path = video_queue.get_nowait()
            except Empty:
                break

            print(f"\nProcessing remaining video {video_path} before exit.")
            try:
                if args.explain:
                    process_video_with_google(video_path, args.prompt, args.model)
            finally:
                video_queue.task_done()


if __name__ == "__main__":
    main()
