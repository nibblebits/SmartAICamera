"""
Utility script to capture BMP frames from a network camera and assemble them into an MP4.

Requirements:
    pip install requests opencv-python
    pip install google-generativeai python-dotenv  # required for --explain
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import math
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


RULES: List[str] = [
    "If he's not wearing a shirt tell him to wear one.",
    "Microphones are prohibited"
]


def _read_int_env(name: str, default: int) -> int:
    """Return an integer environment override or the provided default."""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        print(f"Invalid value for {name!r}: {value!r}; using default {default}.")
        return default


MAX_PENDING_VIDEOS = max(0, _read_int_env("SMART_AI_MAX_PENDING_VIDEOS", 5))
MAX_CAPTURE_SKIP_FACTOR = max(1, _read_int_env("SMART_AI_MAX_CAPTURE_SKIP_FACTOR", 4))
BACKLOG_SKIP_THRESHOLD = max(1, _read_int_env("SMART_AI_BACKLOG_SKIP_THRESHOLD", 2))
MAX_GEMINI_THREADS = max(1, _read_int_env("SMART_AI_MAX_GEMINI_THREADS", 2))


def _queue_size(queue: Queue) -> int:
    """Best-effort retrieval of the queue size for backlog-aware throttling."""
    try:
        return queue.qsize()
    except NotImplementedError:
        return 0


def _cleanup_capture_file(path: Path) -> None:
    """Delete a capture file and prune its directory when it becomes empty."""
    try:
        if path.exists():
            path.unlink()
            try:
                path.parent.rmdir()
            except OSError:
                pass
    except Exception as exc:
        print(f"Failed to remove stale capture {path}: {exc}")


def _trim_backlog(queue: Queue, max_pending: int) -> int:
    """Trim oldest queued captures when the backlog exceeds the limit."""
    if max_pending <= 0:
        return 0

    dropped = 0
    while _queue_size(queue) >= max_pending:
        try:
            stale_item = queue.get_nowait()
        except Empty:
            break

        stale_path = Path(stale_item)
        print(f"Dropping stale capture {stale_path} to reduce backlog.")
        _cleanup_capture_file(stale_path)
        dropped += 1
        try:
            queue.task_done()
        except ValueError:
            # Nothing to reconcile if the queue already considered the task done.
            pass

    return dropped


def _compute_skip_factor(backlog: int) -> int:
    """Determine how aggressively to skip frames based on queue backlog."""
    if backlog < BACKLOG_SKIP_THRESHOLD:
        return 1

    factor = 2 ** (backlog - BACKLOG_SKIP_THRESHOLD + 1)
    return min(max(1, factor), MAX_CAPTURE_SKIP_FACTOR)


def format_rules_for_prompt(rules: List[str]) -> str:
    """Return numbered rules for prompt composition."""
    if not rules:
        return "- None"
    lines = []
    for index, rule in enumerate(rules, start=1):
        lines.append(f"{index}. {rule}")
    return "\n".join(lines)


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
        backlog = _queue_size(video_queue)
        trimmed = _trim_backlog(video_queue, MAX_PENDING_VIDEOS)
        if trimmed:
            backlog = _queue_size(video_queue)

        skip_factor = _compute_skip_factor(backlog)
        effective_frame_count = frame_count
        effective_interval = interval
        if skip_factor > 1:
            effective_frame_count = max(1, math.ceil(frame_count / skip_factor))
            effective_interval = interval * skip_factor
            print(
                "Backlog detected "
                f"({backlog} pending). Skipping frames with factor {skip_factor}; "
                f"capturing {effective_frame_count} frames every {effective_interval:.2f}s."
            )

        try:
            video_path = capture_video_once(
                url,
                effective_frame_count,
                effective_interval,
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


_TEXT_TO_SPEECH_LOCK = threading.Lock()


def speak_text(message: str, voice: Optional[str] = None, rate: Optional[int] = None) -> Dict[str, object]:
    """Render speech for the supplied text using the local TTS engine."""
    text = str(message or "").strip()
    if not text:
        raise ValueError("'message' must be a non-empty string.")

    try:
        import pyttsx3
    except ImportError as exc:
        raise RuntimeError("pyttsx3 is not installed. Install it with 'pip install pyttsx3'.") from exc

    with _TEXT_TO_SPEECH_LOCK:
        try:
            engine = pyttsx3.init()
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize the text-to-speech engine: {exc}") from exc

        available_voices = engine.getProperty("voices") or []
        selected_voice = None
        if voice:
            requested_voice = str(voice).strip().lower()
            for candidate in available_voices:
                candidate_id = str(getattr(candidate, "id", "")).lower()
                candidate_name = str(getattr(candidate, "name", "")).lower()
                if requested_voice in {candidate_id, candidate_name}:
                    engine.setProperty("voice", getattr(candidate, "id", ""))
                    selected_voice = getattr(candidate, "name", candidate_id)
                    break
            else:
                names = ", ".join(str(getattr(v, "name", getattr(v, "id", ""))) for v in available_voices)
                raise ValueError(f"Voice '{voice}' is not available. Known voices: {names or 'none detected'}.")
        else:
            current_voice_id = engine.getProperty("voice")
            for candidate in available_voices:
                if getattr(candidate, "id", None) == current_voice_id:
                    selected_voice = str(getattr(candidate, "name", current_voice_id))
                    break
            if selected_voice is None:
                selected_voice = str(current_voice_id) if current_voice_id else "default"

        if rate is not None:
            try:
                engine.setProperty("rate", int(rate))
            except (TypeError, ValueError) as exc:
                raise ValueError("Rate must be an integer value.") from exc

        engine.say(text)
        engine.runAndWait()
        final_rate = int(engine.getProperty("rate"))
        engine.stop()

    return {
        "spoken_text": text,
        "voice": selected_voice,
        "rate": final_rate,
    }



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
    rules_text = format_rules_for_prompt(RULES)

    prompt_header = (
        "You should create or associate actions based on what is explained in the input text, "
        "these are the existing actions:\n"
        f"{format_existing_actions(existing_actions)}\n"
        "Or create your own if you cannot find an appropiate action to use.\n"
        "\nFollow these rules when deciding how to respond:\n"
        f"{rules_text}"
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
                {
                    "name": "speak_text",
                    "description": "Use the local text-to-speech engine to deliver spoken feedback.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "message": {
                                "type": "STRING",
                                "description": "Text that should be spoken aloud.",
                            },
                            "voice": {
                                "type": "STRING",
                                "description": "Optional voice identifier or name to use.",
                            },
                            "rate": {
                                "type": "INTEGER",
                                "description": "Optional speech rate for the voice engine.",
                            },
                        },
                        "required": ["message"],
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
            if name == "speak_text":
                try:
                    speech_result = speak_text(
                        message=arguments.get("message", ""),
                        voice=arguments.get("voice"),
                        rate=arguments.get("rate"),
                    )
                    payload = {
                        "status": "success",
                        "spoken_text": speech_result["spoken_text"],
                        "voice": speech_result["voice"],
                        "rate": speech_result["rate"],
                    }
                    print(f"Spoke via TTS: {speech_result['spoken_text']}")
                except Exception as exc:
                    payload = {
                        "status": "error",
                        "message": str(exc),
                    }
                    print(f"Failed to process tool '{name}': {exc}")
            else:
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

    executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
    pending_results: List[Tuple[concurrent.futures.Future, Path]] = []

    def _handle_completed(done: set) -> None:
        if not done:
            return
        for finished in done:
            for index, (future, path) in enumerate(list(pending_results)):
                if future is finished:
                    pending_results.pop(index)
                    try:
                        finished.result()
                    except Exception as exc:
                        print(f"Gemini processing failed for {path}: {exc}")
                    finally:
                        video_queue.task_done()
                    break

    def _wait_for_pending(return_when, timeout: Optional[float] = None) -> None:
        if not pending_results:
            return
        futures_only = [future for future, _ in pending_results]
        done, _ = concurrent.futures.wait(
            futures_only,
            timeout=timeout,
            return_when=return_when,
        )
        _handle_completed(done)

    try:
        while True:
            _wait_for_pending(concurrent.futures.FIRST_COMPLETED, timeout=0.0)
            try:
                video_path = video_queue.get(timeout=1.0)
            except Empty:
                if stop_event.is_set() and not worker.is_alive():
                    break
                continue

            print(f"\nQueued {video_path} for processing.")
            if not args.explain:
                video_queue.task_done()
                continue

            if executor is None:
                executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=MAX_GEMINI_THREADS,
                    thread_name_prefix="gemini",
                )

            while len(pending_results) >= MAX_GEMINI_THREADS:
                _wait_for_pending(concurrent.futures.FIRST_COMPLETED)

            future = executor.submit(
                process_video_with_google,
                video_path,
                args.prompt,
                args.model,
            )
            pending_results.append((future, video_path))
    except KeyboardInterrupt:
        print("\nKeyboard interrupt received; stopping capture.")
    finally:
        stop_event.set()
        worker.join()

        # Flush any remaining videos in the queue before exiting.
        if args.explain:
            while True:
                _wait_for_pending(concurrent.futures.FIRST_COMPLETED, timeout=0.0)
                try:
                    video_path = video_queue.get_nowait()
                except Empty:
                    break

                print(f"\nProcessing remaining video {video_path} before exit.")
                if executor is None:
                    executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=MAX_GEMINI_THREADS,
                        thread_name_prefix="gemini",
                    )

                while len(pending_results) >= MAX_GEMINI_THREADS:
                    _wait_for_pending(concurrent.futures.FIRST_COMPLETED)

                future = executor.submit(
                    process_video_with_google,
                    video_path,
                    args.prompt,
                    args.model,
                )
                pending_results.append((future, video_path))

            _wait_for_pending(concurrent.futures.ALL_COMPLETED)
        else:
            while True:
                try:
                    video_path = video_queue.get_nowait()
                except Empty:
                    break

                print(f"\nProcessing remaining video {video_path} before exit.")
                video_queue.task_done()

        if executor is not None:
            executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
