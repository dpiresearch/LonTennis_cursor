"""
Tennis video analysis using the Vision Agents stack:
- YOLO pose detection (Ultralytics) for body skeleton overlay
- Gemini vision for tennis coaching analysis

Processes uploaded .m4v / .mov files frame-by-frame and streams analysis.
"""

import base64
import io
import os
from pathlib import Path

import cv2
import google.generativeai as genai
from ultralytics import YOLO

# Load coaching instructions for the prompt
_COACH_MD = (Path(__file__).resolve().parent.parent / "tennis_coach.md").read_text()

# YOLO pose model (same family as Vision Agents Golf Coach)
POSE_MODEL_PATH = "yolo11n-pose.pt"

# Gemini model used for tennis analysis
GEMINI_MODEL = "gemini-3-pro-preview"


def _get_gemini_model():
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment (e.g. .env)"
        )
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(GEMINI_MODEL)


def _encode_frame_b64(frame_bgr: bytes) -> str:
    return base64.standard_b64encode(frame_bgr).decode("ascii")


def run_pose_on_frame(model: YOLO, frame_bgr):
    """Run YOLO pose on one frame; return annotated BGR image and success."""
    results = model(frame_bgr, verbose=False)
    if not results:
        return frame_bgr, False
    annotated = results[0].plot()
    return annotated, True


def analyze_frames_with_gemini(
    model,
    frames_bgr,
    *,
    prompt_override: str | None = None,
    mime: str = "image/jpeg",
):
    """
    Send frame(s) to Gemini with the tennis coach instructions.
    frames_bgr: list of BGR arrays (OpenCV format). Uses first frame if multiple.
    Returns the model's text response.
    """
    # Use first frame for analysis to keep request size manageable
    frame = frames_bgr[0] if frames_bgr else None
    if frame is None:
        return "No frame provided."

    _, buf = cv2.imencode(".jpg", frame)
    image_part = {
        "mime_type": mime,
        "data": buf.tobytes(),
    }

    prompt = prompt_override or (
        "Using the tennis coaching guidelines below, analyze the player in this frame. "
        "Include:\n"
        "1. Short, specific feedback on technique, footwork, or stance. If pose skeleton is visible, use it to describe body position.\n"
        "2. Backhand type: state clearly whether the player uses a SINGLE-HANDED or DOUBLE-HANDED backhand (if visible), or 'Backhand: not visible/unclear'.\n"
        "3. Suggested drills: list 2–4 specific drills the player can do to improve based on what you see (e.g. footwork, consistency, approach shots).\n\n"
        "Guidelines:\n"
        f"{_COACH_MD}"
    )

    response = model.generate_content(
        [prompt, image_part],
        generation_config=genai.types.GenerationConfig(
            max_output_tokens=1536,
            temperature=0.4,
        ),
    )
    return response.text if response and response.text else "No analysis returned."


def build_pose_model(device: str = "cpu"):
    """Load YOLO pose model (downloads on first use)."""
    return YOLO(POSE_MODEL_PATH)


def process_video(
    video_path: str | Path,
    *,
    sample_every_n_frames: int = 30,
    max_frames: int = 10,
    use_pose: bool = True,
    device: str = "cpu",
):
    """
    Open a video file, sample frames, run pose (optional), and analyze with Gemini.
    Yields dicts: {"frame_index": int, "analysis": str, "annotated_frame_b64": str | None}.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    pose_model = build_pose_model(device=device) if use_pose else None
    gemini_model = _get_gemini_model()

    frame_index = 0
    collected = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_index % sample_every_n_frames != 0:
                frame_index += 1
                continue

            if use_pose and pose_model is not None:
                frame, _ = run_pose_on_frame(pose_model, frame)

            collected.append((frame_index, frame))
            if len(collected) >= max_frames:
                break
            frame_index += 1
    finally:
        cap.release()

    if not collected:
        yield {
            "frame_index": 0,
            "analysis": "No frames could be read from the video.",
            "annotated_frame_b64": None,
        }
        return

    # Single batch analysis (could be split for true streaming)
    indices, frames = zip(*collected)
    analysis = analyze_frames_with_gemini(gemini_model, list(frames))

    for i, (idx, f) in enumerate(collected):
        _, buf = cv2.imencode(".jpg", f)
        b64 = base64.standard_b64encode(buf.tobytes()).decode("ascii")
        yield {
            "frame_index": idx,
            "analysis": analysis if i == 0 else "",  # same analysis for all in batch
            "annotated_frame_b64": b64,
        }


def process_video_simple(
    video_path: str | Path,
    sample_every_n_frames: int = 30,
    max_frames: int = 10,
    use_pose: bool = True,
):
    """
    Synchronous helper: run process_video and return the first analysis and sample frames.
    Useful for API that returns one summary + thumbnails.
    """
    results = list(
        process_video(
            video_path,
            sample_every_n_frames=sample_every_n_frames,
            max_frames=max_frames,
            use_pose=use_pose,
        )
    )
    if not results:
        return {"analysis": "No frames processed.", "frames_b64": []}
    analysis = results[0]["analysis"]
    frames_b64 = [r["annotated_frame_b64"] for r in results if r.get("annotated_frame_b64")]
    return {"analysis": analysis, "frames_b64": frames_b64}
