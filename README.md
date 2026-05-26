# Lon Tennis — Video Analysis

Stream or Upload a tennis video (`.m4v` or `.mov`) and get **real-time-style analysis** using the same stack as [Vision Agents](https://visionagents.ai/): **YOLO pose detection** (Ultralytics) + **Gemini** vision for tennis coaching feedback.

Inspired by the [Golf Coach example](https://visionagents.ai/cookbook/golf-coach) and built with the same technologies (pose + LLM vision), adapted for **file upload** instead of live Stream calls.

## What it does

1. **Upload** — Drop or select a `.m4v` or `.mov` (or `.mp4`) file.
2. **Pose** — Samples frames and runs [YOLO pose](https://docs.ultralytics.com/tasks/pose/) to overlay body skeleton.
3. **Analysis** — Sends an annotated frame to **Gemini** with tennis coaching instructions; you get short, specific feedback on technique, footwork, and stance.

## Prerequisites

- **Python 3.11+**
- **Gemini API key** — [Google AI Studio](https://aistudio.google.com/)

## Setup

1. Clone and enter the project:
   ```bash
   cd LonTennis_cursor
   ```

2. Create a virtualenv and install (e.g. with [uv](https://docs.astral.sh/uv/)):
   ```bash
   uv venv && source .venv/bin/activate   # or: python -m venv .venv && source .venv/bin/activate
   uv pip install -e .                    # or: pip install -e .
   ```

3. Copy env and set your key:
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=your_key
   ```

## Run

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000**, upload a tennis video, then click **Analyze with Vision Agents**.

## API

- `GET /` — Upload UI (HTML).
- `POST /api/upload` — Upload a video file; returns `job_id` and video path.
- `GET /api/video/{job_id}` — Stream the uploaded video for playback.
- `POST /api/analyze/{job_id}` — Run YOLO pose + Gemini analysis; returns `{ "analysis": "...", "frames_b64": [...] }`.
- `GET /api/health` — Health and whether Gemini is configured.

Optional query params for `POST /api/analyze/{job_id}`:

- `sample_every_n_frames` (default `30`) — Sample one frame every N.
- `max_frames` (default `10`) — Max frames to sample.
- `use_pose` (default `true`) — Whether to run YOLO pose overlay.

## Tech stack

- **[Vision Agents](https://visionagents.ai/)** — Same stack as the [Golf Coach](https://visionagents.ai/cookbook/golf-coach): YOLO pose + Gemini.
- **Ultralytics YOLO** — Pose model `yolo11n-pose.pt` (downloads on first run).
- **Google Gemini** — Vision model for tennis coaching text.
- **FastAPI** — Upload, video serving, and analysis API.
- **OpenCV** — Video frame reading.

Coaching instructions live in `tennis_coach.md`; you can edit that file to change what the “coach” focuses on.

## Optional: full Vision Agents (live real-time)

For **live** real-time coaching (camera/Stream), use the official Vision Agents setup with [Stream](https://getstream.io/) and [Build a Video Agent](https://visionagents.ai/introduction/video-agents). This app is focused on **uploaded file** analysis with the same pose + Gemini pipeline.
