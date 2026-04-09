"""
1 FPS scene detection with transcript window alignment.

This module creates one scene per second, saves one keyframe per scene,
and fills scene["transcript"] from timestamped segments in data/transcripts.pkl.

Output scene format is compatible with src/scene_detect.py:
    {
      "video": "example.mp4",
      "scene_id": 0,
      "start_sec": 0.0,
      "end_sec": 1.0,
      "keyframe_paths": ["output/keyframes/example/scene_0000_00.jpg"],
      "transcript": "..."
    }
"""

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Dict, List

import cv2
from tqdm import tqdm


def _save_frame_at_sec(cap: cv2.VideoCapture, sec: float, out_path: Path) -> bool:
    """Save a frame at timestamp in seconds."""
    cap.set(cv2.CAP_PROP_POS_MSEC, max(sec, 0.0) * 1000.0)
    ok, frame = cap.read()
    if not ok:
        return False
    cv2.imwrite(str(out_path), frame)
    return True


def _normalize_video_id(video_name: str) -> str:
    """Convert 'videos/foo.webm' and 'foo.mp4' to shared stem key 'foo'."""
    return Path(video_name).stem


def _load_transcript_windows(
    mapping_path: Path,
    video_name: str,
    allow_unsafe_pickle: bool = False,
) -> List[Dict[str, object]]:
    """
    Load transcript segments [start, end, text] for one video from .pkl.

    Each item:
        {"start": float, "end": float, "text": str}
    """
    if not mapping_path.exists():
        return []

    video_id = _normalize_video_id(video_name)
    rows: List[Dict[str, object]] = []

    ext = mapping_path.suffix.lower()
    if ext == ".json":
        with mapping_path.open(encoding="utf-8") as f:
            obj = json.load(f)
    elif ext in {".pkl", ".pickle"}:
        if not allow_unsafe_pickle:
            raise ValueError(
                "Refusing to load pickle transcript mapping without explicit opt-in. "
                "Use .json or pass --allow_unsafe_pickle for trusted files only."
            )
        with mapping_path.open("rb") as f:
            obj = pickle.load(f)
    else:
        return []

    if not isinstance(obj, dict):
        return []

    # Keys usually look like: videos/video_xxxxxxxx.opus or videos/video_xxxxxxxx.m4a
    # We match by stem so it works against input video_xxxxxxxx.mp4 as well.
    matched_segments = None
    for key, value in obj.items():
        if _normalize_video_id(str(key)) == video_id:
            matched_segments = value
            break

    if not isinstance(matched_segments, list):
        return []

    for seg in matched_segments:
        if not isinstance(seg, dict):
            continue
        try:
            start = float(seg.get("start", ""))
            end = float(seg.get("end", ""))
        except (TypeError, ValueError):
            continue

        if end <= start:
            continue

        text = str(seg.get("text", "")).strip()
        if not text:
            continue

        rows.append({"start": start, "end": end, "text": text})

    rows.sort(key=lambda x: (float(x["start"]), float(x["end"])))
    return rows


def _window_text(
    start_sec: float,
    end_sec: float,
    transcript_rows: List[Dict[str, object]],
) -> str:
    """Join unique transcript chunks whose windows overlap [start_sec, end_sec)."""
    seen = set()
    chunks: List[str] = []

    for row in transcript_rows:
        row_start = float(row["start"])
        row_end = float(row["end"])

        # Overlap condition for half-open intervals.
        if row_start < end_sec and row_end > start_sec:
            text = str(row["text"]).strip()
            if text and text not in seen:
                seen.add(text)
                chunks.append(text)

    return " ".join(chunks).strip()


def detect_scenes_1fps(
    video_path: str,
    output_dir: str,
    transcript_pkl: str = "data/transcript.pkl",
    allow_unsafe_pickle: bool = False,
) -> List[Dict]:
    """
    Create one scene per second and attach transcript by overlapping segment windows.

    Args:
        video_path: Path to input video.
        output_dir: Root output directory.
        transcript_pkl: Pickle file with dict[path -> list[{start,end,text}]].

    Returns:
        List[Dict] in the same schema as src/scene_detect.py.
    """
    video_path_p = Path(video_path)
    output_dir_p = Path(output_dir)

    keyframes_dir = output_dir_p / "keyframes" / video_path_p.stem
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path_p))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path_p}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    duration_sec = frame_count / fps if fps > 0 else 0.0

    # One scene per second. If duration is not integer, keep the tail second too.
    n_scenes = max(int(math.ceil(duration_sec)), 1)

    pkl_path = Path(transcript_pkl)
    if not pkl_path.exists() and pkl_path.name == "transcript.pkl":
        fallback = pkl_path.with_name("transcripts.pkl")
        if fallback.exists():
            pkl_path = fallback

    transcript_rows = _load_transcript_windows(
        mapping_path=pkl_path,
        video_name=video_path_p.name,
        allow_unsafe_pickle=allow_unsafe_pickle,
    )

    scenes: List[Dict] = []

    for i in tqdm(range(n_scenes), desc=f"[{video_path_p.name}] 1fps scenes"):
        start_sec = float(i)
        end_sec = min(float(i + 1), duration_sec) if duration_sec > 0 else float(i + 1)
        if end_sec <= start_sec:
            end_sec = start_sec + 1.0

        # Use middle of the second as keyframe timestamp.
        sample_sec = min(start_sec + 0.5, max(duration_sec - 0.001, 0.0))

        frame_path = keyframes_dir / f"scene_{i:04d}_00.jpg"
        ok = _save_frame_at_sec(cap, sample_sec, frame_path)

        transcript = _window_text(start_sec, end_sec, transcript_rows)

        scenes.append(
            {
                "video": video_path_p.name,
                "scene_id": i,
                "start_sec": round(start_sec, 3),
                "end_sec": round(end_sec, 3),
                "keyframe_paths": [str(frame_path) if ok else ""],
                "transcript": transcript,
            }
        )

    cap.release()
    return scenes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="1 FPS scene detection with transcripts.pkl windows")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--output_dir", default="output", help="Output root dir")
    parser.add_argument(
        "--transcript_pkl",
        default="data/transcript.pkl",
        help="Transcript mapping path (.json preferred; .pkl requires --allow_unsafe_pickle)",
    )
    parser.add_argument(
        "--allow_unsafe_pickle",
        action="store_true",
        help="Allow loading .pkl transcript mapping (unsafe for untrusted files).",
    )
    args = parser.parse_args()

    scenes = detect_scenes_1fps(
        video_path=args.video,
        output_dir=args.output_dir,
        transcript_pkl=args.transcript_pkl,
        allow_unsafe_pickle=args.allow_unsafe_pickle,
    )

    out_json = Path(args.output_dir) / f"{Path(args.video).stem}_scenes.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(scenes, f, ensure_ascii=False, indent=2)

    print(f"Saved -> {out_json}")
