"""
VLM-based re-ranking via OpenRouter (OpenAI-compatible API).

For each candidate scene:
  1. Extract N frames from [start_sec, end_sec] via OpenCV.
  2. Send frames + query/transcript to a VLM.
  3. Parse strict REASON/SCORE output.
  4. Re-rank candidates by VLM score.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import List, Dict, Tuple

import cv2
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "qwen/qwen3-vl-235b-a22b-instruct"
FRAMES_PER_SCENE = 4


_SCORE_LINE_RE = re.compile(
	r"^\s*SCORE\s*:\s*([1-9]|10)(?:\s*/\s*10)?\s*$",
	re.IGNORECASE | re.MULTILINE,
)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_thinking(text: str) -> str:
	return _THINK_RE.sub("", text).strip()


def _parse_score(text: str) -> float:
	match = _SCORE_LINE_RE.search(_strip_thinking(text))
	return float(match.group(1)) if match else 0.0


def _uniform_timestamps(start_sec: float, end_sec: float, n_frames: int) -> list[float]:
	n = max(1, int(n_frames))
	start = max(0.0, float(start_sec))
	end = max(start, float(end_sec))
	duration = max(end - start, 1e-3)

	if n == 1:
		return [start + duration * 0.5]

	ts = [start + duration * i / (n - 1) for i in range(n)]
	out: list[float] = []
	seen = set()
	for t in ts:
		key = round(t, 3)
		if key in seen:
			continue
		seen.add(key)
		out.append(float(t))
	return out


def _extract_frames_b64(
	video_path: str,
	start_sec: float,
	end_sec: float,
	n_frames: int = FRAMES_PER_SCENE,
) -> List[str]:
	"""Extract uniformly sampled frames as base64 JPEG strings."""
	cap = cv2.VideoCapture(video_path)
	if not cap.isOpened():
		return []

	timestamps = _uniform_timestamps(start_sec, end_sec, n_frames)
	frames_b64: List[str] = []

	for ts in timestamps:
		cap.set(cv2.CAP_PROP_POS_MSEC, max(ts, 0.0) * 1000.0)
		ok, frame = cap.read()
		if not ok or frame is None:
			continue
		ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
		if ok:
			frames_b64.append(base64.b64encode(buf.tobytes()).decode("utf-8"))

	cap.release()
	return frames_b64


def _extract_keyframe_fallback_b64(scene: Dict) -> list[str]:
	keyframe_paths = scene.get("keyframe_paths") or []
	keyframe_path = scene.get("keyframe_path") or (keyframe_paths[0] if keyframe_paths else "")
	if not keyframe_path:
		return []
	p = Path(str(keyframe_path))
	if not p.exists():
		return []
	with open(p, "rb") as f:
		return [base64.b64encode(f.read()).decode("utf-8")]


def _call_openrouter(
	query: str,
	transcript: str,
	frames_b64: List[str],
	client: OpenAI,
	model: str,
	use_vision: bool,
) -> Tuple[float, str]:
	text_prompt = (
		"Ты помощник для поиска ключевых моментов из видео. "
		"Отвечай очень коротко и строго в указанном формате.\n"
		f"Query: \"{query}\"\n"
		f"Scene transcript: \"{transcript or 'no speech'}\"\n\n"
	)

	if use_vision and frames_b64:
		text_prompt += (
			"Посмотри кадры и оцени соответствие запросу.\n"
			"Формат строго из двух строк:\n"
			"REASON: <одно короткое предложение>\n"
			"SCORE: <целое число 1-10>"
		)
	else:
		text_prompt += (
			"Оцени релевантность по транскрипту.\n"
			"Формат строго из двух строк:\n"
			"REASON: <одно короткое предложение>\n"
			"SCORE: <целое число 1-10>"
		)

	content: List[Dict] = [{"type": "text", "text": text_prompt}]
	if use_vision and frames_b64:
		for b64 in frames_b64:
			content.append(
				{
					"type": "image_url",
					"image_url": {"url": f"data:image/jpeg;base64,{b64}"},
				}
			)

	try:
		resp = client.chat.completions.create(
			model=model,
			messages=[{"role": "user", "content": content}],
			temperature=0.0,
			max_tokens=180,
		)
		raw = resp.choices[0].message.content or ""
		text = _strip_thinking(raw)
		score = _parse_score(text)
		reason_match = re.search(r"REASON:\s*(.+)", text, re.IGNORECASE)
		reason = reason_match.group(1).strip() if reason_match else text.replace("\n", " ")[:160]
		if score == 0.0:
			reason = reason or "Score parsing failed"
		return score, reason
	except Exception as exc:
		return 0.0, f"[error: {exc}]"


def rerank(
	hits: List[Tuple[float, int]],
	metadata: List[Dict],
	query: str,
	api_key: str,
	video_dir: str = "data",
	model: str = DEFAULT_MODEL,
	provider: str = "openrouter",
	use_vision: bool = True,
	n_frames: int = FRAMES_PER_SCENE,
	top_k: int = 5,
) -> List[Dict]:
	"""Re-rank hits with a VLM and return enriched scenes."""
	_ = provider  # kept for API compatibility with app/search arguments
	client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
	video_dir_path = Path(video_dir)

	results: List[Dict] = []
	frame_cache: dict[tuple[str, float, float, int], List[str]] = {}

	for score, fid in tqdm(hits, desc="  VLM re-rank", unit="scene"):
		if fid < 0 or fid >= len(metadata):
			continue

		scene = dict(metadata[int(fid)])
		scene["faiss_score"] = float(score)

		frames_b64: List[str] = []
		if use_vision:
			video_path = str(video_dir_path / str(scene.get("video", "")))
			cache_key = (
				video_path,
				float(scene.get("start_sec", 0.0)),
				float(scene.get("end_sec", 0.0)),
				int(n_frames),
			)
			if cache_key in frame_cache:
				frames_b64 = frame_cache[cache_key]
			elif Path(video_path).exists():
				frames_b64 = _extract_frames_b64(
					video_path=video_path,
					start_sec=float(scene.get("start_sec", 0.0)),
					end_sec=float(scene.get("end_sec", 0.0)),
					n_frames=n_frames,
				)
				frame_cache[cache_key] = frames_b64

			if not frames_b64:
				frames_b64 = _extract_keyframe_fallback_b64(scene)

		vlm_score, vlm_reason = _call_openrouter(
			query=query,
			transcript=str(scene.get("transcript", "")),
			frames_b64=frames_b64,
			client=client,
			model=model,
			use_vision=use_vision,
		)

		scene["vlm_score"] = float(vlm_score)
		scene["vlm_reason"] = vlm_reason
		results.append(scene)

	results.sort(key=lambda x: -x.get("vlm_score", 0.0))
	return results[:top_k]
