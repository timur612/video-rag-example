"""
Gradio chat interface for Video-RAG search with VLM re-ranking.

Features
--------
* Query → LLM decomposition (visual_query + text_query + weights) via OpenRouter
* SigLIP2 visual search + BGE-M3 text search over FAISS
* Weighted RRF fusion → VLM re-ranking (OpenRouter) → top-K scenes
* Click any result to watch the extracted video clip right in the browser

Run:
    python app.py
    python app.py --db_dir db --data_dir data --device cpu

API key is read from OPENROUTER_API_KEY env var or .env file.
"""

import argparse
import csv
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np
import torch
import gradio as gr
from openai import OpenAI
from transformers import AutoProcessor, AutoModel, AutoTokenizer

from src.embed import (
    load_visual_model, load_text_model,
    encode_visual_query, encode_text_query,
    build_scene_text, embed_texts_bge,
    load_db,
)
from src.vlm_rerank import rerank, _strip_thinking
from search import search_index, weighted_reciprocal_rank_fusion


# ── Load .env ───────────────────────────────────────────────────────────────────────

_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for _line in _env_path.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            _key = _k.strip()
            # Only load the key required by this app from .env.
            if _key != "OPENROUTER_API_KEY":
                continue
            _value = _v.strip().strip('"').strip("'").strip()
            if _value:
                os.environ.setdefault("OPENROUTER_API_KEY", _value)

OPENROUTER_API_KEY  = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL  = "google/gemini-2.5-flash-lite"


# ── LLM query rewriting ─────────────────────────────────────────────────────

QUERY_REWRITE_PROMPT = (
    "You are a search query analyst for a video archive. "
    "Given a user query, decompose it into two sub-queries with weights.\n\n"
    "Rules:\n"
    "- visual_query: short English phrase describing VISIBLE content (actions, objects, setting)\n"
    "- text_query: short Russian phrase for DIALOGUE, speech, or plot keywords\n"
    "- visual_weight + text_weight must sum to 1.0\n"
    "- If the query is mostly visual, set visual_weight higher; if dialogue/plot — text_weight higher\n\n"
    "Return ONLY a JSON object with exactly these keys: "
    "visual_query, text_query, visual_weight, text_weight"
)


def _fallback_query_plan(query: str) -> dict:
    return {
        "visual_query": query,
        "text_query": query,
        "visual_weight": 0.5,
        "text_weight": 0.5,
    }


def _extract_json_candidate(text: str) -> str:
    """Extract first {...} JSON block from a model response string."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text.strip())
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    return text.strip()


def _read_api_key_file(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"API key file not found: {p}")
    if not p.is_file():
        raise ValueError(f"API key path must be a file: {p}")
    value = p.read_text(encoding="utf-8").strip()
    if not value:
        raise ValueError(f"API key file is empty: {p}")
    return value


def _resolve_startup_api_key(api_key_file: str = "") -> str:
    if api_key_file:
        return _read_api_key_file(api_key_file)
    return OPENROUTER_API_KEY.strip()


def _normalize_query_plan(result: dict, query: str) -> dict:
    """Validate and normalise a parsed query plan dict; falls back gracefully."""
    base = _fallback_query_plan(query)

    visual_query = result.get("visual_query") or base["visual_query"]
    text_query   = result.get("text_query")   or base["text_query"]

    try:
        visual_weight = float(result.get("visual_weight", 0.5))
    except Exception:
        visual_weight = 0.5
    try:
        text_weight = float(result.get("text_weight", 0.5))
    except Exception:
        text_weight = 0.5

    if not math.isfinite(visual_weight):
        visual_weight = 0.5
    if not math.isfinite(text_weight):
        text_weight = 0.5

    visual_weight = max(0.0, min(1.0, visual_weight))
    text_weight   = max(0.0, min(1.0, text_weight))

    s = visual_weight + text_weight
    if s <= 0:
        visual_weight, text_weight = 0.5, 0.5
    else:
        visual_weight /= s
        text_weight   /= s

    if not isinstance(visual_query, str) or not visual_query.strip():
        visual_query = base["visual_query"]
    if not isinstance(text_query, str) or not text_query.strip():
        text_query = base["text_query"]

    return {
        "visual_query":  visual_query.strip(),
        "text_query":    text_query.strip(),
        "visual_weight": round(visual_weight, 4),
        "text_weight":   round(text_weight, 4),
    }


def rewrite_query(
    query: str,
    model: str,
    api_key: str,
) -> dict:
    """
    Ask an OpenRouter LLM to decompose the query into visual/text sub-queries.
    Returns a query-plan dict: {visual_query, text_query, visual_weight, text_weight}.
    Falls back to equal-weight copies of the original query on any error.
    """
    fallback = _fallback_query_plan(query)
    if not api_key:
        return fallback
    try:
        client  = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
        resp    = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": QUERY_REWRITE_PROMPT},
                {"role": "user",   "content": query},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=120,
        )
        content   = resp.choices[0].message.content or ""
        json_text = _extract_json_candidate(_strip_thinking(content))
        parsed    = json.loads(json_text)
        if not isinstance(parsed, dict):
            return fallback
        return _normalize_query_plan(parsed, query)
    except Exception:
        return fallback


# ── Globals (loaded once at startup) ─────────────────────────────────────────

VIS_IDX    = None
TXT_IDX    = None
METADATA   = None
VIS_MODEL  = None   # SigLIP2 for visual search
VIS_PROC   = None
TXT_MODEL  = None   # BGE-M3 for text search
TXT_TOK    = None
DEVICE     = "cpu"
DATA_DIR   = Path("data")
VLM_MODEL  = DEFAULT_LLM_MODEL
VLM_PROVIDER = "openrouter"
TOP_K      = 2
CANDIDATES = 5
USE_VLM_DEFAULT = True

_TMP_CLIPS: List[str] = []   # track tmp files to clean on exit


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def _scene_has_text_signal(scene: Dict) -> bool:
    txt = str(scene.get("transcript_text") or scene.get("transcript") or "").strip()
    if txt:
        return True
    if str(scene.get("face_context_text") or "").strip():
        return True
    if scene.get("actors_in_frame") or scene.get("characters_in_frame"):
        return True
    return False


def _filter_ranked_ids_by_text_signal(
    ids: np.ndarray,
    metadata: List[Dict],
    top_k: int,
) -> List[int]:
    out: List[int] = []
    for fid in ids.tolist():
        fid_i = int(fid)
        if fid_i < 0 or fid_i >= len(metadata):
            continue
        if not _scene_has_text_signal(metadata[fid_i]):
            continue
        out.append(fid_i)
        if len(out) >= top_k:
            break
    return out


def _extract_clip(video_path: str, start_sec: float, end_sec: float,
                  padding: float = 1.5) -> Optional[str]:
    """Write a short MP4 clip to a temp file and return its path."""
    clip_start = max(0.0, start_sec - padding)
    clip_end   = end_sec + padding

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    _TMP_CLIPS.append(tmp.name)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(tmp.name, fourcc, fps, (width, height))

    cap.set(cv2.CAP_PROP_POS_MSEC, clip_start * 1000)
    while True:
        pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if pos_ms / 1000 > clip_end:
            break
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)

    cap.release()
    out.release()
    return tmp.name


def _generate_summary(query: str, results: List[Dict], model: str, api_key: str) -> str:
    """Ask OpenRouter for an overall answer based on all per-scene reasons."""
    if not api_key:
        return "(OPENROUTER_API_KEY not set — сводка недоступна)"
    lines = [
        f"  {i+1}. [{r['video']} {_fmt_time(r['start_sec'])}–{_fmt_time(r['end_sec'])}] "
        f"{r.get('vlm_reason', '—')}"
        for i, r in enumerate(results)
    ]
    joined_lines = "\n".join(lines)
    prompt = (
        f"Пользователь искал в видеоархиве: '{query}'\n\n"
        f"Найденные сцены и пояснения:\n{joined_lines}\n\n"
        f"На основе этих данных дай краткий связный ответ на запрос пользователя "
        f"(2-3 предложения, на русском языке). "
        f"Если информации недостаточно — так и скажи."
    )
    try:
        client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
        resp   = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=256,
        )
        return _strip_thinking(resp.choices[0].message.content or "")
    except Exception as exc:
        return f"[Не удалось сгенерировать сводку: {exc}]"


# ── Core search pipeline ──────────────────────────────────────────────────────

def _build_results_from_hits(
    hits: List[Tuple[float, int]],
    top_k: int,
) -> List[Dict]:
    results: List[Dict] = []
    for score, fid in hits[:top_k]:
        if fid < 0 or fid >= len(METADATA):
            continue
        scene = dict(METADATA[int(fid)])
        scene["retrieval_score"] = float(score)
        scene["vlm_score"] = float(score)
        scene["vlm_reason"] = scene.get("transcript") or "—"
        results.append(scene)
    return results


def _bge_rerank_hits(
    query: str,
    hits: List[Tuple[float, int]],
    alpha: float = 0.85,
) -> List[Tuple[float, int]]:
    """Fast local rerank by BGE-M3 similarity on candidate transcripts/metadata text."""
    if not hits:
        return []

    valid: List[Tuple[float, int]] = [
        (float(score), int(fid)) for score, fid in hits
        if 0 <= int(fid) < len(METADATA)
    ]
    if not valid:
        return []

    texts = [build_scene_text(METADATA[fid]) for _, fid in valid]
    cand_vecs = embed_texts_bge(
        texts=texts,
        model=TXT_MODEL,
        tokenizer=TXT_TOK,
        device=DEVICE,
        batch_size=min(32, len(texts)),
    )
    q_vec = encode_text_query(query, TXT_MODEL, TXT_TOK, DEVICE)[0]
    bge_scores = cand_vecs @ q_vec

    prior = np.asarray([s for s, _ in valid], dtype=np.float32)
    if len(prior) > 1:
        p_min = float(prior.min())
        p_max = float(prior.max())
        if p_max > p_min + 1e-8:
            prior = (prior - p_min) / (p_max - p_min)
        else:
            prior = np.zeros_like(prior)
    else:
        prior = np.zeros_like(prior)

    merged = alpha * bge_scores + (1.0 - alpha) * prior
    reranked = [(float(score), fid) for score, (_, fid) in zip(merged.tolist(), valid)]
    reranked.sort(key=lambda x: -x[0])
    return reranked


def _retrieve_hits_and_plan(
    query: str,
    llm_model: str,
    candidates: int,
    use_llm_rewrite: bool,
    api_key: str,
) -> Tuple[List[Tuple[float, int]], dict]:
    if use_llm_rewrite:
        plan = rewrite_query(query, llm_model, api_key)
    else:
        plan = _fallback_query_plan(query)

    visual_query = plan["visual_query"]
    text_query = plan["text_query"]
    vis_weight = plan["visual_weight"]
    txt_weight = plan["text_weight"]

    vis_vec = encode_visual_query(visual_query, VIS_MODEL, VIS_PROC, DEVICE)
    txt_vec = encode_text_query(text_query, TXT_MODEL, TXT_TOK, DEVICE)

    _, vis_ids = search_index(VIS_IDX, vis_vec, candidates)
    txt_candidate_k = max(candidates * 8, 200)
    _, txt_ids = search_index(TXT_IDX, txt_vec, txt_candidate_k)

    txt_ranked_ids = _filter_ranked_ids_by_text_signal(
        ids=txt_ids,
        metadata=METADATA,
        top_k=candidates,
    )
    if not txt_ranked_ids:
        txt_ranked_ids = [int(fid) for fid in txt_ids.tolist() if int(fid) >= 0]

    hits = weighted_reciprocal_rank_fusion(
        [vis_ids.tolist(), txt_ranked_ids],
        [vis_weight, txt_weight],
    )
    hits = hits[:candidates]
    hits = _bge_rerank_hits(query, hits)
    return hits, plan


def _render_response_markdown(
    results: List[Dict],
    summary: str,
    plan: dict,
    use_llm_rewrite: bool,
    score_title: str,
) -> str:
    lines: list[str] = []
    if use_llm_rewrite:
        lines.append(
            f"🔍 **Декомпозиция запроса:**  "
            f"visual=`{plan['visual_query']}` ({plan['visual_weight']:.0%}) | "
            f"text=`{plan['text_query']}` ({plan['text_weight']:.0%})\n"
        )

    lines.append("### Топ результатов\n")
    for i, r in enumerate(results, 1):
        ts = f"{_fmt_time(r['start_sec'])} – {_fmt_time(r['end_sec'])}"
        score = r.get("vlm_score", r.get("retrieval_score", 0))
        reason = r.get("vlm_reason", "—")
        lines.append(
            f"**{i}. {r['video']}** — `{ts}`  "
            f"({score_title}: {score:.3f})\n> {reason}\n"
        )

    lines.append(f"\n---\n### 💬 Общий ответ\n{summary}")
    return "\n".join(lines)


def run_search(
    query: str,
    vlm_provider: str,
    vlm_model: str,
    top_k: int,
    candidates: int,
    data_dir: str,
    use_vlm: bool = True,
    use_llm_rewrite: bool = True,
    api_key: str = "",
) -> Tuple[List[Dict], str, dict]:
    """
    Full pipeline:
      1. LLM decomposes query → visual_query + text_query + weights
      2. Encode each sub-query separately with SigLIP
      3. Search visual.index with visual_query, text.index with text_query
      4. Weighted RRF using LLM-decided weights
      5. VLM re-rank → summary

    Returns (results_list, summary_text, query_plan_dict).
    """
    global VIS_IDX, TXT_IDX, METADATA, VIS_MODEL, VIS_PROC, TXT_MODEL, TXT_TOK, DEVICE

    api_key = api_key or OPENROUTER_API_KEY

    hits, plan = _retrieve_hits_and_plan(
        query=query,
        llm_model=vlm_model,
        candidates=candidates,
        use_llm_rewrite=use_llm_rewrite,
        api_key=api_key,
    )

    if not use_vlm:
        results = _build_results_from_hits(hits, top_k=top_k)
        summary = "(VLM отключен, показан быстрый retrieval+BGE rerank)"
        return results, summary, plan

    # ── Step 5: VLM re-rank + summary ─────────────────────────────────────────
    results = rerank(
        hits, METADATA, query,
        api_key=api_key,
        video_dir=data_dir,
        model=vlm_model,
        provider=vlm_provider,
        use_vision=True,
        n_frames=2,
        top_k=top_k,
    )
    summary = _generate_summary(query, results, model=vlm_model, api_key=api_key)
    return results, summary, plan


def init_runtime(
    db_dir: str = "db",
    data_dir: str = "data",
    device: str = "cpu",
    vlm_provider: str = "openrouter",
    vlm_model: str = DEFAULT_LLM_MODEL,
    top_k: int = 5,
    candidates: int = 15,
    api_key: str = "",
    disable_vlm: bool = False,
) -> None:
    """
    Initialize app runtime without launching Gradio.
    Can be used from scripts/notebooks for pure function calls.
    """
    global VIS_IDX, TXT_IDX, METADATA, VIS_MODEL, VIS_PROC, TXT_MODEL, TXT_TOK
    global DEVICE, DATA_DIR, VLM_PROVIDER, VLM_MODEL, TOP_K, CANDIDATES, OPENROUTER_API_KEY
    global USE_VLM_DEFAULT

    DEVICE = device
    DATA_DIR = Path(data_dir)
    VLM_PROVIDER = vlm_provider
    VLM_MODEL = vlm_model
    TOP_K = top_k
    CANDIDATES = candidates
    USE_VLM_DEFAULT = not disable_vlm

    if api_key:
        OPENROUTER_API_KEY = api_key

    if not OPENROUTER_API_KEY:
        print(
            "[WARN] OPENROUTER_API_KEY is not set. "
            "LLM query rewrite and VLM re-ranking will be skipped.\n"
            "Set it in .env or as an env var: OPENROUTER_API_KEY=sk-or-..."
        )

    print("Loading FAISS database …")
    VIS_IDX, TXT_IDX, METADATA = load_db(db_dir)

    VIS_MODEL, VIS_PROC = load_visual_model(DEVICE)
    TXT_MODEL, TXT_TOK  = load_text_model(DEVICE)
    print("Runtime ready.")


def search_without_ui(
    query: str,
    use_vlm: Optional[bool] = None,
    use_llm_rewrite: bool = True,
    api_key: str = "",
) -> Tuple[List[Dict], str, dict]:
    """
    Public function entrypoint for retrieval/rerank without Gradio UI.
    Requires init_runtime(...) to be called beforehand.
    """
    if VIS_IDX is None or TXT_IDX is None or VIS_MODEL is None or TXT_MODEL is None:
        raise RuntimeError(
            "Runtime is not initialized. Call init_runtime(...) before search_without_ui(...)."
        )
    if use_vlm is None:
        use_vlm = USE_VLM_DEFAULT
    return run_search(
        query=query,
        vlm_provider=VLM_PROVIDER,
        vlm_model=VLM_MODEL,
        top_k=TOP_K,
        candidates=CANDIDATES,
        data_dir=str(DATA_DIR),
        use_vlm=use_vlm,
        use_llm_rewrite=use_llm_rewrite,
        api_key=api_key,
    )


def _print_console_results(
    query: str,
    results: List[Dict],
    summary: str,
    plan: dict,
    use_llm_rewrite: bool,
) -> None:
    print(f"\nQuery: {query}")
    if use_llm_rewrite:
        print(
            f"Plan: visual='{plan['visual_query']}' ({plan['visual_weight']:.0%}), "
            f"text='{plan['text_query']}' ({plan['text_weight']:.0%})"
        )
    print("Results:")
    for i, r in enumerate(results, 1):
        ts = f"{_fmt_time(r['start_sec'])}–{_fmt_time(r['end_sec'])}"
        score = r.get("vlm_score", r.get("faiss_score", 0.0))
        reason = (r.get("vlm_reason") or "—").replace("\n", " ")
        print(f"  {i}. {r['video']} {ts} score={score:.3f} reason={reason}")
    print(f"Summary: {summary}")


def _run_headless_mode(args: argparse.Namespace, startup_api_key: str) -> None:
    use_llm_rewrite = not args.disable_llm_rewrite
    use_vlm = not args.disable_vlm

    if args.queries_csv:
        in_path = Path(args.queries_csv)
        if not in_path.exists():
            raise FileNotFoundError(f"queries_csv not found: {in_path}")

        rows_out: List[Dict] = []
        with open(in_path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError(f"queries_csv has no header: {in_path}")
            missing = {args.query_col, args.query_id_col} - set(reader.fieldnames)
            if missing:
                raise ValueError(f"queries_csv missing columns: {sorted(missing)}")

            for row in reader:
                qid = row.get(args.query_id_col, "")
                query = str(row.get(args.query_col, "") or "").strip()
                if not query:
                    continue
                results, summary, plan = search_without_ui(
                    query=query,
                    use_vlm=use_vlm,
                    use_llm_rewrite=use_llm_rewrite,
                    api_key=startup_api_key,
                )
                for rank, r in enumerate(results, 1):
                    score = float(r.get("vlm_score", r.get("faiss_score", 0.0)))
                    rows_out.append(
                        {
                            args.query_id_col: qid,
                            args.query_col: query,
                            "rank": rank,
                            "score": score,
                            "video": r.get("video", ""),
                            "start_sec": float(r.get("start_sec", 0.0)),
                            "end_sec": float(r.get("end_sec", 0.0)),
                            "reason": r.get("vlm_reason", ""),
                            "summary": summary,
                            "visual_query": plan.get("visual_query", ""),
                            "text_query": plan.get("text_query", ""),
                            "visual_weight": plan.get("visual_weight", 0.5),
                            "text_weight": plan.get("text_weight", 0.5),
                        }
                    )

        out_path = Path(args.output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            if rows_out:
                fieldnames = list(rows_out[0].keys())
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows_out)
            else:
                writer = csv.writer(f)
                writer.writerow([args.query_id_col, args.query_col, "rank", "score", "video", "start_sec", "end_sec"])
        print(f"Saved headless results: {out_path}")
        return

    if not args.query.strip():
        raise ValueError("In --no_ui mode provide --query or --queries_csv")

    results, summary, plan = search_without_ui(
        query=args.query,
        use_vlm=use_vlm,
        use_llm_rewrite=use_llm_rewrite,
        api_key=startup_api_key,
    )
    _print_console_results(args.query, results, summary, plan, use_llm_rewrite)


# ── Gradio callbacks ──────────────────────────────────────────────────────────

def chat_fn(message: str, history: list,
            vlm_provider: str, vlm_model: str, top_k: int, candidates: int,
            data_dir: str, use_vlm: bool, use_llm_rewrite: bool,
            api_key: str = ""):
    """Main chat handler – returns (updated_history, results_state, choices_update)."""
    if not message.strip():
        yield history, [], gr.update(choices=[], value=None), None
        return

    # Acknowledge immediately
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": "⏳ Ищу…"},
    ]
    yield history, [], gr.update(choices=[], value=None), None

    top_k = int(top_k)
    candidates = int(candidates)
    api_key = api_key or OPENROUTER_API_KEY

    try:
        hits, plan = _retrieve_hits_and_plan(
            query=message,
            llm_model=vlm_model,
            candidates=candidates,
            use_llm_rewrite=use_llm_rewrite,
            api_key=api_key,
        )
        fast_results = _build_results_from_hits(hits, top_k=top_k)
    except Exception as exc:
        history[-1]["content"] = f"❌ Ошибка: {exc}"
        yield history, [], gr.update(choices=[], value=None), None
        return

    fast_summary = "Быстрый этап: retrieval + BGE rerank. Дорaнжирование VLM выполняется…" if use_vlm else "Показан быстрый этап retrieval + BGE rerank."
    history[-1]["content"] = _render_response_markdown(
        results=fast_results,
        summary=fast_summary,
        plan=plan,
        use_llm_rewrite=use_llm_rewrite,
        score_title="Retrieval",
    )
    choices = [
        f"{i}. {r['video']}  {_fmt_time(r['start_sec'])}–{_fmt_time(r['end_sec'])}"
        for i, r in enumerate(fast_results, 1)
    ]
    yield history, fast_results, gr.update(choices=choices, value=None), None

    if not use_vlm:
        return

    try:
        results = rerank(
            hits=hits,
            metadata=METADATA,
            query=message,
            api_key=api_key,
            video_dir=data_dir,
            model=vlm_model,
            provider=vlm_provider,
            use_vision=True,
            n_frames=2,
            top_k=top_k,
        )
        summary = _generate_summary(message, results, model=vlm_model, api_key=api_key)
    except Exception as exc:
        history[-1]["content"] += f"\n\n⚠️ VLM этап не выполнен: {exc}"
        yield history, fast_results, gr.update(choices=choices, value=None), None
        return

    history[-1]["content"] = _render_response_markdown(
        results=results,
        summary=summary,
        plan=plan,
        use_llm_rewrite=use_llm_rewrite,
        score_title="VLM",
    )
    choices = [
        f"{i}. {r['video']}  {_fmt_time(r['start_sec'])}–{_fmt_time(r['end_sec'])}"
        for i, r in enumerate(results, 1)
    ]
    yield history, results, gr.update(choices=choices, value=None), None


def show_clip(choice: Optional[str], results: list, data_dir: str):
    """Extract and return video clip for the selected result."""
    if not choice or not results:
        return None

    # Parse index from "1. video.mp4 ..."
    try:
        idx = int(choice.split(".")[0]) - 1
    except (ValueError, IndexError):
        return None

    if idx < 0 or idx >= len(results):
        return None

    scene     = results[idx]
    video_path = str(Path(data_dir) / scene["video"])

    if not Path(video_path).exists():
        return None

    return _extract_clip(video_path, scene["start_sec"], scene["end_sec"])


# ── Build UI ──────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    global USE_VLM_DEFAULT
    with gr.Blocks(title="Video RAG Search") as demo:
        gr.Markdown(
            "# 🎬 Video RAG Search\n"
            "Ищи моменты в видеоархиве на естественном языке. "
            "Система использует SigLIP + FAISS + VLM (Ollama/OpenRouter) для поиска и ранжирования."
        )

        results_state = gr.State([])

        with gr.Row():
            # ── Left column: chat ──────────────────────────────────────────
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Диалог",
                    height=520,
                )
                with gr.Row():
                    query_box = gr.Textbox(
                        placeholder="Введи запрос, например: «Шрек бежит по болоту»",
                        show_label=False,
                        scale=5,
                    )
                    send_btn = gr.Button("🔍 Найти", variant="primary", scale=1)

                with gr.Accordion("⚙️ Настройки", open=False):
                    with gr.Row():
                        vlm_provider_box = gr.Dropdown(
                            choices=["ollama", "openrouter"],
                            value=VLM_PROVIDER,
                            label="VLM provider",
                        )
                    with gr.Row():
                        vlm_model_box = gr.Textbox(
                            value=VLM_MODEL, label="OpenRouter модель"
                        )
                        data_dir_box = gr.Textbox(
                            value=str(DATA_DIR), label="Папка с видео (data_dir)"
                        )
                    api_key_box = gr.Textbox(
                        value="",
                        label="OpenRouter API Key",
                        type="password",
                        placeholder="sk-or-v1-...",
                    )
                    with gr.Row():
                        top_k_slider = gr.Slider(
                            1, 10, value=TOP_K, step=1, label="Top-K результатов"
                        )
                        cand_slider = gr.Slider(
                            5, 40, value=CANDIDATES, step=5,
                            label="Кандидатов для VLM"
                        )
                    with gr.Row():
                        use_vlm_chk = gr.Checkbox(
                            value=USE_VLM_DEFAULT, label="Использовать VLM re-ranking (OpenRouter)"
                        )
                        use_rewrite_chk = gr.Checkbox(
                            value=True, label="LLM декомпозиция запроса"
                        )

            # ── Right column: clip viewer ──────────────────────────────────
            with gr.Column(scale=2):
                gr.Markdown("### 🎞️ Просмотр клипа")
                scene_radio = gr.Radio(
                    choices=[],
                    label="Выбери сцену для просмотра",
                    interactive=True,
                )
                video_player = gr.Video(
                    label="Фрагмент видео",
                    height=340,
                    interactive=False,
                )
                gr.Markdown(
                    "_Нажми на сцену слева, чтобы посмотреть соответствующий клип._",
                    elem_id="hint",
                )

        # ── Wiring ────────────────────────────────────────────────────────
        search_inputs = [
            query_box, chatbot,
            vlm_provider_box, vlm_model_box, top_k_slider, cand_slider, data_dir_box,
            use_vlm_chk, use_rewrite_chk, api_key_box,
        ]
        search_outputs = [chatbot, results_state, scene_radio, video_player]

        send_btn.click(
            fn=chat_fn,
            inputs=search_inputs,
            outputs=search_outputs,
        )
        query_box.submit(
            fn=chat_fn,
            inputs=search_inputs,
            outputs=search_outputs,
        )

        scene_radio.change(
            fn=show_clip,
            inputs=[scene_radio, results_state, data_dir_box],
            outputs=[video_player],
        )

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--db_dir",    default="db")
    p.add_argument("--data_dir",  default="data")
    p.add_argument("--device",    default="cpu")
    p.add_argument("--vlm_provider", default="openrouter", choices=["ollama", "openrouter"])
    p.add_argument("--vlm_model", default=DEFAULT_LLM_MODEL)
    p.add_argument("--top_k",     type=int, default=5)
    p.add_argument("--candidates",type=int, default=15)
    p.add_argument(
        "--api_key_file",
        default="",
        help="Path to file containing OpenRouter API key (safer than CLI argument)",
    )
    p.add_argument(
        "--disable_vlm",
        action="store_true",
        help="Disable VLM reranker and use retriever-only mode by default",
    )
    p.add_argument("--no_ui", action="store_true", help="Run in console mode (no Gradio)")
    p.add_argument("--query", default="", help="Single query for --no_ui mode")
    p.add_argument("--queries_csv", default="", help="CSV with queries for --no_ui mode")
    p.add_argument("--output_csv", default="retrieval_topk.csv", help="Output CSV path for --no_ui batch mode")
    p.add_argument("--query_col", default="question", help="Query text column name for --queries_csv")
    p.add_argument("--query_id_col", default="query_id", help="Query ID column name for --queries_csv")
    p.add_argument(
        "--disable_llm_rewrite",
        action="store_true",
        help="Disable LLM query decomposition and use the raw query for both retrievers",
    )
    p.add_argument("--port",      type=int, default=7860)
    p.add_argument("--share",     action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    startup_api_key = _resolve_startup_api_key(api_key_file=args.api_key_file)
    init_runtime(
        db_dir=args.db_dir,
        data_dir=args.data_dir,
        device=args.device,
        vlm_provider=args.vlm_provider,
        vlm_model=args.vlm_model,
        top_k=args.top_k,
        candidates=args.candidates,
        api_key=startup_api_key,
        disable_vlm=args.disable_vlm,
    )

    try:
        if args.no_ui:
            _run_headless_mode(args, startup_api_key)
        else:
            print("Ready! Starting Gradio …\n")
            demo = build_ui()
            demo.launch(server_port=args.port, share=args.share, theme=gr.themes.Soft())
    finally:
        # Cleanup temp clips
        for f in _TMP_CLIPS:
            try:
                os.unlink(f)
            except OSError:
                pass


if __name__ == "__main__":
    main()
