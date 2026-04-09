"""
ANN search over the Video-RAG FAISS database.

Supports two retrieval modes (can be combined via Reciprocal Rank Fusion):
  - visual   : text query → SigLIP text encoder → search in image-embedding index
  - speech   : text query → SigLIP text encoder → search in transcript-embedding index
  - fused    : RRF over both (default)

Optional VLM re-ranking via Ollama/OpenRouter:
  python search.py --query "Шрек бежит" --vlm
  python search.py --query "погоня" --vlm --vlm_model qwen3.5 --vlm_candidates 15

Usage:
    python search.py --query "Шрек бежит по болоту"
    python search.py --query "герой разговаривает с ослом" --mode visual --top_k 5
    python search.py --query "погоня" --mode speech
"""

import json
import argparse
import os
from typing import List, Dict, Tuple


# Conservative defaults reduce native runtime shutdown crashes on macOS.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import faiss

from src.embed import (
    load_db,
    load_visual_model,
    load_text_model,
    encode_visual_query,
    encode_text_query,
)
from src.metadata_schema import transcript_text


# ── Retrieval ─────────────────────────────────────────────────────────────────

def search_index(
    index: faiss.Index,
    query_vec: np.ndarray,
    top_k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (scores, faiss_ids) arrays of length top_k."""
    scores, ids = index.search(query_vec, top_k)
    return scores[0], ids[0]


def _scene_has_text_signal(scene: Dict) -> bool:
    """True when a scene contains meaningful text-side signal for speech search."""
    if transcript_text(scene):
        return True
    if str(scene.get("face_context_text") or "").strip():
        return True
    if scene.get("actors_in_frame") or scene.get("characters_in_frame"):
        return True
    return False


def _filter_scored_hits_by_text_signal(
    scores: np.ndarray,
    ids: np.ndarray,
    metadata: List[Dict],
    top_k: int,
) -> List[Tuple[float, int]]:
    """Keep only text-informative scenes while preserving score order."""
    out: List[Tuple[float, int]] = []
    for score, fid in zip(scores.tolist(), ids.tolist()):
        if fid < 0 or fid >= len(metadata):
            continue
        if not _scene_has_text_signal(metadata[int(fid)]):
            continue
        out.append((float(score), int(fid)))
        if len(out) >= top_k:
            break
    return out


def reciprocal_rank_fusion(
    rankings: List[List[int]],
    k: int = 60,
) -> List[Tuple[float, int]]:
    """
    Fuse multiple ranked lists via RRF.

    Args:
        rankings: List of lists of faiss IDs (each ordered best→worst).
        k:        RRF constant (default 60 from Cormack 2009).
    Returns:
        List of (rrf_score, faiss_id) sorted descending.
    """
    scores: Dict[int, float] = {}
    for ranked_list in rankings:
        for rank, fid in enumerate(ranked_list):
            if fid < 0:   # FAISS returns -1 for missing
                continue
            scores[fid] = scores.get(fid, 0.0) + 1.0 / (k + rank + 1)
    fused_hits = [(score, fid) for fid, score in scores.items()]
    return sorted(fused_hits, key=lambda x: -x[0])


def weighted_reciprocal_rank_fusion(
    rankings: List[List[int]],
    weights: List[float],
    k: int = 60,
) -> List[Tuple[float, int]]:
    """
    Weighted RRF over multiple ranked lists.

    Args:
        rankings: List of lists of faiss IDs (each ordered best→worst).
        weights:  Per-list weights (same length as rankings). Auto-normalised.
        k:        RRF constant (default 60).
    Returns:
        List of (weighted_rrf_score, faiss_id) sorted descending.
    """
    total = sum(weights)
    if total <= 0:
        norm_w = [1.0 / len(weights)] * len(weights)
    else:
        norm_w = [w / total for w in weights]

    scores: Dict[int, float] = {}
    for ranked_list, w in zip(rankings, norm_w):
        for rank, fid in enumerate(ranked_list):
            if fid < 0:
                continue
            scores[fid] = scores.get(fid, 0.0) + w / (k + rank + 1)
    fused_hits = [(score, fid) for fid, score in scores.items()]
    return sorted(fused_hits, key=lambda x: -x[0])


# ── Pretty print ──────────────────────────────────────────────────────────────

def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def print_results(
    hits: List[Tuple[float, int]],
    metadata: List[Dict],
    top_k: int,
) -> None:
    print(f"\n{'─'*70}")
    print(f"{'#':<4} {'Score':>7}  {'Video':<34} {'Time':<13} Transcript")
    print(f"{'─'*70}")
    for rank, (score, fid) in enumerate(hits[:top_k], 1):
        m = metadata[int(fid)]
        time_str = f"{_fmt_time(m['start_sec'])}–{_fmt_time(m['end_sec'])}"
        transcript = (transcript_text(m) or "—")[:55]
        print(f"{rank:<4} {score:>7.4f}  {m['video']:<34} {time_str:<13} {transcript}")
    print(f"{'─'*70}\n")


def print_vlm_results(results: List[Dict]) -> None:
    print(f"\n{'─'*70}")
    print(f"{'#':<4} {'VLM':>5}  {'Video':<34} {'Time':<13} Reason")
    print(f"{'─'*70}")
    for rank, r in enumerate(results, 1):
        time_str = f"{_fmt_time(r['start_sec'])}–{_fmt_time(r['end_sec'])}"
        reason = (r.get("vlm_reason") or "—")[:55]
        print(f"{rank:<4} {r['vlm_score']:>5.1f}  {r['video']:<34} {time_str:<13} {reason}")
    print(f"{'─'*70}\n")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Search Video-RAG FAISS DB")
    parser.add_argument("--query",           required=True)
    parser.add_argument("--db_dir",          default="db")
    parser.add_argument("--data_dir",        default="data",
                        help="Directory with video files (used by VLM for frame extraction)")
    parser.add_argument("--mode",            default="fused",
                        choices=["visual", "speech", "fused"])
    parser.add_argument("--top_k",           type=int, default=5)
    parser.add_argument(
        "--include_empty_speech",
        action="store_true",
        help="Do not filter scenes with empty transcript/person context in speech/fused mode.",
    )
    parser.add_argument("--device",          default="cpu")
    parser.add_argument("--hf_cache_dir",    default=".model_cache/hf",
                        help="Local cache dir for HuggingFace models")
    parser.add_argument("--offline_models",  action="store_true",
                        help="Load models from local cache only (no internet downloads)")
    # VLM re-ranking
    parser.add_argument("--vlm",             action="store_true",
                        help="Re-rank FAISS results with a VLM provider")
    parser.add_argument("--vlm_provider",    default="ollama",
                        choices=["ollama", "openrouter"],
                        help="VLM provider: ollama|openrouter")
    parser.add_argument("--vlm_model",       default="qwen3.5",
                        help="Model name for selected provider")
    parser.add_argument("--vlm_candidates",  type=int, default=15,
                        help="How many FAISS candidates to send to VLM")
    parser.add_argument("--vlm_frames",      type=int, default=4,
                        help="Frames per scene for VLM")
    parser.add_argument("--vlm_text_only",   action="store_true",
                        help="Use transcript only (no frames), for text-only models")
    args = parser.parse_args()

    # Load DB
    vis_idx, txt_idx, metadata = load_db(args.db_dir)

    print(f"Query: \"{args.query}\"  (mode={args.mode})")

    candidate_k = args.vlm_candidates if args.vlm else args.top_k * 3
    speech_candidate_k = max(candidate_k * 8, 200)

    if args.mode == "visual":
        print("Loading visual query encoder (SigLIP2) …")
        vis_model, vis_proc = load_visual_model(
            args.device,
            cache_dir=args.hf_cache_dir,
            local_files_only=args.offline_models,
        )
        q_vis = encode_visual_query(args.query, vis_model, vis_proc, args.device)
        scores, ids = search_index(vis_idx, q_vis, candidate_k)
        hits = list(zip(scores.tolist(), ids.tolist()))

    elif args.mode == "speech":
        print("Loading text query encoder (BGE-M3) …")
        txt_model, txt_tok = load_text_model(
            args.device,
            cache_dir=args.hf_cache_dir,
            local_files_only=args.offline_models,
        )
        q_txt = encode_text_query(args.query, txt_model, txt_tok, args.device)
        scores, ids = search_index(txt_idx, q_txt, speech_candidate_k)
        if args.include_empty_speech:
            hits = list(zip(scores.tolist(), ids.tolist()))
        else:
            hits = _filter_scored_hits_by_text_signal(
                scores=scores,
                ids=ids,
                metadata=metadata,
                top_k=candidate_k,
            )
        if not hits:
            # Fallback for very sparse metadata.
            hits = list(zip(scores.tolist(), ids.tolist()))

    else:   # fused
        print("Loading visual query encoder (SigLIP2) …")
        vis_model, vis_proc = load_visual_model(
            args.device,
            cache_dir=args.hf_cache_dir,
            local_files_only=args.offline_models,
        )
        print("Loading text query encoder (BGE-M3) …")
        txt_model, txt_tok = load_text_model(
            args.device,
            cache_dir=args.hf_cache_dir,
            local_files_only=args.offline_models,
        )
        q_vis = encode_visual_query(args.query, vis_model, vis_proc, args.device)
        q_txt = encode_text_query(args.query, txt_model, txt_tok, args.device)
        _, vis_ids = search_index(vis_idx, q_vis, candidate_k)
        txt_scores, txt_ids = search_index(txt_idx, q_txt, speech_candidate_k)
        if args.include_empty_speech:
            txt_ranked_ids = [int(fid) for fid in txt_ids.tolist() if int(fid) >= 0]
        else:
            txt_ranked_ids = [
                fid
                for _, fid in _filter_scored_hits_by_text_signal(
                    scores=txt_scores,
                    ids=txt_ids,
                    metadata=metadata,
                    top_k=candidate_k,
                )
            ]
        if not txt_ranked_ids:
            txt_ranked_ids = [int(fid) for fid in txt_ids.tolist() if int(fid) >= 0]
        hits = reciprocal_rank_fusion([vis_ids.tolist(), txt_ranked_ids])

    print(hits)
    if args.vlm:
        from src.vlm_rerank import rerank
        print(
            f"Re-ranking top-{len(hits)} with "
            f"{args.vlm_provider}/{args.vlm_model} …"
        )
        vlm_results = rerank(
            hits, metadata, args.query,
            video_dir=args.data_dir,
            model=args.vlm_model,
            provider=args.vlm_provider,
            use_vision=not args.vlm_text_only,
            n_frames=args.vlm_frames,
            top_k=args.top_k,
        )
        print_vlm_results(vlm_results)
    else:
        print_results(hits, metadata, args.top_k)


if __name__ == "__main__":
    main()
