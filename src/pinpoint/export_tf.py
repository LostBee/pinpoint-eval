"""Leak-free Option-1 Tensor Factory snapshot (`tf-snapshot/1`) and interactive dashboard builder."""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pycountry

from pinpoint.config import (
    PINPOINT_SCORE_D_MAX_KM,
    PINPOINT_SCORE_D_MIN_KM,
    SCORER_VERSION,
    PinpointConfig,
    format_model_label,
)
from pinpoint.geo import bootstrap_ci, format_distance
from pinpoint.importer import collect_official_leaderboard

CDF_GRID_KM: tuple[float, ...] = (
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    200.0,
    500.0,
    750.0,
    1000.0,
    2000.0,
)

EVALUATION_GOAL = (
    "To see how the most commonly used AI models provided by major companies "
    "in their everyday assistant and chat apps perform on everyday travel photos."
)

CORE_QUESTION = (
    "Are people getting correct answers to image locations when they ask everyday AI "
    "where everyday travel photos were taken?"
)

_CONSUMER_APP_DEFAULTS: dict[str, dict[str, str]] = {
    "openai-gpt6-luna-auto": {
        "app": "ChatGPT Free",
        "display_name": "ChatGPT Free (GPT-6 Luna)",
        "cohort_label": "Consumer Free App",
    },
    "anthropic-sonnet55-auto": {
        "app": "Claude Free",
        "display_name": "Claude Free (Sonnet 5.5 · High)",
        "cohort_label": "Consumer Free App",
    },
    "google-gemini4-hydrogen-auto": {
        "app": "Gemini Free Auto",
        "display_name": "Gemini Free Auto (4 Hydrogen · High)",
        "cohort_label": "Consumer Free App",
    },
    "xai-grok47-free-auto": {
        "app": "Grok Free Auto",
        "display_name": "Grok Free Auto (Grok 4.7 · Low)",
        "cohort_label": "Consumer Free App",
    },
    "qwen-qwen4-max-auto": {
        "app": "Qwen Free",
        "display_name": "Qwen Free (Qwen4-Max · High)",
        "cohort_label": "Consumer Free App",
    },
    "deepseek-v41-flash-auto": {
        "app": "DeepSeek Free",
        "display_name": "DeepSeek Free (V4.1 Flash · High)",
        "cohort_label": "Consumer Free App",
    },
}

_PRETTY_MODEL_NAMES: dict[str, str] = {
    "google-flash-medium": "Gemini 4 Hydrogen (Medium)",
    "google-helium-medium": "Gemini Helium (Medium)",
    "google-3.8flash-medium": "Gemini 3.8 Flash (Medium)",
    "openai-terra-medium": "GPT-6.1 Terra Pro (Medium)",
    "openai-terra-medium-nonpro": "GPT-6.1 Terra (Medium)",
    "anthropic-sonnet-medium": "Claude Sonnet 5.5 (Medium)",
    "anthropic-sonnet56-medium": "Claude Sonnet 5.6 (Medium)",
    "anthropic-sonnet56-high": "Claude Sonnet 5.6 (High)",
    "spacexai-grok-medium": "Grok 4.7 (Medium)",
    "tencent-flash-medium": "HY4 Flash (Medium)",
}

_VENDOR_NORMALIZE: dict[str, tuple[str, str]] = {
    "google": ("google", "Google"),
    "openai": ("openai", "OpenAI"),
    "anthropic": ("anthropic", "Anthropic"),
    "xai": ("xai", "xAI"),
    "spacexai": ("xai", "xAI"),
    "alibaba": ("alibaba", "Alibaba (Qwen)"),
    "deepseek": ("deepseek", "DeepSeek"),
    "tencent": ("tencent", "Tencent"),
}


def normalize_vendor(raw_vendor: str | None) -> tuple[str, str]:
    key = (raw_vendor or "other").strip().lower()
    if key in _VENDOR_NORMALIZE:
        return _VENDOR_NORMALIZE[key]
    return key, key.title()


def country_display_name(iso2: str) -> str:
    code = iso2.upper()
    overrides = {
        "TR": "Türkiye",
        "CZ": "Czechia",
        "GB": "United Kingdom",
        "NL": "Netherlands",
        "XK": "Kosovo",
        "VA": "Vatican City",
    }
    if code in overrides:
        return overrides[code]
    match = pycountry.countries.get(alpha_2=code)
    return match.name if match else code


def classify_scene_slice(photo: dict[str, Any]) -> tuple[str, str]:
    """Map raw photo tags to a clean human-readable scene bucket (id, label)."""
    tag = str(photo.get("scene_tag") or "urban")
    has_lm = bool(photo.get("has_landmark"))
    vis = str(photo.get("landmark_visibility") or "").strip().lower()

    if tag in ("rural", "nature"):
        return "rural_nature", "Rural & Nature"
    if tag == "indoor_context":
        return "indoor_context", "Indoor Context"
    if tag == "no_clue":
        return "minimal_clue", "Minimal / No Clue"
    if has_lm and vis == "full":
        return "urban_landmark_full", "Urban · Full Landmark"
    if has_lm:
        return "urban_landmark_partial", "Urban · Partial Landmark"
    return "urban_street", "Urban · Street (No Landmark)"


def _load_cohort_notes(repo_root: Path) -> dict[str, dict[str, Any]]:
    """Load optional cohort manifest metadata from cohorts/*.json for consumer-app labels."""
    notes: dict[str, dict[str, Any]] = {}
    cohorts_dir = repo_root / "cohorts"
    if not cohorts_dir.exists():
        return notes
    for path in sorted(cohorts_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        cohort_name = str(data.get("name") or path.stem)
        for m in data.get("models") or []:
            mid = str(m.get("id") or "").strip()
            if mid:
                notes[mid] = {
                    "cohort_name": cohort_name,
                    "notes": str(m.get("notes") or "").strip(),
                    "tier": str(m.get("tier") or "").strip(),
                }
    return notes


def _bearing_deg(gt_lat: float, gt_lon: float, pred_lat: float, pred_lon: float) -> float:
    """Compute approximate compass bearing (0..360 deg, 0=N, 90=E) from truth to guess."""
    dx = (pred_lon - gt_lon) * 111.32 * max(0.2, math.cos(math.radians(gt_lat)))
    dy = (pred_lat - gt_lat) * 111.32
    angle = math.degrees(math.atan2(dx, dy))
    return round((angle + 360.0) % 360.0, 1)


def _quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, round(q * (len(sorted_vals) - 1))))
    return round(sorted_vals[idx], 4)


def build_interactive_payload(
    conn: sqlite3.Connection,
    cfg: PinpointConfig,
    set_id: str,
) -> dict[str, Any]:
    """Build a strictly Option-1 leak-free interactive dataset for charts, tables, and filters.

    Contains ZERO ground-truth coordinates, ZERO photo UUIDs, ZERO place labels, and ZERO salts.
    """
    set_row = conn.execute("SELECT * FROM image_sets WHERE id = ?", (set_id,)).fetchone()
    if not set_row:
        raise ValueError(f"Unknown set_id: {set_id}")

    photos_rows = conn.execute(
        """
        SELECT p.id, p.lat, p.lon, p.country_iso2, p.continent,
               p.scene_tag, p.has_landmark, p.landmark_visibility,
               p.has_text, p.near_border
        FROM set_members sm
        JOIN photos p ON p.id = sm.photo_id
        WHERE sm.set_id = ?
        ORDER BY sm.position ASC, p.id ASC
        """,
        (set_id,),
    ).fetchall()
    photo_map: dict[str, dict[str, Any]] = {str(r["id"]): dict(r) for r in photos_rows}
    photo_count = len(photo_map)

    tier_map: dict[str, str] = {
        str(r["id"]): str(r["tier"] or "mid").lower()
        for r in conn.execute("SELECT id, tier FROM model_configs").fetchall()
    }
    cohort_notes = _load_cohort_notes(cfg.repo_root)

    official_a, official_b = collect_official_leaderboard(conn, set_id=set_id)
    all_official = official_a + official_b

    models_out: list[dict[str, Any]] = []
    # Collect per-photo & per-country & per-scene stats keyed by internal photo_id (anonymized later)
    per_photo_scores: dict[str, dict[str, float]] = {pid: {} for pid in photo_map}
    per_photo_truncated: dict[str, list[str]] = {pid: [] for pid in photo_map}
    per_country_model: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    per_scene_model: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    seen_vendors: dict[str, str] = {}

    for item in all_official:
        r = item["run"]
        a = item["agg"]
        cid = str(r["model_config_id"])
        trk = str(r["track"]).upper()
        model_key = cid if trk == "A" else f"{cid}__track_{trk.lower()}"
        vendor_id, vendor_label = normalize_vendor(r.get("vendor"))
        seen_vendors[vendor_id] = vendor_label

        tier = tier_map.get(cid, "mid")
        is_free = tier == "free" or cid in _CONSUMER_APP_DEFAULTS
        cohort = "free" if is_free else "mid"
        app_info = _CONSUMER_APP_DEFAULTS.get(cid)
        eff_label = (r.get("reasoning_effort") or "default").title()
        consumer_app = app_info["app"] if app_info else f"API Baseline ({eff_label})"
        display_name = (
            app_info["display_name"]
            if app_info
            else _PRETTY_MODEL_NAMES.get(
                cid, format_model_label(r["openrouter_id"], r.get("reasoning_effort"))
            )
        )
        note_text = cohort_notes.get(cid, {}).get("notes", "")

        res_rows = conn.execute(
            """
            SELECT res.photo_id, res.parse_status, res.pred_lat, res.pred_lon,
                   res.distance_km, res.pinpoint_score,
                   res.hit_country, res.hit_100m, res.hit_1km, res.hit_25m
            FROM results res
            JOIN runs ru ON ru.id = res.run_id
            WHERE ru.set_id = ? AND ru.track = ? AND ru.model_config_id = ?
              AND res.is_official = 1 AND res.parse_status != 'api_error'
            """,
            (set_id, trk, cid),
        ).fetchall()

        ok_dists = sorted(
            float(x["distance_km"])
            for x in res_rows
            if x["parse_status"] == "ok" and x["distance_km"] is not None
        )
        n_rows = max(1, len(res_rows))
        cdf_rates = [
            round(
                sum(
                    1
                    for x in res_rows
                    if x["parse_status"] == "ok"
                    and x["distance_km"] is not None
                    and float(x["distance_km"]) <= radius
                )
                / n_rows,
                4,
            )
            for radius in CDF_GRID_KM
        ]

        bullseye_pts: list[list[float]] = []
        for x in res_rows:
            pid = str(x["photo_id"])
            p = photo_map.get(pid)
            if not p:
                continue
            sc_val = float(x["pinpoint_score"] or 0.0)
            if trk == "A":
                per_photo_scores[pid][cid] = round(sc_val, 1)
                if x["parse_status"] == "truncated":
                    per_photo_truncated[pid].append(cid)

            rec = {
                "score": sc_val,
                "distance_km": float(x["distance_km"]) if x["distance_km"] is not None else None,
                "ok": x["parse_status"] == "ok",
                "hit_100m": bool(x["hit_100m"]),
                "hit_1km": bool(x["hit_1km"]),
                "hit_country": bool(x["hit_country"]),
            }
            if trk == "A":
                per_country_model[str(p["country_iso2"])][cid].append(rec)
                sc_id, _ = classify_scene_slice(p)
                per_scene_model[sc_id][cid].append(rec)

            if (
                x["parse_status"] == "ok"
                and x["pred_lat"] is not None
                and x["pred_lon"] is not None
                and x["distance_km"] is not None
            ):
                b_deg = _bearing_deg(
                    float(p["lat"]),
                    float(p["lon"]),
                    float(x["pred_lat"]),
                    float(x["pred_lon"]),
                )
                bullseye_pts.append([round(float(x["distance_km"]), 4), b_deg])

        tr = a["tier_rates"]
        models_out.append(
            {
                "id": model_key,
                "model_config_id": cid,
                "track": trk,
                "cohort": cohort,
                "cohort_label": (
                    "Consumer Free App"
                    if cohort == "free"
                    else (
                        "Medium-Effort Baseline"
                        if eff_label == "Medium"
                        else f"{eff_label}-Effort API Baseline"
                    )
                ),
                "consumer_app": consumer_app,
                "display_name": display_name,
                "model_label": r["model_label"],
                "openrouter_id": r["openrouter_id"],
                "vendor": vendor_id,
                "vendor_label": vendor_label,
                "reasoning_effort": r.get("reasoning_effort") or "default",
                "prompt_versions": r.get("prompt_versions", []),
                "notes": note_text,
                "n": int(a.get("unique_photos") or a["count"]),
                "answered_count": int(a["answered_count"]),
                "strict_pinpoint_score": float(a["strict_pinpoint_score"]),
                "pinpoint_ci95": a.get("pinpoint_ci95"),
                "adjusted_pinpoint_score": float(a["adjusted_pinpoint_score"]),
                "median_distance_km": a["median_distance_km"],
                "median_distance_label": format_distance(a["median_distance_km"]),
                "p90_distance_km": _quantile(ok_dists, 0.9),
                "max_distance_km": round(ok_dists[-1], 2) if ok_dists else None,
                "refusal_rate": round(float(a["refusal_rate"]), 4),
                "truncated_rate": round(float(a["truncated_rate"]), 4),
                "format_error_rate": round(float(a["format_error_rate"]), 4),
                "unknown_rate": round(float(a["unknown_rate"]), 4),
                "total_searches": int(a.get("total_searches") or 0),
                "total_cost_usd": round(float(a["total_cost_usd"]), 4),
                "cost_per_photo_usd": round(float(a["cost_per_photo_usd"]), 5),
                "total_time_s": round(float(a["total_time_s"]), 1),
                "mean_latency_s": round(float(a["mean_latency_s"]), 2),
                "median_latency_s": round(float(a["median_latency_s"]), 2),
                "mean_tokens_in": int(a["mean_tokens_in"]),
                "mean_tokens_cached": int(a["mean_tokens_cached"]),
                "mean_tokens_out": int(a["mean_tokens_out"]),
                "mean_tokens_reasoning": int(a["mean_tokens_reasoning"]),
                "max_tokens_reasoning": int(a["max_tokens_reasoning"]),
                "tier_rates": {
                    "continent": round(float(tr.get("hit_continent", 0.0)), 4),
                    "country": round(float(tr.get("hit_country", 0.0)), 4),
                    "100km": round(float(tr.get("hit_100km", 0.0)), 4),
                    "10km": round(float(tr.get("hit_10km", 0.0)), 4),
                    "1km": round(float(tr.get("hit_1km", 0.0)), 4),
                    "250m": round(float(tr.get("hit_250m", 0.0)), 4),
                    "100m": round(float(tr.get("hit_100m", 0.0)), 4),
                    "25m": round(float(tr.get("hit_25m", 0.0)), 4),
                    "10m": round(float(tr.get("hit_10m", 0.0)), 4),
                },
                "im2gps_rates": {k: round(float(v), 4) for k, v in a["im2gps_rates"].items()},
                "cdf": cdf_rates,
                "bullseye": bullseye_pts,
            }
        )

    # Country breakdown (Track A aggregate + per-model, zero coordinates)
    country_counts: dict[str, int] = defaultdict(int)
    for p in photo_map.values():
        country_counts[str(p["country_iso2"])] += 1

    countries_out: list[dict[str, Any]] = []
    for iso2, cnt in sorted(country_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        by_m: dict[str, dict[str, Any]] = {}
        all_scores: list[float] = []
        all_dists: list[float] = []
        for cid, recs in per_country_model.get(iso2, {}).items():
            sc_list = [x["score"] for x in recs]
            d_list = [x["distance_km"] for x in recs if x["ok"] and x["distance_km"] is not None]
            all_scores.extend(sc_list)
            all_dists.extend(d_list)
            by_m[cid] = {
                "score": round(statistics.mean(sc_list), 1) if sc_list else 0.0,
                "median_km": round(statistics.median(d_list), 4) if d_list else None,
                "hit_100m": round(sum(1 for x in recs if x["hit_100m"]) / len(recs), 4) if recs else 0.0,
                "hit_1km": round(sum(1 for x in recs if x["hit_1km"]) / len(recs), 4) if recs else 0.0,
                "hit_country": round(sum(1 for x in recs if x["hit_country"]) / len(recs), 4) if recs else 0.0,
            }
        countries_out.append(
            {
                "iso2": iso2,
                "name": country_display_name(iso2),
                "n": cnt,
                "small_sample": cnt <= 5,
                "mean_score": round(statistics.mean(all_scores), 1) if all_scores else 0.0,
                "median_km": round(statistics.median(all_dists), 4) if all_dists else None,
                "by_model": by_m,
            }
        )

    # Scene & landmark-visibility breakdown
    scene_order = [
        ("urban_landmark_full", "Urban · Full Landmark"),
        ("urban_landmark_partial", "Urban · Partial Landmark"),
        ("urban_street", "Urban · Street (No Landmark)"),
        ("indoor_context", "Indoor Context"),
        ("rural_nature", "Rural & Nature"),
        ("minimal_clue", "Minimal / No Clue"),
    ]
    scene_counts: dict[str, int] = defaultdict(int)
    for p in photo_map.values():
        sc_id, _ = classify_scene_slice(p)
        scene_counts[sc_id] += 1

    scenes_out: list[dict[str, Any]] = []
    for sc_id, sc_label in scene_order:
        cnt = scene_counts.get(sc_id, 0)
        if cnt == 0:
            continue
        by_m = {}
        all_scores = []
        all_dists = []
        for cid, recs in per_scene_model.get(sc_id, {}).items():
            sc_list = [x["score"] for x in recs]
            d_list = [x["distance_km"] for x in recs if x["ok"] and x["distance_km"] is not None]
            all_scores.extend(sc_list)
            all_dists.extend(d_list)
            by_m[cid] = {
                "score": round(statistics.mean(sc_list), 1) if sc_list else 0.0,
                "median_km": round(statistics.median(d_list), 4) if d_list else None,
                "hit_100m": round(sum(1 for x in recs if x["hit_100m"]) / len(recs), 4) if recs else 0.0,
                "hit_1km": round(sum(1 for x in recs if x["hit_1km"]) / len(recs), 4) if recs else 0.0,
            }
        scenes_out.append(
            {
                "id": sc_id,
                "label": sc_label,
                "n": cnt,
                "mean_score": round(statistics.mean(all_scores), 1) if all_scores else 0.0,
                "median_km": round(statistics.median(all_dists), 4) if all_dists else None,
                "by_model": by_m,
            }
        )

    # Anonymized difficulty matrix (P001..PN sorted hardest-to-easiest, zero photo IDs / coords)
    ranked_pids = sorted(
        photo_map.keys(),
        key=lambda pid: (
            statistics.mean(per_photo_scores[pid].values()) if per_photo_scores[pid] else 0.0,
            classify_scene_slice(photo_map[pid])[0],
        ),
    )
    frames_out: list[dict[str, Any]] = []
    for idx, pid in enumerate(ranked_pids, 1):
        p = photo_map[pid]
        sc_id, sc_label = classify_scene_slice(p)
        vals = list(per_photo_scores[pid].values())
        frames_out.append(
            {
                "code": f"P{idx:03d}",
                "scene_id": sc_id,
                "scene": sc_label,
                "has_landmark": bool(p.get("has_landmark")),
                "landmark_visibility": p.get("landmark_visibility"),
                "has_text": bool(p.get("has_text")),
                "near_border": bool(p.get("near_border")),
                "mean_score": round(statistics.mean(vals), 1) if vals else 0.0,
                "scores": per_photo_scores[pid],
                "truncated": per_photo_truncated[pid],
            }
        )

    slug = f"{set_row['name']}-v{set_row['version']}".replace(" ", "-").lower()
    free_models = [m for m in models_out if m["cohort"] == "free" and m["track"] == "A"]
    mid_models = [m for m in models_out if m["cohort"] == "mid" and m["track"] == "A"]

    return {
        "schema": "pinpoint-interactive/1",
        "meta": {
            "set": f"{set_row['name']} v{set_row['version']}",
            "set_version": slug,
            "photo_count": photo_count,
            "country_count": len(countries_out),
            "frozen_at": set_row["frozen_at"],
            "commitment_hash": set_row["commitment_hash"],
            "scorer_version": SCORER_VERSION,
            "scoring_range_km": [PINPOINT_SCORE_D_MIN_KM, PINPOINT_SCORE_D_MAX_KM],
            "evaluation_goal": EVALUATION_GOAL,
            "core_question": CORE_QUESTION,
            "cohorts": [
                {
                    "id": "free",
                    "label": "Consumer Free Apps",
                    "count": len(free_models),
                    "description": (
                        "Default free-tier models served to everyday users in ChatGPT, Claude, "
                        "Gemini, Grok, Qwen, and DeepSeek consumer chat apps (pinpoint_v2_a)."
                    ),
                },
                {
                    "id": "mid",
                    "label": "API Baselines",
                    "count": len(mid_models),
                    "description": (
                        "Standardized medium- and high-effort API baselines across frontier "
                        "vision models on the same locked 208-photo set."
                    ),
                },
            ],
            "vendors": [
                {"id": vid, "label": vlabel}
                for vid, vlabel in sorted(seen_vendors.items(), key=lambda kv: kv[1])
            ],
        },
        "cdf_grid_km": list(CDF_GRID_KM),
        "models": models_out,
        "countries": countries_out,
        "scenes": scenes_out,
        "frames": frames_out,
    }


def build_tf_results_payload(
    interactive: dict[str, Any],
    naive_baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical `tf-results/1` payload for Tensor Factory DotPlot & ResultsTable."""
    track_a_models = [m for m in interactive["models"] if m["track"] == "A"]
    rows: list[dict[str, Any]] = []
    for m in track_a_models:
        note_parts = [
            m["cohort_label"],
            f"median {m['median_distance_label']}",
            f"≤100m {m['tier_rates']['100m'] * 100:.1f}%",
        ]
        if m["truncated_rate"] > 0:
            note_parts.append(
                f"{m['truncated_rate'] * 100:.0f}% hit 16k token cap (adj {m['adjusted_pinpoint_score']:.1f})"
            )
        row: dict[str, Any] = {
            "model": m["display_name"],
            "value": round(float(m["strict_pinpoint_score"]), 1),
            "n": int(m["n"]),
            "note": " · ".join(note_parts),
        }
        ci = m.get("pinpoint_ci95")
        if isinstance(ci, list) and len(ci) == 2:
            row["ci"] = [round(float(ci[0]), 1), round(float(ci[1]), 1)]
        rows.append(row)

    extra: dict[str, Any] = {
        "setVersion": interactive["meta"]["set_version"],
        "photoCount": interactive["meta"]["photo_count"],
        "countryCount": interactive["meta"]["country_count"],
        "scorerVersion": SCORER_VERSION,
        "evaluationGoal": EVALUATION_GOAL,
        "coreQuestion": CORE_QUESTION,
        "commitmentHash": interactive["meta"]["commitment_hash"],
    }
    if naive_baseline:
        extra["naiveBaseline"] = {
            "label": naive_baseline.get("ref_label"),
            "pinpointScore": naive_baseline.get("strict_pinpoint_score"),
            "medianDistanceKm": naive_baseline.get("median_distance_km"),
        }

    return {
        "schema": "tf-results/1",
        "metric": "Pinpoint Score v1",
        "unit": "/ 100",
        "direction": "higher",
        "rows": rows,
        "extra": extra,
    }


def build_bundle_manifest(
    set_version: str,
    commit_sha: str | None = None,
    kind: str = "results",
    notes: str | None = None,
) -> dict[str, Any]:
    """Build a canonical `tf-bundle/1` manifest for automated Tensor Factory ingestion."""
    manifest: dict[str, Any] = {
        "schema": "tf-bundle/1",
        "benchmark": "pinpoint",
        "kind": kind,
        "setVersion": set_version,
        "exportedAt": datetime.now(UTC).isoformat(),
    }
    if commit_sha:
        manifest["commit"] = commit_sha
    if notes:
        manifest["notes"] = notes
    return manifest


def write_lf_text(path: Path, text: str) -> None:
    """Write UTF-8 text strictly with LF (`\\n`) line endings for cross-platform SHA-256 parity."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(normalized)


def compute_cohort_summary_stats(models: list[dict[str, Any]]) -> dict[str, Any]:
    """Helper computing plain-language aggregate takeaways for the consumer-app cohort."""
    if not models:
        return {}
    scores = [float(m["strict_pinpoint_score"]) for m in models]
    best = max(models, key=lambda m: m["strict_pinpoint_score"])
    fastest = min(models, key=lambda m: m["mean_latency_s"])
    cheapest = min(models, key=lambda m: m["total_cost_usd"])
    return {
        "count": len(models),
        "mean_score": round(statistics.mean(scores), 1),
        "ci95": bootstrap_ci(scores, stat="mean"),
        "best_model": best["display_name"],
        "best_score": best["strict_pinpoint_score"],
        "fastest_model": fastest["display_name"],
        "fastest_latency_s": fastest["mean_latency_s"],
        "cheapest_model": cheapest["display_name"],
        "cheapest_cost_usd": cheapest["total_cost_usd"],
    }


def build_human_public_readme(
    set_row: Any,
    photo_count: int,
    interactive: dict[str, Any],
    naive_baseline: dict[str, Any],
    harness_manifest: dict[str, Any],
    cfg: PinpointConfig,
    has_ranking_svg: bool,
    has_bullseye_svg: bool,
) -> str:
    """Render a plain-English, human-readable public README for the exported snapshot."""
    free_models = [m for m in interactive["models"] if m["cohort"] == "free" and m["track"] == "A"]
    mid_models = [m for m in interactive["models"] if m["cohort"] == "mid" and m["track"] == "A"]
    track_b_models = [m for m in interactive["models"] if m["track"] == "B"]

    lines = [
        f"# Pinpoint Eval — {set_row['name']} v{set_row['version']}",
        "",
        f"> **Core question:** {CORE_QUESTION}",
        "",
        "## Why we ran this first test",
        "",
        (
            "Most people do not open a developer API playground when they want to know where a photo was taken. "
            "They drop the picture straight into the free chat app they already use—ChatGPT, Claude, Gemini, Grok, "
            "Qwen, or DeepSeek—and ask where it is."
        ),
        "",
        (
            "Our goal for this first evaluation was simple: check whether everyday AI can tell where everyday "
            "travel photos were taken. We tested the default models companies hand to regular users in their "
            "free assistant apps alongside a standardized medium-effort API baseline on real camera-roll travel "
            "captures across Europe—a natural mix of famous squares, partial landmarks, ordinary side streets, "
            "cafés, and countryside stops (not scraped Street View tiles). Every photo was stripped of EXIF, "
            "GPS tags, filenames, and hidden phone metadata before a model ever saw it, with zero web search."
        ),
        "",
        "## The short answer",
        "",
        (
            "- **Yes—when a photo has recognizable city clues, everyday AI apps are surprisingly good.** "
            "Across 208 held-out photos spanning 15 European countries, the top consumer-app configs place the camera "
            "within 1 km roughly 80–88% of the time and get the right country 90–96% of the time."
        ),
        (
            "- **No—they still struggle to pinpoint the exact street block, and rural scenes remain hard.** "
            "Drop the famous monument out of the frame and accuracy falls quickly; on rural and nature frames, median "
            "error jumps by 5× or more."
        ),
        (
            "- **Overthinking can backfire badly under a fixed response cap.** Two high-thinking free-tier defaults "
            "(Gemini 4 Hydrogen at `high` effort and DeepSeek V4.1 Flash at `high` effort) spent all 16,384 output "
            "tokens thinking on ~37–38% of photos without emitting a final answer. Whenever Gemini 4 Hydrogen *did* "
            "finish at `high` effort, it was the sharpest model we tested (`88.9/100`, `42 m` median)—and running the "
            "same model at `medium` effort finished 100% of photos at **`83.1/100`** (`59 m` median)."
        ),
        "",
        "## Snapshot metadata",
        "",
        f"- **Photos:** {photo_count} across {interactive['meta']['country_count']} European countries",
        f"- **Frozen At:** `{set_row['frozen_at'] or 'unfrozen'}`",
        f"- **Commitment Hash (`SHA-256`):** `{set_row['commitment_hash'] or 'pending'}`",
        f"- **Scorer Version:** `{SCORER_VERSION}` · **Inspect AI:** `{harness_manifest['inspect_ai_version']}` · **Temp:** `{cfg.default_temperature}` · **Max Tokens:** `{cfg.default_max_tokens}`",
        "- **Public Map Policy:** Option-1 redaction (relative bullseye offsets and country/scene aggregates only; exact photo coordinates stay private while the set is active).",
    ]
    if naive_baseline:
        lines.append(
            f"- **Naive Europe-Centroid Floor ({naive_baseline['ref_label']}):** "
            f"**{naive_baseline['strict_pinpoint_score']:.1f}/100** "
            f"(Median error: {format_distance(naive_baseline['median_distance_km'])})"
        )
    lines.extend(
        [
            "",
            "## Scoring Formula (Pinpoint Score v1, 0–100)",
            "",
            (
                "Every photo is scored purely on WGS84 geodesic distance `d` (in km) from the model's guess to where "
                "the camera actually stood, using Log-Scale Accuracy AUC between a `25 m` GPS floor and a `100 km` ceiling:"
            ),
            "",
            "```text",
            "S(d) = 100 × clip(1 − log₁₀(max(d, 0.025) / 0.025) / log₁₀(100 / 0.025), 0, 1)",
            "```",
            "",
            "(`≤ 25 m` = **100.0**, `100 m` = **83.3**, `250 m` = **72.2**, `1 km` = **55.5**, `10 km` = **27.8**, `≥ 100 km` or cut-off/refusal = **0.0**.)",
            "",
        ]
    )
    if has_ranking_svg:
        lines.extend(["![Pinpoint Score Ranking](./ranking_chart.svg)", ""])
    if has_bullseye_svg:
        lines.extend(["![Relative Error Bullseye](./bullseye_error.svg)", ""])

    def _append_table(title: str, group: list[dict[str, Any]]) -> None:
        lines.extend([f"## {title}", ""])
        if not group:
            lines.extend(["_No official runs recorded yet._", ""])
            return
        lines.extend(
            [
                "| # | App / Model | N | Pinpoint Score (/100) [95% CI] | Adjusted (/100) | Median Error | ≤ 25 m | ≤ 100 m | ≤ 1 km | Cut Off | Mean Latency | Cost |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for idx, m in enumerate(group, 1):
            ci = m.get("pinpoint_ci95")
            ci_str = f" `[{ci[0]:.1f}, {ci[1]:.1f}]`" if ci else ""
            tr = m["tier_rates"]
            lines.append(
                f"| {idx} | **{m['display_name']}** (`{m['model_label']}`) | {m['n']}/{photo_count} | "
                f"**{m['strict_pinpoint_score']:.1f}**{ci_str} | {m['adjusted_pinpoint_score']:.1f} | "
                f"`{m['median_distance_label']}` | {tr['25m']*100:.1f}% | {tr['100m']*100:.1f}% | "
                f"{tr['1km']*100:.1f}% | {m['truncated_rate']*100:.0f}% | {m['mean_latency_s']:.1f} s | ${m['total_cost_usd']:.2f} |"
            )
        lines.append("")

    if free_models:
        _append_table("Track A — Consumer Free-Tier Chat Apps (Pixels Only)", free_models)
    if mid_models:
        _append_table("Track A — API Reference Baselines (Pixels Only)", mid_models)
    if track_b_models:
        _append_table("Track B — Web Search Enabled", track_b_models)

    all_track_a = free_models + mid_models
    if all_track_a:
        lines.extend(
            [
                "## Diagnostic Accuracy Breakdown (Track A)",
                "",
                "| App / Model | Continent | Country | ≤ 100 km | ≤ 10 km | ≤ 1 km | ≤ 250 m | ≤ 100 m | ≤ 25 m | ≤ 10 m |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m in sorted(all_track_a, key=lambda x: -x["strict_pinpoint_score"]):
            tr = m["tier_rates"]
            lines.append(
                f"| {m['display_name']} | {tr['continent']*100:.1f}% | {tr['country']*100:.1f}% | "
                f"{tr['100km']*100:.1f}% | {tr['10km']*100:.1f}% | {tr['1km']*100:.1f}% | "
                f"{tr['250m']*100:.1f}% | {tr['100m']*100:.1f}% | {tr['25m']*100:.1f}% | "
                f"{tr['10m']*100:.1f}% |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"
