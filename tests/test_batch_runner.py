"""Unit tests for programmatic cohort batch runner and per-photo resume."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from PIL import Image

from pinpoint.config import PinpointConfig
from pinpoint.db import connect_db, init_db, utc_now
from pinpoint.ingest import ingest_photo
from pinpoint.runner import execute_single_job, run_cohort_batch, upsert_model_config
from pinpoint.sets import add_photos_to_set, create_image_set, freeze_set


def _setup_mini_env(tmp_path: Path, n_photos: int = 3) -> tuple[PinpointConfig, str, list[str]]:
    cfg = PinpointConfig(repo_root=tmp_path / "repo", data_dir=tmp_path / "data", max_run_cost_usd=None)
    cfg.ensure_dirs()
    conn = connect_db(cfg.db_path)
    init_db(conn)
    photo_ids: list[str] = []
    for i in range(n_photos):
        p = cfg.inbox_dir / f"PXL_{i}.jpg"
        Image.new("RGB", (320, 240), color=(10 + i * 30, 40, 80)).save(p, format="JPEG")
        pid = ingest_photo(conn, cfg, p, lat=49.6 + i * 0.01, lon=6.1 + i * 0.01, country_input="LU")
        photo_ids.append(pid)
    set_id = create_image_set(conn, name="europe", version=1)
    add_photos_to_set(conn, set_id, photo_ids)
    freeze_set(conn, set_id)
    conn.close()
    return cfg, set_id, photo_ids


def _record_fake_results(
    cfg: PinpointConfig,
    set_id: str,
    track: str,
    model_config_id: str,
    photo_ids: list[str],
    cost_per_photo: float = 0.01,
) -> None:
    conn = connect_db(cfg.db_path)
    try:
        run_id = str(uuid.uuid4())
        now = utc_now()
        conn.execute(
            """
            INSERT INTO runs (id, set_id, track, model_config_id, prompt_version_id, status, cost_usd, started_at, finished_at)
            VALUES (?, ?, ?, ?, 'pinpoint_v2_a', 'completed', ?, ?, ?)
            """,
            (run_id, set_id, track, model_config_id, cost_per_photo * len(photo_ids), now, now),
        )
        for pid in photo_ids:
            conn.execute(
                """
                INSERT INTO results (
                    id, run_id, photo_id, epoch, attempt, is_official, parse_status,
                    pred_lat, pred_lon, pred_country_iso2, distance_km, cost_usd, pinpoint_score
                ) VALUES (?, ?, ?, 1, 1, 1, 'ok', 49.6, 6.1, 'LU', 0.01, ?, 100.0)
                """,
                (str(uuid.uuid4()), run_id, pid, cost_per_photo),
            )
        conn.commit()
    finally:
        conn.close()


def test_upsert_model_config_idempotent_and_guards_conflicts(tmp_path: Path):
    cfg, _, _ = _setup_mini_env(tmp_path, n_photos=1)
    conn = connect_db(cfg.db_path)
    try:
        spec = {
            "id": "openai-gpt6-luna-auto",
            "vendor": "openai",
            "family": "gpt-6-luna",
            "tier": "free",
            "openrouter_id": "openai/gpt-6-luna",
            "reasoning_effort": "none",
            "est_usd_per_1m_in": 0.1,
            "est_usd_per_1m_out": 0.5,
        }
        assert upsert_model_config(conn, spec) == "openai-gpt6-luna-auto"
        assert upsert_model_config(conn, spec) == "openai-gpt6-luna-auto"

        bad = dict(spec, reasoning_effort="high")
        with pytest.raises(ValueError, match="already exists"):
            upsert_model_config(conn, bad)
    finally:
        conn.close()


def test_run_cohort_batch_dry_run_smoke_partial_resume_and_skip(tmp_path: Path):
    cfg, _set_id, photo_ids = _setup_mini_env(tmp_path, n_photos=3)
    manifest = {
        "set_name": "europe",
        "set_version": 1,
        "tracks": ["A", "B"],
        "models": [
            {
                "id": "openai-gpt6-luna-auto",
                "vendor": "openai",
                "family": "gpt-6-luna",
                "tier": "free",
                "openrouter_id": "openrouter/openai/gpt-6-luna",
                "reasoning_effort": "none",
                "est_usd_per_1m_in": 0.1,
                "est_usd_per_1m_out": 0.5,
            }
        ],
    }

    # 1. Dry run touches zero jobs and registers zero models
    dry = run_cohort_batch(cfg, manifest, dry_run=True)
    assert len(dry) == 2
    assert all(r["status"] == "planned" and r["to_run"] == 3 for r in dry)
    conn = connect_db(cfg.db_path)
    assert conn.execute("SELECT COUNT(*) AS c FROM jobs").fetchone()["c"] == 0
    conn.close()

    # 2. Smoke run (1 photo per track)
    calls: list[tuple[str, str, int | None]] = []

    def fake_runner(c: PinpointConfig, job_id: str, total: int, max_cost: float | None):
        cn = connect_db(c.db_path)
        job = cn.execute("SELECT payload_json FROM jobs WHERE id = ?", (job_id,)).fetchone()
        payload = json.loads(job["payload_json"])
        done = {
            r["photo_id"]
            for r in cn.execute(
                """
                SELECT DISTINCT res.photo_id FROM results res
                JOIN runs r ON r.id = res.run_id
                WHERE r.set_id = ? AND r.track = ? AND r.model_config_id = ?
                  AND res.is_official = 1 AND res.parse_status != 'api_error'
                """,
                (payload["set_id"], payload["track"], payload["model_config_id"]),
            ).fetchall()
        }
        cn.close()
        remaining = [pid for pid in photo_ids if pid not in done]
        lim = payload.get("limit")
        batch = remaining[:lim] if lim else remaining
        calls.append((payload["track"], payload["model_config_id"], len(batch)))
        _record_fake_results(c, payload["set_id"], payload["track"], payload["model_config_id"], batch)
        return 0, ""

    smoke = run_cohort_batch(cfg, manifest, smoke_limit=1, runner_fn=fake_runner)
    assert all(r["status"] == "done" and r["done_after"] == 1 for r in smoke)
    assert calls == [("A", "openai-gpt6-luna-auto", 1), ("B", "openai-gpt6-luna-auto", 1)]

    # 3. Full run resumes ONLY the remaining 2 photos per track
    calls.clear()
    full = run_cohort_batch(cfg, manifest, runner_fn=fake_runner)
    assert all(r["status"] == "done" and r["done_before"] == 1 and r["done_after"] == 3 for r in full)
    assert calls == [("A", "openai-gpt6-luna-auto", 2), ("B", "openai-gpt6-luna-auto", 2)]

    # 4. Re-running skips completely with zero runner calls
    calls.clear()
    again = run_cohort_batch(cfg, manifest, runner_fn=fake_runner)
    assert all(r["status"] == "skip" and r["done_before"] == 3 and r["done_after"] == 3 for r in again)
    assert calls == []


def test_execute_single_job_respects_limit_and_resume_complete(tmp_path: Path, monkeypatch):
    cfg, set_id, photo_ids = _setup_mini_env(tmp_path, n_photos=3)
    conn = connect_db(cfg.db_path)
    upsert_model_config(
        conn,
        {
            "id": "test-model",
            "vendor": "openai",
            "family": "gpt",
            "tier": "free",
            "openrouter_id": "openrouter/openai/gpt-6-luna",
            "reasoning_effort": "none",
        },
    )
    # Mark photo 0 done; run with limit=1 should select ONLY photo 1
    _record_fake_results(cfg, set_id, "A", "test-model", [photo_ids[0]])
    from pinpoint.runner import enqueue_run_job

    jid = enqueue_run_job(conn, set_id=set_id, track="A", model_config_id="test-model", resume=True, limit=1)
    conn.close()

    captured: dict = {}

    def fake_eval(task, **kwargs):
        captured.update(kwargs)

        class _Log:
            location = str(tmp_path / "fake.eval")
            status = "success"

        return [_Log()]

    monkeypatch.setattr("pinpoint.runner.inspect_eval", fake_eval)
    monkeypatch.setattr("pinpoint.runner.import_eval_log", lambda **kwargs: 1)

    execute_single_job(cfg, jid)
    assert captured["sample_id"] == [photo_ids[1]]
    assert captured["reasoning_effort"] == "none"
    assert captured["max_samples"] == 1
    assert captured["max_connections"] == 1

    # Verify max_samples propagates to inspect_eval max_samples & max_connections
    conn = connect_db(cfg.db_path)
    jid_par = enqueue_run_job(
        conn, set_id=set_id, track="A", model_config_id="test-model", resume=True, limit=2, max_samples=20
    )
    conn.close()
    captured.clear()
    execute_single_job(cfg, jid_par)
    assert captured["max_samples"] == 20
    assert captured["max_connections"] == 20

    # Mark all 3 done; resume=True should return 'resumed-complete' without calling inspect_eval
    _record_fake_results(cfg, set_id, "A", "test-model", photo_ids[1:])
    conn = connect_db(cfg.db_path)
    jid2 = enqueue_run_job(conn, set_id=set_id, track="A", model_config_id="test-model", resume=True)
    conn.close()
    captured.clear()
    res = execute_single_job(cfg, jid2)
    assert res == "resumed-complete"
    assert captured == {}
