"""CLI entry point for Pinpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from pinpoint.config import get_config
from pinpoint.db import connect_db, init_db
from pinpoint.importer import backfill_runs_from_eval_logs
from pinpoint.ingest import verify_sanitized_image
from pinpoint.runner import (
    export_audit_bundle,
    export_public_release,
    export_summary_files,
    run_cohort_batch,
    verify_audit_commitment,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pinpoint", description="Pinpoint visual geolocation benchmark")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Initialize data directories and SQLite database")

    serve_p = sub.add_parser("serve", help="Start the local FastAPI web UI")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)

    sub.add_parser("verify-clean", help="Verify all sanitized images have zero metadata/MP4 trailers")
    sub.add_parser("export", help="Export private summary.json and results.csv to data/exports/")

    pub_p = sub.add_parser(
        "export-public",
        help="Export leak-free Option-1 results bundle (commitment, summary, bullseye) to results/",
    )
    pub_p.add_argument("--set-id", default=None, help="Optional image_set UUID (defaults to latest frozen set)")
    audit_p = sub.add_parser(
        "export-audit",
        help="Export confidential NDA auditor bundle (images, ground truth, salt, .eval logs)",
    )
    audit_p.add_argument("--set-id", default=None, help="Optional image_set UUID (defaults to latest frozen set)")
    audit_p.add_argument("--out", default=None, help="Optional output directory path")
    ver_p = sub.add_parser(
        "verify-commitment",
        help="Verify image SHA-256s and commitment_hash from an exported audit bundle",
    )
    ver_p.add_argument("audit_dir", help="Path to audit bundle directory containing audit_manifest.json")
    sub.add_parser("backfill-logs", help="Re-import existing .eval logs to update tokens, reasoning, latency, and cost")

    batch_p = sub.add_parser(
        "run-batch",
        help="Programmatically register and run a cohort manifest with automatic per-photo resume",
    )
    batch_p.add_argument("--manifest", required=True, help="Path to JSON cohort manifest")
    batch_p.add_argument("--set-id", default=None, help="Optional image_set UUID override")
    batch_p.add_argument(
        "--tracks",
        default=None,
        help="Comma-separated tracks override (e.g. A or A,B; defaults to manifest tracks)",
    )
    batch_p.add_argument(
        "--models",
        default=None,
        help="Comma-separated model_config_id subset to run from manifest",
    )
    batch_p.add_argument("--dry-run", action="store_true", help="Show coverage and cost plan without running")
    batch_p.add_argument(
        "--smoke",
        type=int,
        default=None,
        help="Run until each model reaches N photos (e.g. --smoke 1) to validate OpenRouter settings",
    )
    batch_p.add_argument("--max-retries", type=int, default=2, help="Max automatic resume retries per model/track")
    batch_p.add_argument(
        "--max-run-cost-usd",
        type=float,
        default=None,
        help="Override PINPOINT_MAX_RUN_COST_USD per subprocess run",
    )
    batch_p.add_argument(
        "--total-budget-usd",
        type=float,
        default=None,
        help="Stop starting new models if cumulative batch spend exceeds this USD amount",
    )
    batch_p.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of distinct models to run in parallel",
    )
    batch_p.add_argument(
        "--max-samples",
        type=int,
        default=1,
        help="Number of isolated photos to evaluate in parallel per model (default: 1)",
    )

    args = parser.parse_args(argv)
    cfg = get_config()
    conn = connect_db(cfg.db_path)
    init_db(conn)

    if args.command == "init":
        print(f"Initialized Pinpoint data directory at: {cfg.data_dir}")
        conn.close()
        return 0

    if args.command == "verify-clean":
        images = sorted(cfg.images_dir.glob("*.jpg"))
        for img in images:
            verify_sanitized_image(img)
        print(f"Verified {len(images)} sanitized image(s) clean.")
        conn.close()
        return 0

    if args.command == "export":
        jpath, cpath = export_summary_files(conn, cfg)
        print(f"Exported:\n  {jpath}\n  {cpath}")
        conn.close()
        return 0

    if args.command == "export-public":
        out_dir = export_public_release(conn, cfg, set_id=args.set_id)
        print(f"Exported safe public bundle to:\n  {out_dir}")
        conn.close()
        return 0

    if args.command == "export-audit":
        out_dir = export_audit_bundle(
            conn,
            cfg,
            set_id=args.set_id,
            out_dir=Path(args.out).resolve() if args.out else None,
        )
        print(f"Exported confidential audit bundle to:\n  {out_dir}")
        conn.close()
        return 0

    if args.command == "verify-commitment":
        conn.close()
        res = verify_audit_commitment(Path(args.audit_dir).resolve())
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "backfill-logs":
        n = backfill_runs_from_eval_logs(conn)
        print(f"Backfilled {n} run(s) from .eval logs.")
        conn.close()
        return 0

    if args.command == "run-batch":
        conn.close()
        manifest_path = Path(args.manifest).resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        tracks_list = [t.strip() for t in args.tracks.split(",") if t.strip()] if args.tracks else None
        model_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
        summary = run_cohort_batch(
            cfg=cfg,
            manifest=manifest,
            tracks=tracks_list,
            set_id=args.set_id,
            model_ids=model_list,
            dry_run=bool(args.dry_run),
            smoke_limit=args.smoke,
            max_retries=int(args.max_retries),
            max_run_cost_usd=args.max_run_cost_usd,
            total_budget_usd=args.total_budget_usd,
            concurrency=int(args.concurrency),
            max_samples=int(args.max_samples),
        )
        print("\n=== BATCH SUMMARY ===")
        for row in summary:
            eff = row["reasoning_effort"] or "default"
            print(
                f"Track {row['track']} | {row['model_config_id']:30s} | "
                f"{row['openrouter_id']} [{eff}] | "
                f"{row['done_before']}->{row['done_after']}/{row['total']} | "
                f"status={row['status']} | spent=${row['spent_usd']:.3f} (est=${row['est_usd']:.2f})"
            )
            if row.get("error"):
                print(f"    error: {row['error']}")
        any_failed = any(r["status"] not in ("done", "skip", "planned") for r in summary)
        return 1 if any_failed else 0

    if args.command == "serve":
        conn.close()
        uvicorn.run("pinpoint.web.app:create_app", factory=True, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
