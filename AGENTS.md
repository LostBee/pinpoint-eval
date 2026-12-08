# Pinpoint Eval (`pinpoint-eval`) — Agent Guide (`AGENTS.md`)

This file is the **single source of truth** for AI agents working in `pinpoint-eval`.

## Strict Scope Boundary

- **You own:** The Pinpoint Python harness, Inspect AI tasks, FastAPI UI, SQLite schema, tests (`ruff check src tests && pytest -v`), and exporting leak-free public snapshot bundles.
- **You never touch `tensor-factory`:** Do **not** clone, edit, create entries in, or open PRs in `LostBee/tensor-factory`. Never assume `../tensor-factory` exists on this machine.
- **Canonical snapshot contract:** Schema, size limits (`< 1 MB` soft / `< 2 MB` hard), LF-only rule, and anonymity/EXIF rules are owned by `LostBee/tensor-factory` (`contracts/tf-snapshot-v1/CONTRACT.md`).

## Vault & Safety Invariants (Non-Negotiable)

- **Never commit or export** `data/vault/`, raw original photos, active-set ground-truth coordinates, commitment salts, `.env`, or API keys (`OPENROUTER_API_KEY`, `TAVILY_API_KEY`).
- Always verify sanitized images with `pinpoint verify-clean` before running or exporting.
- Exported text/JSON/SVG files must use **UTF-8 with LF (`\n`) line endings** and contain zero personal names, emails, or API keys.

## Publishing an Update to `tensorfactory.net`

Your job ends when a validated `tf-*` GitHub Release is published—`.github/workflows/notify-tensor-factory.yml` automatically validates the bundle against the canonical `tensor-factory` contract and dispatches an automated PR + preview on `tensor-factory`.

1. Ensure `ruff check src tests` and `pytest -v` pass, and push your commits to GitHub.
2. Export the safe public bundle for the target set:
   ```bash
   pinpoint export-public [--set-id <uuid>]
   ```
   *(Ensure `results.json` conforms to `tf-results/1` if publishing headline scores, alongside `commitment.json`, `summary.json`, and safe SVGs, with LF-only line endings.)*
3. Write `bundle-manifest.json` inside the exported snapshot directory:
   ```json
   {
     "schema": "tf-bundle/1",
     "benchmark": "pinpoint",
     "kind": "results",
     "setVersion": "<set-version>",
     "commit": "<40-char git rev-parse HEAD>"
   }
   ```
   *(Use `"kind": "methodology"` for methodology-only updates.)*
4. Package the exported directory into `tf-snapshot.tar.gz`:
   ```bash
   tar -czf tf-snapshot.tar.gz -C <exported-dir> .
   ```
5. Publish a GitHub Release with a `tf-` tag prefix (`tf-results-<ver>` or `tf-methodology-<ver>`):
   ```bash
   gh release create tf-results-v1.0 tf-snapshot.tar.gz \
     --title "Tensor Factory snapshot: Pinpoint results v1.0" \
     --notes "Leak-free Option-1 Pinpoint Eval snapshot."
   ```
6. Verify the **Notify Tensor Factory** GitHub Action passes. Stop there—any prose or chart authoring happens inside `tensor-factory` on the automatically opened PR.

See [`docs/PUBLISHING_TENSORFACTORY.md`](docs/PUBLISHING_TENSORFACTORY.md) for detailed export notes.
