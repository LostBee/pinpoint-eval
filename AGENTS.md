# Pinpoint Eval (`pinpoint-eval`) — Agent Guide (`AGENTS.md`)

This file is the **single source of truth** for AI agents working in `pinpoint-eval`.

## Strict Scope Boundary

- **You own:**
  1. The Pinpoint Python harness, Inspect AI tasks, FastAPI UI, SQLite schema, and tests (`ruff check src tests && pytest -v`).
  2. Authoring and updating Pinpoint's full `tensorfactory.net` publication bundle (`exports/tf-snapshot/` using `tf-bundle/2`):
     - `hub/index.md` — the `/benchmarks/pinpoint/` page (frontmatter including `dashboardIntro`/`dashboardCaption` + concise methodology summary; `tensor-factory` auto-appends the "Read full methodology →" link).
     - `methodology/` — full methodology essay (`index.mdx`, `data/`, `components/`, `figures/`).
     - `results/` — results report (`index.mdx`, `data/`, `components/BenchmarkDashboard.astro` + React dashboard charts auto-mounted on `/benchmarks/pinpoint/`, `figures/`).
     - `articles/<slug>/` — companion essays about results (e.g., `articles/can-everyday-ai-locate-photos/`).
- **You never touch `tensor-factory`:** Do **not** clone, edit, create entries in, or open PRs in `LostBee/tensor-factory`. Never assume `../tensor-factory` exists on this machine. Never set `number:` in `index.mdx`—`tensor-factory` preserves and allocates entry numbers automatically.
- **Canonical contract & authoring kit (one source of truth in `LostBee/tensor-factory`):**
  - Contract: `contracts/tf-snapshot-v1/CONTRACT.md`
  - Authoring kit (Lab Notebook CSS tokens, house MDX components, allowed npm packages, `url()` helper, `BenchmarkDashboard.astro` skeleton): `contracts/tf-snapshot-v1/AUTHORING_KIT.md`
  - *(From any PC, read it via `gh api -H "Accept: application/vnd.github.raw+json" repos/LostBee/tensor-factory/contents/contracts/tf-snapshot-v1/AUTHORING_KIT.md`.)*

## Vault & Safety Invariants (Non-Negotiable)

- **Never commit or export** `data/vault/`, raw original photos, active-set ground-truth coordinates, commitment salts, `.env`, or API keys (`OPENROUTER_API_KEY`, `TAVILY_API_KEY`).
- Always verify sanitized images with `pinpoint verify-clean` before running or exporting.
- Zero external network requests in MDX/Astro/React components (no CDN scripts, remote fonts, or `fetch('https://...')`). Always wrap internal site links with `url('/...')`.
- All exported text/code/JSON/SVG files must use **UTF-8 with LF (`\n`) line endings** (`< 1 MB` soft / `< 2 MB` hard limit per file) and contain zero personal names, emails, or API keys. Never include `provenance.json`.

## Publishing an Update to `tensorfactory.net`

Your job ends when a validated `tf-*` GitHub Release is published—`.github/workflows/notify-tensor-factory.yml` automatically validates the bundle against `tensor-factory`'s canonical `validate.mjs`, ingests it into `tensor-factory`, runs full Astro/TS/ESLint/Privacy/Budget checks, and opens a PR with a live preview at `https://preview.tensorfactory.net/pr-<n>/`.

1. Ensure `ruff check src tests` and `pytest -v` pass, and push your commits to GitHub.
2. Export the safe public data bundle (`pinpoint export-public [--set-id <uuid>]`) and place it in `exports/tf-snapshot/results/data/` (or build a full `tf-bundle/2` with any updated `hub/`, `methodology/`, `results/`, or `articles/<slug>/` folders).
3. Write `exports/tf-snapshot/bundle-manifest.json`:
   ```json
   {
     "schema": "tf-bundle/2",
     "benchmark": "pinpoint",
     "setVersion": "<set-version>",
     "commit": "<40-char git rev-parse HEAD>"
   }
   ```
   *(Flat `tf-bundle/1` data-only releases also remain supported for quick score-only refreshes.)*
4. Package and publish a GitHub Release with a `tf-` tag prefix:
   ```bash
   tar -czf exports/tf-snapshot.tar.gz -C exports/tf-snapshot .
   gh release create tf-v1.1 exports/tf-snapshot.tar.gz \
     --title "Tensor Factory bundle: Pinpoint Eval v1.1" \
     --notes "Leak-free Option-1 Pinpoint Eval tf-bundle/2 publication bundle."
   ```
5. Verify the **Notify Tensor Factory** GitHub Action passes. Stop there—review the preview link on the automatically opened `tensor-factory` PR and merge when ready.

## Routine Model Updates & Editorial Policy

- **Adding 1–N new models on an existing frozen set (e.g., `europe-v1`):**
  1. Add the cohort JSON (`cohorts/`) and pretty display name in `src/pinpoint/export_tf.py`, run `pinpoint verify-clean`, `ruff check src tests`, and `pytest -v`, and commit + push.
  2. Export (`pinpoint export-public`), archive `tf-snapshot.tar.gz`, and publish a **new** immutable `tf-results-v1.x` GitHub Release (never overwrite an existing `tf-*` tag).
  3. On the automatically opened `tensor-factory` PR, refresh any prose highlights or `run.models` / `run.date` metadata in `010-pinpoint-results/index.mdx` (and `hub/index.md` if needed), inspect the preview, and merge.
- **When to write a new article (`articles/<slug>/`):**
  - **Routine model addition:** **No new article.** Update the living results report (`010-pinpoint-results`) and benchmark hub (`/benchmarks/pinpoint/`) in place; keep earlier launch essays (like `011-can-everyday-ai-locate-photos`) frozen as dated snapshots.
  - **Write a new companion article only when:** there is a genuine new finding/failure mode (not just a new leaderboard row), a major multi-model wave, or a new dataset/track (`europe-v2`, Track B Web Search).

See [`docs/PUBLISHING_TENSORFACTORY.md`](docs/PUBLISHING_TENSORFACTORY.md) for detailed export notes.
