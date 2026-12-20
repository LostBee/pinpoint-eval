# Publishing Pinpoint Eval to `tensorfactory.net`

`pinpoint-eval` publishes updates to `tensorfactory.net` exclusively via **immutable GitHub Releases** (`tf-*` tags). No local sibling `tensor-factory` checkout is required—this works identically from any machine.

The canonical snapshot contract (`tf-snapshot/1` & `tf-bundle/2`) and authoring kit (`AUTHORING_KIT.md` — Lab Notebook CSS tokens, house MDX components, allowed npm packages, and `BenchmarkDashboard.astro` template) are owned by `LostBee/tensor-factory` (`contracts/tf-snapshot-v1/`).

You may publish either a **full `tf-bundle/2` publication bundle** (`hub/index.md`, `methodology/`, `results/` including `components/BenchmarkDashboard.astro`, and `articles/<slug>/`) or a **flat `tf-bundle/1` data-only refresh**. Never set `number:` in `index.mdx`—`tensor-factory` preserves and allocates entry numbers automatically.

## 1. Preconditions

1. All target Track A / Track B runs for the active frozen set are complete and verified.
2. `pinpoint verify-clean`, `ruff check src tests`, and `pytest -v` pass.
3. Working tree is committed and pushed to GitHub (`git rev-parse HEAD` matches the pushed commit).
4. **Zero vault leakage:** Active-set ground-truth coordinates, commitment salts, original vault photos, and `.env` secrets are never included in public exports.

## 2. Export & Package Snapshot

```bash
# 1. Export leak-free Option-1 bundle (commitment.json, summary.json, ranking_chart.svg, bullseye_error.svg)
pinpoint export-public --set-id <set-uuid>

# 2. Ensure the exported folder includes:
#    - results.json (tf-results/1 normalized table for Pinpoint Score v1, direction: "higher")
#    - bundle-manifest.json (schema: "tf-bundle/1", benchmark: "pinpoint", kind: "results", setVersion, commit)
#    - LF-only UTF-8 text files, each < 1 MB (hard limit 2 MB), zero emails/API keys/EXIF

# 3. Archive the snapshot directory
tar -czf tf-snapshot.tar.gz -C <exported-dir> .
```

## 3. Publish GitHub Release (Triggers Automated Ingest)

```bash
gh release create tf-results-v1.0 tf-snapshot.tar.gz \
  --title "Tensor Factory snapshot: Pinpoint results v1.0" \
  --notes "Frozen Option-1 Pinpoint Eval snapshot for set <set-version>."
```

Publishing a `tf-*` release automatically triggers `.github/workflows/notify-tensor-factory.yml`, which:
1. Validates `tf-snapshot.tar.gz` against `tensor-factory`'s canonical `validate.mjs`.
2. Dispatches `benchmark-snapshot` to `LostBee/tensor-factory`.
3. `tensor-factory` opens a PR (scaffolding a `draft: true` entry on first run, or refreshing `data/` on subsequent runs) with a live preview at `https://preview.tensorfactory.net/pr-<n>/`.

## 4. What Happens Next & Editorial Policy

Work in `pinpoint-eval` stops once the `tf-*` release triggers the automated PR on `LostBee/tensor-factory`.

- **Routine model additions (same frozen set):** Publish a new `tf-results-v1.x` tag (never reuse an existing tag). This refreshes `/benchmarks/pinpoint/` and `010-pinpoint-results` data in place. On the opened `tensor-factory` PR, update any prose highlights / `run.date` / `run.models` and merge—**do not create a new article** for routine single-model runs, and leave prior dated essays (`011-can-everyday-ai-locate-photos`) frozen.
- **When to write a new article (`articles/<slug>/`):** Only for a genuinely surprising shift/failure mode, a major multi-model wave, or a new dataset/track (`europe-v2`, Track B Web Search).
