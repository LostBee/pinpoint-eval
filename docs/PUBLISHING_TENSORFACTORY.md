# Publishing Pinpoint Eval to `tensorfactory.net`

`pinpoint-eval` publishes updates to `tensorfactory.net` exclusively via **immutable GitHub Releases** (`tf-*` tags). No local sibling `tensor-factory` checkout is required—this works identically from any machine.

The canonical snapshot contract (`tf-snapshot/1` schema, size limits, LF-only rule, and anonymity/EXIF invariants) is owned by `LostBee/tensor-factory` (`contracts/tf-snapshot-v1/CONTRACT.md`).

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

## 4. What Happens Next

Work in `pinpoint-eval` stops here. Any editorial write-up, MDX components, or custom charts are authored inside `tensor-factory` on the automatically opened PR branch.
