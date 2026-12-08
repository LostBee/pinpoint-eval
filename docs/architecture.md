# Pinpoint Architecture & Methodology

Technical overview of the implemented `pinpoint-eval` benchmark harness.

## 1. System Architecture

```mermaid
flowchart LR
  INBOX["data/inbox/ (raw Pixel / camera JPEGs)"] --> ING["Ingest & Sanitize (Pillow + Web UI)"]
  ING --> VAULT["data/vault/ (private originals, never sent)"]
  ING --> IMG["data/images/<uuid>.jpg (baseline sRGB JPEG, <=1536 px)"]
  ING --> DB[("SQLite: data/pinpoint.sqlite")]
  DB --> SETS["Image Sets (frozen + SHA-256 commitment)"]
  SETS --> WORKER["SequentialJobWorker (1 job, 1 photo at a time)"]
  WORKER --> INSPECT["Inspect AI (Track A pixels / Track B Tavily web_search)"]
  INSPECT --> OR["OpenRouter Unified API (reasoning.effort)"]
  INSPECT --> LOGS["data/logs/*.eval (immutable logs)"]
  LOGS --> IMP["Importer (Official vs Variance)"] --> DB
  DB --> EXP["Private Exports (data/exports/) & Safe Public Release (results/)"]
```

## 2. Metadata & Contamination Controls

1. **Pixel-Only Re-encoding (`src/pinpoint/ingest.py`):**
   - Original photos move into `data/vault/` and are renamed on evaluation to opaque UUIDs (`<uuid>.jpg`).
   - Images sent to VLMs are orientation-baked, converted to sRGB RGB, scaled to `<= 1536 px` long edge, and re-encoded as clean baseline JPEGs (`quality=85`), removing EXIF/GPS tags, XMP blocks, ICC profiles, Ultra HDR gain maps, and Motion Photo MP4 trailers.
   - `pinpoint verify-clean` asserts empty `Image.info` / `getexif()` and absence of `ftyp` / `MotionPhoto` byte signatures.
2. **Pre-Run Commitments (`src/pinpoint/sets.py`):**
   - Freezing a set computes `SHA-256(salt | JSON({id, sha256_sanitized, lat, lon, country_iso2, continent}))`.
   - `results/<set>/commitment.json` publishes the commitment hash before evaluation while keeping `commitment_salt` private.
3. **Set Retirement & Rotation Guard (`src/pinpoint/sets.py`):**
   - While an image set is active (`expires_at IS NULL`), any number of existing models and `reasoning.effort` configurations (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) from the same vendor can be evaluated side-by-side without blocking.
   - Each model configuration (`model_config_id`) is locked against in-place edits once it has recorded runs, ensuring new runs never overwrite or relabel earlier results from the same vendor.
   - When future model generations are released (whose training data could post-date API evaluation of the active set), marking the set **Retired** (`expires_at` set via `/sets/retire`) blocks new model configurations until a refreshed set (`v2`) is created.
4. **Active-Set Public Redaction (`Option 1`, `src/pinpoint/charts.py` & `src/pinpoint/runner.py`):**
   - Public exports write only aggregate `summary.json`, `ranking_chart.svg`, `commitment.json`, `README.md`, and an origin-centered `bullseye_error.svg` (`0 km` center, km offset + bearing only—no absolute coordinates, countries, or photo IDs).

## 3. Sequential Execution & Scoring (`src/pinpoint/runner.py`, `src/pinpoint/geo.py`, `src/pinpoint/importer.py`)

- **Isolation:** `SequentialJobWorker` executes each queued job in an isolated subprocess (`python -m pinpoint.runner <job_id> <data_dir>`) with `max_samples=1` and `max_connections=1`.
- **Scoring (`Pinpoint Score v1`, `0–100`):** WGS84 geodesic distance $d$ (km, via `geographiclib`) from predicted coordinates to the camera location feeds a continuous Log-Scale Accuracy AUC score between a `25 m` (`0.025 km`) GPS floor and a `100 km` ceiling:
  $$S(d) = 100 \cdot \operatorname{clip}\!\left(1 - \frac{\log_{10}(\max(d,\, 0.025) / 0.025)}{\log_{10}(100 / 0.025)},\; 0,\; 1\right)$$
  (`≤ 25 m` = `100`, `100 m` = `83.3`, `250 m` = `72.2`, `1 km` = `55.5`, `10 km` = `27.8`, `≥ 100 km` or refusal/error = `0`). Reported alongside bootstrap 95% CIs, Median error, Adjusted (non-refusal) score, Refusal/Truncation/API-error rates, diagnostic hit rates (`Continent`, `Country`, `≤ 100 km`, `≤ 10 km`, `≤ 1 km`, `≤ 250 m`, `≤ 100 m`, `≤ 25 m`, `≤ 10 m`), and IM2GPS thresholds (`25/200/750/2500 km`).
- **Official vs Variance:** First valid recorded result (`epoch == 1`) per `(set_id, track, model_config_id, photo_id)` is `is_official = 1`; manual single-photo reruns and repeats are recorded as `is_official = 0` (`Variance`).
