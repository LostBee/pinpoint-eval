# Pinpoint Design Requirements

Goal: Test different Vision-Language AI models via OpenRouter API to measure how accurately they identify a photo's real-world location strictly from visual evidence (and optionally web search).

## Core Requirements
1. Any image fed to evaluation must be stripped of all metadata and renamed with an opaque UUID by the benchmark tool itself.
2. Location accuracy is scored via **Pinpoint Score `v1` (`0–100`)**—continuous Log-Scale Accuracy AUC over WGS84 geodesic distance between `25 m` and `100 km`—paired with Median error and diagnostic hit rates (`Continent`, `Country`, `≤ 100 km`, `≤ 10 km`, `≤ 1 km`, `≤ 250 m`, `≤ 100 m`, `≤ 25 m`, `≤ 10 m`).
3. Multiple existing models and reasoning-effort levels from the same AI company can be evaluated on an active photo set (each recorded as a distinct `model_config_id` without overwriting prior results); photo sets are retired and rotated (`v2`) before evaluating future model releases whose training cutoffs post-date the current set's evaluation.
4. Phase 1 focuses on curated European locations (`200+` photos across `> 10` countries).
5. Local-first SQLite + FastAPI Web UI for uploading/curating images, annotating ground truth, freezing sets, and reviewing runs.
6. Immutable historical run log separating first-recorded `Official` results from single-photo reruns and repeats (`Variance`).
7. Strictly sequential execution (`1` photo per API call/sample) in a background queue.
