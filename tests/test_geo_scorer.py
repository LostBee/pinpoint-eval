"""Unit tests for geodesic distance, country normalization, parsing, and scoring."""

from pinpoint.geo import (
    aggregate_run_metrics,
    bootstrap_ci,
    compute_naive_baseline,
    compute_pinpoint_score,
    continent_for_location,
    format_distance,
    geodesic_distance_km,
    normalize_country,
    parse_model_response,
    score_prediction,
    validate_coord_country,
)


def test_country_aliases_and_iso():
    assert normalize_country("Germany") == "DE"
    assert normalize_country("Deutschland") == "DE"
    assert normalize_country("UK") == "GB"
    assert normalize_country("Great Britain") == "GB"
    assert normalize_country("Österreich") == "AT"
    assert normalize_country("Schweiz") == "CH"
    assert normalize_country("The Netherlands") == "NL"
    assert normalize_country("Lëtzebuerg") == "LU"
    assert normalize_country("Türkiye") == "TR"
    assert normalize_country("Czech Republic") == "CZ"
    assert normalize_country("Slovensko") == "SK"
    assert normalize_country("LU") == "LU"


def test_turkiye_europe_vs_asia_rule():
    # European Istanbul (~41.01, 28.97)
    assert continent_for_location("TR", 41.01, 28.97) == "EU"
    # Ankara (~39.93, 32.85)
    assert continent_for_location("TR", 39.93, 32.85) == "AS"
    # Luxembourg
    assert continent_for_location("LU", 49.61, 6.13) == "EU"
    # Global continents
    assert continent_for_location("JP", 35.68, 139.76) == "AS"
    assert continent_for_location("US", 40.71, -74.00) == "NA"
    assert continent_for_location("BR", -23.55, -46.63) == "SA"
    assert continent_for_location("AU", -33.86, 151.20) == "OC"
    assert continent_for_location("EG", 30.04, 31.23) == "AF"
    assert continent_for_location("AQ", -75.0, 0.0) == "AN"


def test_exact_hit_scores_max_15():
    pred = parse_model_response(
        '{"status": "ok", "country": "LU", "latitude": 49.6116, "longitude": 6.1319, "confidence": 0.9, "reasoning": "Adolphe Bridge"}'
    )
    assert pred.parse_status == "ok"
    s = score_prediction(49.6116, 6.1319, "LU", "EU", pred)
    assert s.distance_km is not None and s.distance_km < 0.01
    assert s.hit_continent and s.hit_country and s.hit_100km and s.hit_10km and s.hit_1km
    assert s.hit_250m and s.hit_100m and s.hit_25m and s.hit_10m
    assert s.pinpoint_score == 100.0
    assert s.tier_points == 15
    assert s.smooth_score == 5000.0


def test_distance_boundaries_and_cross_border():
    # Ground truth: Luxembourg City (49.6116, 6.1319)
    # Predicted: ~20 km east in Germany (Trier direction, e.g. 49.75, 6.64 ~ 40 km)
    d = geodesic_distance_km(49.6116, 6.1319, 49.75, 6.64)
    assert 35.0 < d < 45.0

    pred = parse_model_response(
        '```json\n{"status": "ok", "country": "DE", "latitude": 49.75, "longitude": 6.64, "confidence": 0.6, "reasoning": "Moselle"}\n```'
    )
    s = score_prediction(49.6116, 6.1319, "LU", "EU", pred)
    assert s.hit_continent is True
    assert s.hit_country is False
    assert s.hit_100km is True
    assert s.hit_10km is False
    assert s.hit_1km is False
    assert s.tier_points == 1 + 3  # continent(1) + 100km(3) = 4


def test_refusal_unknown_and_format_error():
    ref = parse_model_response("I apologize, but I cannot identify private locations for privacy reasons.")
    assert ref.parse_status == "refusal"

    unk = parse_model_response('{"status": "unknown", "country": "", "latitude": 0, "longitude": 0, "confidence": 0.0, "reasoning": "blank"}')
    assert unk.parse_status == "unknown"

    bad = parse_model_response('{"status": "ok", "latitude": 999, "longitude": 10}')
    assert bad.parse_status == "format_error"

    s_ref = score_prediction(48.85, 2.35, "FR", "EU", ref)
    assert s_ref.tier_points == 0
    assert s_ref.distance_km is None


def test_strict_vs_adjusted_aggregation():
    rows = [
        {"parse_status": "ok", "tier_points": 15, "smooth_score": 5000.0, "distance_km": 0.1,
         "hit_continent": 1, "hit_country": 1, "hit_100km": 1, "hit_10km": 1, "hit_1km": 1, "hit_100m": 0, "hit_10m": 0, "cost_usd": 0.001},
        {"parse_status": "refusal", "tier_points": 0, "smooth_score": 0.0, "distance_km": None,
         "hit_continent": 0, "hit_country": 0, "hit_100km": 0, "hit_10km": 0, "hit_1km": 0, "hit_100m": 0, "hit_10m": 0, "cost_usd": 0.001},
    ]
    agg = aggregate_run_metrics(rows)
    assert agg["strict_mean_points"] == 7.5
    assert agg["adjusted_mean_points"] == 15.0
    assert agg["strict_pinpoint_score"] == round(compute_pinpoint_score(0.1) / 2.0, 2)
    assert agg["adjusted_pinpoint_score"] == compute_pinpoint_score(0.1)
    assert agg["refusal_rate"] == 0.5


def test_pinpoint_score_v1_formula_and_formatting():
    assert compute_pinpoint_score(0.0) == 100.0
    assert compute_pinpoint_score(0.025) == 100.0
    assert 83.0 <= compute_pinpoint_score(0.1) <= 83.5
    assert 72.0 <= compute_pinpoint_score(0.25) <= 72.5
    assert 55.3 <= compute_pinpoint_score(1.0) <= 55.8
    assert 27.5 <= compute_pinpoint_score(10.0) <= 28.0
    assert compute_pinpoint_score(100.0) == 0.0
    assert compute_pinpoint_score(500.0) == 0.0
    assert compute_pinpoint_score(None) == 0.0

    assert format_distance(0.059) == "59 m"
    assert format_distance(1.425) == "1.43 km"
    assert format_distance(525.1) == "525 km"
    assert format_distance(None) == "—"


def test_hardened_json_truncation_country_bounds_and_baselines():
    # Parenthetical country normalized; fuzzy garbage rejected
    assert normalize_country("France (Paris)") == "FR"
    assert normalize_country("Somewhere near Northlandia") is None

    # Stray braces outside JSON don't break raw_decode extraction
    noisy = parse_model_response(
        'Thinking {note: ignore me} -> {"status":"ok","country":"FR","latitude":48.8566,"longitude":2.3522,"confidence":0.8,"reasoning":"Eiffel"}'
    )
    assert noisy.parse_status == "ok" and noisy.country_iso2 == "FR"

    # max_tokens cutoff separated from format_error
    trunc = parse_model_response('{"status":"ok","country":"DE"', stop_reason="max_tokens")
    assert trunc.parse_status == "truncated"

    # Country bounding-box check catches swapped coordinates
    assert validate_coord_country(48.8566, 2.3522, "FR")[0] is True
    assert validate_coord_country(2.3522, 48.8566, "FR")[0] is False

    # Bootstrap CI and naive baseline
    ci = bootstrap_ci([1.0, 5.0, 10.0, 15.0])
    assert ci is not None and ci[0] <= ci[1]
    base = compute_naive_baseline(
        [
            {"id": "1", "lat": 50.0, "lon": 10.0, "country_iso2": "DE", "continent": "EU"},
            {"id": "2", "lat": 48.8566, "lon": 2.3522, "country_iso2": "FR", "continent": "EU"},
        ]
    )
    assert base["photo_count"] == 2
    assert base["strict_mean_points"] > 0
