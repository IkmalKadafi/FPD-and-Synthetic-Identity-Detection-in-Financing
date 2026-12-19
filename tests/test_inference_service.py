from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.config import ARTIFACTS_DIR
from src.inference_service import app, runtime


@pytest.fixture(scope="module")
def client():
    if not (ARTIFACTS_DIR / "champion_model.onnx").exists():
        pytest.skip("Trained ONNX artifact not yet generated")
    runtime.load()
    with TestClient(app) as tc:
        yield tc


def test_health_reports_loaded(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["onnx_loaded"] is True
    assert body["shap_loaded"] is True


def test_ring_attack_scores_higher_than_prime_borrower(client: TestClient) -> None:
    prime = {
        "amt_income_total": 18_000_000,
        "amt_credit": 25_000_000,
        "amt_annuity": 1_300_000,
        "amt_goods_price": 25_000_000,
        "age_years": 38,
        "employment_years": 10.5,
        "id_publish_years": 8.0,
        "phone_change_days": 1400,
        "cnt_fam_members": 2,
        "ext_source_1": 0.78,
        "ext_source_2": 0.74,
        "ext_source_3": 0.72,
        "bureau_enquiries_recent": 0,
        "bureau_enquiries_longterm": 1,
        "region_rating_client": 1,
        "device_apps_24h": 1,
        "device_apps_7d": 1,
        "phone_apps_7d": 1,
        "address_apps_30d": 1,
        "hours_since_prev_device_app": 999,
        "device_income_ratio_to_avg": 1.0,
    }
    ring = {
        "amt_income_total": 4_500_000,
        "amt_credit": 42_000_000,
        "amt_annuity": 2_400_000,
        "amt_goods_price": 30_000_000,
        "age_years": 23,
        "employment_years": 0.3,
        "id_publish_years": 0.4,
        "phone_change_days": 8,
        "cnt_fam_members": 4,
        "ext_source_1": 0.14,
        "ext_source_2": 0.18,
        "ext_source_3": 0.16,
        "bureau_enquiries_recent": 6,
        "bureau_enquiries_longterm": 2,
        "region_rating_client": 3,
        "device_apps_24h": 5,
        "device_apps_7d": 7,
        "phone_apps_7d": 5,
        "address_apps_30d": 6,
        "hours_since_prev_device_app": 0.6,
        "device_income_ratio_to_avg": 2.4,
    }

    r_prime = client.post("/internal/score", json=prime)
    r_ring = client.post("/internal/score", json=ring)
    assert r_prime.status_code == 200
    assert r_ring.status_code == 200

    p_prime = r_prime.json()
    p_ring = r_ring.json()
    assert p_ring["risk_probability"] > p_prime["risk_probability"]
    assert 1 <= len(p_ring["top_reason_codes"]) <= 3
    assert all("code" in rc and "explanation" in rc for rc in p_ring["top_reason_codes"])
