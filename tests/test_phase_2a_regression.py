from fastapi.testclient import TestClient

from app.api import app
from tests.test_api_integration import VALID_PAYLOAD


CUSTOMERS = [
    (30, 5, 2),
    (60, 40, 2),
    (45, 12, 1),
]


def test_predictions_are_valid_and_match_batch_results():
    payloads = [
        dict(VALID_PAYLOAD, Age=age, Tenure=tenure, NumOfProducts=products)
        for age, tenure, products in CUSTOMERS
    ]
    with TestClient(app) as client:
        singles = [client.post("/predict", json=payload).json() for payload in payloads]
        batch = client.post("/predict-batch", json={"data": payloads}).json()["predictions"]
    for actual, batched in zip(singles, batch):
        assert actual["prediction"] in (0, 1)
        assert 0 <= actual["probability"] <= 1
        assert actual["confidence"] in ("high", "medium", "low")
        assert batched == actual


def test_all_public_routes_are_registered():
    routes = {(method, route.path) for route in app.routes for method in getattr(route, "methods", set())}
    assert {("GET", "/health"), ("GET", "/model-info"), ("POST", "/predict"), ("POST", "/predict-batch"), ("POST", "/monitor/report")} <= routes


def test_request_id_and_monitoring_contract():
    files = {"reference": ("reference.csv", b"x\n1\n2\n", "text/csv"), "current": ("current.csv", b"x\n1\n2\n", "text/csv")}
    with TestClient(app) as client:
        response = client.post("/monitor/report", files=files, data={"alpha": "0.05"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"]
    assert response.json()["drifted_features"] == []
