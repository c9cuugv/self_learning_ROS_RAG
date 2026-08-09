"""Tests for the authenticated ``/api/predict`` inference endpoint.

Task 11.3. Validates: Requirements 8.3 (valid prediction shape),
8.4 (401 on missing/invalid key, not logged), 7.4 (422 on ungroundable),
8.5/8.6 (best-effort Supabase logging; a logging failure still returns 200).

Everything runs offline: no real Supabase or network access (the persistence
sink is a mock), and the grounded model is a tiny classifier trained from a few
hand-built Branch A ``ScenePose`` samples and saved to a temp directory.

``api/__init__.py`` pulls in FastAPI (installed for this slice) and its import
chain touches ``api/config.py`` (which requires Supabase creds) — so we set
dummy-but-valid env vars BEFORE importing the app, and skip the whole module if
FastAPI is unavailable.
"""

import os
from unittest.mock import MagicMock

import pytest

# Configure environment before importing the api package (import-time creds +
# API key capture in api/__init__.py and api/config.py).
os.environ.setdefault("API_KEY", "test-api-key-123")
os.environ.setdefault("SUPABASE_URL", "https://test-project.supabase.co")
os.environ.setdefault("SUPABASE_ANON_KEY", "a" * 40)

# Skip the whole module cleanly if FastAPI could not be installed.
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from api import app  # noqa: E402
from api import inference as inference_module  # noqa: E402
from api.inference import InferenceService, ModelUnavailableError  # noqa: E402
from data.processor import GroundingPayload, ScenePose, SpatialSample  # noqa: E402
from grounding.feature_extractor import GroundedFeatureExtractor  # noqa: E402
from models.grounded_model import GroundedSpatialModel  # noqa: E402

API_KEY = os.environ["API_KEY"]
HEADERS = {"X-API-Key": API_KEY}


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
def _make_sample(sid: str, target_x: float, forward_z: float = 0.0) -> SpatialSample:
    """Hand-build a valid Branch A sample.

    Observer at the origin facing +z with up=+y, so the observer's right axis is
    +x. Therefore target_x > 0 -> "right", target_x < 0 -> "left".
    """
    answer = "right" if target_x > 0 else "left"
    pose = ScenePose(
        observer_pos=(0.0, 0.0, 0.0),
        facing_dir=(0.0, 0.0, 1.0),
        up_dir=(0.0, 1.0, 0.0),
        target_pos=(target_x, 0.0, 1.0 + forward_z),
    )
    return SpatialSample(
        id=sid,
        question="If I am standing by the sofa and facing the tv, is the lamp to the left or the right of the tv?",
        answer=answer,
        observer_object="sofa",
        facing_object="tv",
        target_object="lamp",
        question_type="obj_rel_direction_easy",
        scene_id="scene_test",
        grounding=GroundingPayload(branch="A_geometry", pose=pose, available=True),
    )


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """Train a tiny grounded model and save it to a temp directory."""
    extractor = GroundedFeatureExtractor(branch="A_geometry")
    model = GroundedSpatialModel(extractor, classifier_type="logistic")

    samples = []
    xs = [-4.0, -3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0, 4.0]
    for i, x in enumerate(xs):
        for j, fz in enumerate((-0.5, 0.0, 0.5)):
            samples.append(_make_sample(f"train_{i}_{j}", x, forward_z=fz))

    model.train(samples)
    out = tmp_path_factory.mktemp("grounded_model")
    model.save(str(out))
    return str(out)


@pytest.fixture
def mock_sink():
    sink = MagicMock()
    sink.on_prediction.return_value = True
    return sink


@pytest.fixture
def client(model_dir, mock_sink):
    """A TestClient with an InferenceService configured (mock sink, no linker)."""
    extractor = GroundedFeatureExtractor(branch="A_geometry")
    service = InferenceService(model_dir, extractor=extractor, sink=mock_sink)
    inference_module.set_inference_service(service)
    try:
        yield TestClient(app)
    finally:
        inference_module.set_inference_service(None)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def test_valid_authenticated_prediction_returns_shape(client, mock_sink):
    """R8.3: valid key + groundable sample -> {predicted, confidence, branch}."""
    body = {
        "question": "is the lamp to the left or the right of the tv?",
        "observer_pos": [0.0, 0.0, 0.0],
        "facing_dir": [0.0, 0.0, 1.0],
        "target_pos": [2.0, 0.0, 1.0],  # +x -> right
    }
    resp = client.post("/api/predict", json=body, headers=HEADERS)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["predicted"] in ("left", "right")
    assert data["predicted"] == "right"
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["branch"] in ("A", "A_geometry")
    # R8.5: a served prediction is logged to Supabase (mock sink here).
    assert mock_sink.on_prediction.called


def test_left_prediction(client):
    """Sanity: a target on the observer's left resolves to 'left'."""
    body = {
        "observer_pos": [0.0, 0.0, 0.0],
        "facing_dir": [0.0, 0.0, 1.0],
        "target_pos": [-2.0, 0.0, 1.0],  # -x -> left
    }
    resp = client.post("/api/predict", json=body, headers=HEADERS)
    assert resp.status_code == 200, resp.text
    assert resp.json()["predicted"] == "left"


def test_missing_api_key_returns_401_and_not_logged(client, mock_sink):
    """R8.4: no API key -> 401, no predicted answer, request not logged."""
    body = {
        "observer_pos": [0.0, 0.0, 0.0],
        "facing_dir": [0.0, 0.0, 1.0],
        "target_pos": [2.0, 0.0, 1.0],
    }
    resp = client.post("/api/predict", json=body)  # no X-API-Key header
    assert resp.status_code == 401
    assert "predicted" not in resp.json()
    mock_sink.on_prediction.assert_not_called()


def test_invalid_api_key_returns_401_and_not_logged(client, mock_sink):
    """R8.4: wrong API key -> 401, request not logged."""
    body = {
        "observer_pos": [0.0, 0.0, 0.0],
        "facing_dir": [0.0, 0.0, 1.0],
        "target_pos": [2.0, 0.0, 1.0],
    }
    resp = client.post(
        "/api/predict", json=body, headers={"X-API-Key": "wrong-key"}
    )
    assert resp.status_code == 401
    mock_sink.on_prediction.assert_not_called()


def test_ungroundable_request_returns_422(client, mock_sink):
    """R7.4: a request that cannot be grounded -> 422 with no predicted answer."""
    # No pose, and no linker configured to resolve the scene/objects.
    body = {
        "question": "is the lamp to the left or the right of the tv?",
        "scene_id": "000123",
        "observer_object": "sofa",
        "facing_object": "tv",
        "target_object": "lamp",
    }
    resp = client.post("/api/predict", json=body, headers=HEADERS)
    assert resp.status_code == 422
    payload = resp.json()
    detail = payload.get("detail", {})
    assert detail.get("error") == "ungroundable"
    # No predicted answer was returned.
    assert "predicted" not in payload
    # R7.5: a refused request is never logged as a prediction.
    mock_sink.on_prediction.assert_not_called()


def test_logging_failure_still_returns_prediction(model_dir):
    """R8.6: if Supabase logging fails, the prediction is still returned (200)."""
    failing_sink = MagicMock()
    failing_sink.on_prediction.side_effect = RuntimeError("supabase down")

    extractor = GroundedFeatureExtractor(branch="A_geometry")
    service = InferenceService(model_dir, extractor=extractor, sink=failing_sink)
    inference_module.set_inference_service(service)
    try:
        c = TestClient(app)
        body = {
            "observer_pos": [0.0, 0.0, 0.0],
            "facing_dir": [0.0, 0.0, 1.0],
            "target_pos": [3.0, 0.0, 1.0],
        }
        resp = c.post("/api/predict", json=body, headers=HEADERS)
        assert resp.status_code == 200, resp.text
        assert resp.json()["predicted"] == "right"
        # logging was attempted (and raised) but the request still succeeded.
        assert failing_sink.on_prediction.called
    finally:
        inference_module.set_inference_service(None)


def test_service_fails_to_start_when_model_unavailable(tmp_path):
    """R8.2: an unloadable model dir raises ModelUnavailableError (fail-to-start)."""
    empty_dir = tmp_path / "no_model"
    empty_dir.mkdir()
    with pytest.raises(ModelUnavailableError):
        InferenceService(str(empty_dir))
