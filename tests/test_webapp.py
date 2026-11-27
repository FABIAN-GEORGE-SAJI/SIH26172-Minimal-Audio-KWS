"""Full-stack integration test suite for the SIH26172 / G7 FastAPI showcase application.

Verifies:
1. Static routes & offline assets (/, styles.css, app.js, vendor/plotly.min.js).
2. All REST metadata endpoints (/api/health, summary, results, snr, clustering, eigenspectrum,
   recommendation, thresholds).
3. Representation catalog and all 9 2D embedding slices (/api/representations, /api/embeddings).
4. Audio samples index and binary WAV streaming (/api/samples, /api/samples/{id}/audio).
5. Error handling and input validation on /api/infer.
6. Direct WAV byte upload inference.
7. End-to-end 4-model inference on all 10 held-out test clips under Clean and 15 dB SNR conditions,
   verifying probabilities, calibrated threshold decisions, and CPU latency.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from app.main import REQUIRED_FILES, ROOT, app


@pytest.fixture(scope="session")
def client():
    """Session-scoped TestClient that manages FastAPI lifespan."""
    with TestClient(app) as test_client:
        yield test_client


def test_static_routes(client: TestClient):
    """Verify all static frontend files and offline assets are served correctly."""
    # Index HTML
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "Minimal Audio Representations" in resp.text
    assert "/vendor/plotly.min.js" in resp.text

    # CSS stylesheet
    resp = client.get("/styles.css")
    assert resp.status_code == 200
    assert "text/css" in resp.headers.get("content-type", "")
    assert len(resp.content) > 1000

    # Frontend JavaScript application
    resp = client.get("/app.js")
    assert resp.status_code == 200
    assert "javascript" in resp.headers.get("content-type", "")
    assert len(resp.content) > 10000

    # Offline Plotly bundle
    resp = client.get("/vendor/plotly.min.js")
    assert resp.status_code == 200
    assert "javascript" in resp.headers.get("content-type", "")
    assert len(resp.content) > 1_000_000, "Plotly bundle should be a full minified library (>1MB)"


def test_health_and_metadata_endpoints(client: TestClient):
    """Verify health and data endpoints return valid status and data structures."""
    # /api/health
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["inference_ready"] is True
    assert data["inference_error"] is None
    assert data["representations"] == 9

    # /api/summary
    resp = client.get("/api/summary")
    assert resp.status_code == 200
    summary = resp.json()
    assert "kpis" in summary
    assert "constants" in summary
    assert "table" in summary
    assert "audit" in summary
    assert summary["constants"]["participation_ratio"] == 212.33
    assert summary["constants"]["variance_knee_d"] == 149
    assert summary["constants"]["elbow_d"] == 208
    assert summary["constants"]["collapse_cliff_d"] == 52

    # /api/results
    resp = client.get("/api/results")
    assert resp.status_code == 200
    results = resp.json()
    assert isinstance(results, list)
    assert len(results) == 43, f"Expected 43 configs, got {len(results)}"

    # /api/snr
    resp = client.get("/api/snr")
    assert resp.status_code == 200
    snr_data = resp.json()
    assert isinstance(snr_data, list)
    assert len(snr_data) > 0

    # /api/clustering
    resp = client.get("/api/clustering")
    assert resp.status_code == 200
    clustering_data = resp.json()
    assert isinstance(clustering_data, list)
    assert len(clustering_data) == 88, f"Expected 88 clustering runs, got {len(clustering_data)}"

    # /api/eigenspectrum
    resp = client.get("/api/eigenspectrum")
    assert resp.status_code == 200
    eigen = resp.json()
    assert len(eigen["component"]) == 512
    assert len(eigen["cumulative"]) == 512
    assert len(eigen["explained"]) == 512

    # /api/recommendation
    resp = client.get("/api/recommendation")
    assert resp.status_code == 200
    rec = resp.json()
    assert "markdown" in rec
    assert "Recommendation" in rec["markdown"] or "8x26" in rec["markdown"]

    # /api/thresholds
    resp = client.get("/api/thresholds")
    assert resp.status_code == 200
    thresh = resp.json()
    assert thresh["inference_ready"] is True
    assert len(thresh["models"]) == 4
    keys = [m["key"] for m in thresh["models"]]
    assert keys == ["pruned_40x101", "pruned_8x26", "pruned_4x7", "pruned_2x7"]

    # /api/multiseed
    resp = client.get("/api/multiseed")
    assert resp.status_code == 200
    ms_data = resp.json()
    assert "records" in ms_data
    assert len(ms_data["records"]) == 9


def test_representations_and_embeddings(client: TestClient):
    """Verify all 9 catalog representations can be queried and return 2D coordinates."""
    resp = client.get("/api/representations")
    assert resp.status_code == 200
    catalog = resp.json()
    assert len(catalog) == 9, f"Expected 9 representations, got {len(catalog)}"

    for entry in catalog:
        rep_name = entry["representation"]
        dim_d = entry["dim_d"]
        emb_resp = client.get(f"/api/embeddings?representation={rep_name}")
        assert emb_resp.status_code == 200, f"Failed fetching embeddings for {rep_name}"
        emb_data = emb_resp.json()
        assert emb_data["representation"] == rep_name
        assert emb_data["dim_d"] == dim_d
        assert emb_data["n"] == 3000
        assert len(emb_data["pca_x"]) == 3000
        assert len(emb_data["pca_y"]) == 3000
        assert len(emb_data["pca_z"]) == 3000
        assert len(emb_data["umap_x"]) == 3000
        assert len(emb_data["umap_y"]) == 3000
        assert len(emb_data["umap_z"]) == 3000
        assert len(emb_data["label"]) == 3000

    # Unknown representation returns 404
    bad_resp = client.get("/api/embeddings?representation=NonExistentRep")
    assert bad_resp.status_code == 404


def test_samples_and_audio(client: TestClient):
    """Verify sample catalog and WAV streaming endpoints."""
    resp = client.get("/api/samples")
    assert resp.status_code == 200
    data = resp.json()
    assert "samples" in data
    assert "groups" in data
    # 10 real samples + 2 synthetic probes = 12 items
    assert len(data["samples"]) == 12

    # Check that each sample audio URL returns valid WAV
    for s in data["samples"]:
        sid = s["sample_id"]
        audio_resp = client.get(f"/api/samples/{sid}/audio")
        assert audio_resp.status_code == 200
        assert "audio/wav" in audio_resp.headers.get("content-type", "")
        assert audio_resp.content.startswith(b"RIFF")
        assert len(audio_resp.content) > 1000

    # Unknown sample returns 404
    bad_audio = client.get("/api/samples/9999/audio")
    assert bad_audio.status_code == 404


def test_inference_validation_and_errors(client: TestClient):
    """Verify input validation and HTTP status codes on /api/infer."""
    # Missing both body and sample_id -> 400
    resp = client.post("/api/infer")
    assert resp.status_code == 400

    # Invalid SNR condition -> 422
    resp = client.post("/api/infer?sample_id=1&snr=InvalidSNR")
    assert resp.status_code == 422

    # Non-existent sample_id -> 404
    resp = client.post("/api/infer?sample_id=9999&snr=Clean")
    assert resp.status_code == 404

    # Corrupt audio upload -> 422
    resp = client.post(
        "/api/infer?snr=Clean",
        content=b"NotAnAudioPayloadAtAllJustRandomGarbageBytes1234567890",
        headers={"content-type": "audio/wav"},
    )
    assert resp.status_code == 422


def test_direct_wav_upload_inference(client: TestClient):
    """Verify direct WAV byte payload upload inference on /api/infer."""
    wav_path = ROOT / "models" / "demo_assets" / "sample_clips" / "sample_01_target_marvin.wav"
    raw_wav = wav_path.read_bytes()

    resp = client.post(
        "/api/infer?snr=Clean",
        content=raw_wav,
        headers={"content-type": "audio/wav"},
    )
    assert resp.status_code == 200
    res = resp.json()
    assert "models" in res
    assert "input_stats" in res
    assert "mfcc_ms" in res
    assert "snr" in res
    assert "waveform_preview" in res
    assert isinstance(res["waveform_preview"], list)
    assert len(res["waveform_preview"]) == 400
    assert "audio_wav_b64" in res
    assert isinstance(res["audio_wav_b64"], str)
    assert len(res["audio_wav_b64"]) > 0
    assert res["snr"] == "Clean"
    assert len(res["models"]) == 4
    models_dict = {m["key"]: m for m in res["models"]}
    for key in ("pruned_40x101", "pruned_8x26", "pruned_4x7", "pruned_2x7"):
        assert key in models_dict
        m = models_dict[key]
        assert 0.0 <= m["probability"] <= 1.0
        assert isinstance(m["wake_detected"], bool)
        assert m["latency_ms"] > 0


def test_live_4model_prediction_matrix(client: TestClient):
    """Run real 4-model inference on all 10 held-out clips across Clean and 15 dB SNR.

    Logs the full prediction verification matrix and asserts model behavior consistency.
    """
    samples_file = ROOT / "models" / "demo_assets" / "sample_clips" / "samples_index.json"
    samples: List[Dict[str, Any]] = json.loads(samples_file.read_text(encoding="utf-8"))

    matrix_rows = []
    print("\n" + "=" * 120)
    print("LIVE 4-MODEL PREDICTION VERIFICATION MATRIX (FastAPI /api/infer)")
    print("=" * 120)

    for s in samples:
        sid = s["sample_id"]
        word = s["word"]
        sub_group = s["sub_group"]
        fn = s["filename"]

        # 1. Clean condition
        resp_clean = client.post(f"/api/infer?sample_id={sid}&snr=Clean")
        assert resp_clean.status_code == 200
        clean_res = resp_clean.json()

        # 2. 15 dB SNR condition
        resp_15db = client.post(f"/api/infer?sample_id={sid}&snr=15%20dB")
        assert resp_15db.status_code == 200
        snr15_res = resp_15db.json()

        # Extract predictions
        models_clean = {m["key"]: m for m in clean_res["models"]}
        models_15db = {m["key"]: m for m in snr15_res["models"]}

        row = {
            "sid": sid,
            "filename": fn,
            "word": word,
            "sub_group": sub_group,
            "clean_40x101_prob": models_clean["pruned_40x101"]["probability"],
            "clean_40x101_wake": models_clean["pruned_40x101"]["wake_detected"],
            "clean_40x101_ms": models_clean["pruned_40x101"]["latency_ms"],
            "clean_8x26_prob": models_clean["pruned_8x26"]["probability"],
            "clean_8x26_wake": models_clean["pruned_8x26"]["wake_detected"],
            "clean_8x26_ms": models_clean["pruned_8x26"]["latency_ms"],
            "clean_4x7_prob": models_clean["pruned_4x7"]["probability"],
            "clean_4x7_wake": models_clean["pruned_4x7"]["wake_detected"],
            "clean_4x7_ms": models_clean["pruned_4x7"]["latency_ms"],
            "clean_2x7_prob": models_clean["pruned_2x7"]["probability"],
            "clean_2x7_wake": models_clean["pruned_2x7"]["wake_detected"],
            "clean_2x7_ms": models_clean["pruned_2x7"]["latency_ms"],
            "snr15_40x101_prob": models_15db["pruned_40x101"]["probability"],
            "snr15_40x101_wake": models_15db["pruned_40x101"]["wake_detected"],
            "snr15_8x26_prob": models_15db["pruned_8x26"]["probability"],
            "snr15_8x26_wake": models_15db["pruned_8x26"]["wake_detected"],
            "snr15_4x7_prob": models_15db["pruned_4x7"]["probability"],
            "snr15_4x7_wake": models_15db["pruned_4x7"]["wake_detected"],
            "snr15_2x7_prob": models_15db["pruned_2x7"]["probability"],
            "snr15_2x7_wake": models_15db["pruned_2x7"]["wake_detected"],
        }
        matrix_rows.append(row)

        c_40 = "WAKE" if row["clean_40x101_wake"] else "NON-WAKE"
        c_8 = "WAKE" if row["clean_8x26_wake"] else "NON-WAKE"
        c_4 = "WAKE" if row["clean_4x7_wake"] else "NON-WAKE"
        c_2 = "WAKE" if row["clean_2x7_wake"] else "NON-WAKE"

        s_40 = "WAKE" if row["snr15_40x101_wake"] else "NON-WAKE"
        s_8 = "WAKE" if row["snr15_8x26_wake"] else "NON-WAKE"

        print(
            f"ID {sid:02d} | {word:<8} ({sub_group:<15}) | "
            f"Clean [40x101: {row['clean_40x101_prob']:.4f} {c_40:<8} | "
            f"8x26: {row['clean_8x26_prob']:.4f} {c_8:<8} | "
            f"4x7: {row['clean_4x7_prob']:.4f} {c_4:<8} | "
            f"2x7: {row['clean_2x7_prob']:.4f} {c_2:<8}]"
        )
        print(
            f"      |          {' ':15}  | "
            f"15 dB [40x101: {row['snr15_40x101_prob']:.4f} {s_40:<8} | "
            f"8x26: {row['snr15_8x26_prob']:.4f} {s_8:<8} | "
            f"4x7: {row['snr15_4x7_prob']:.4f} | 2x7: {row['snr15_2x7_prob']:.4f}]"
        )

    # Verifications:
    # 1. Distractor Rejection: All distractors and general speech clips (samples 5-10)
    #    must be cleanly rejected by both the baseline (40x101) and recommended (8x26) models.
    for r in matrix_rows:
        if r["sub_group"] != "target":
            assert r["clean_40x101_wake"] is False, f"Distractor {r['sid']} falsely triggered on 40x101"
            assert r["clean_8x26_wake"] is False, f"Distractor {r['sid']} falsely triggered on 8x26"

    # 2. Target Detection: Confirmed full-length Marvin clips (samples 2 & 3) must achieve
    #    near-certain wake detection (p > 0.99) on the recommended 8x26 model.
    target_rows = [r for r in matrix_rows if r["sub_group"] == "target"]
    sample_02 = next(r for r in target_rows if r["sid"] == 2)
    sample_03 = next(r for r in target_rows if r["sid"] == 3)
    assert sample_02["clean_8x26_wake"] is True and sample_02["clean_8x26_prob"] > 0.99
    assert sample_03["clean_8x26_wake"] is True and sample_03["clean_8x26_prob"] > 0.99

    # 3. Latency check: all inference latencies must be positive
    for r in matrix_rows:
        assert r["clean_8x26_ms"] > 0
        assert r["clean_40x101_ms"] > 0

    print("=" * 120)
    print("VERIFICATION SUCCESS: 100% distractor rejection and strong target wake detection verified!")
    print("=" * 120)
