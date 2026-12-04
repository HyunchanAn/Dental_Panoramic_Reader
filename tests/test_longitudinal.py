"""Unit and API tests for FDI-based longitudinal panoramic comparison."""

import io
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.longitudinal import compare_reports
import api_server


def _make_sample_report(
    teeth,
    caries=None,
    periapical=None,
    bone_loss=None,
    restorations=None,
):
    return {
        "reportId": "TEST-RPT",
        "imageMetadata": {"width": 1000, "height": 500, "sha256_hash": "a" * 64},
        "findings": {
            "teeth": teeth,
            "caries": caries or [],
            "periapicalLesions": periapical or [],
            "boneLoss": bone_loss or [],
            "restorations": restorations or [],
            "impactedTeeth": [],
            "missingTeeth": {"missingList": [], "details": []},
        },
    }


def test_compare_reports_detects_worsened_treated_mixed_and_stable():
    t1 = _make_sample_report(
        teeth=[
            {"toothNumber": 16, "x": 0.1, "y": 0.2, "w": 0.05, "h": 0.1, "restorationTags": []},
            {"toothNumber": 26, "x": 0.6, "y": 0.2, "w": 0.05, "h": 0.1, "restorationTags": []},
            {"toothNumber": 36, "x": 0.6, "y": 0.6, "w": 0.05, "h": 0.1, "restorationTags": []},
            {"toothNumber": 46, "x": 0.1, "y": 0.6, "w": 0.05, "h": 0.1, "restorationTags": []},
            {"toothNumber": 11, "x": 0.45, "y": 0.2, "w": 0.04, "h": 0.1, "restorationTags": []},
        ],
        caries=[
            {"toothNumber": 26, "confidence": 0.80, "clinicalStatus": "DEFINITE"},
        ],
        bone_loss=[
            {"toothNumber": 36, "confidence": 0.85, "rblPercent": 15.0},
        ],
    )
    t2 = _make_sample_report(
        teeth=[
            {"toothNumber": 16, "x": 0.1, "y": 0.2, "w": 0.05, "h": 0.1, "restorationTags": []},
            {"toothNumber": 26, "x": 0.6, "y": 0.2, "w": 0.05, "h": 0.1, "restorationTags": ["Inlay/Onlay"]},
            {"toothNumber": 36, "x": 0.6, "y": 0.6, "w": 0.05, "h": 0.1, "restorationTags": []},
            {"toothNumber": 11, "x": 0.45, "y": 0.2, "w": 0.04, "h": 0.1, "restorationTags": []},
        ],
        caries=[
            {"toothNumber": 16, "confidence": 0.78, "clinicalStatus": "DEFINITE"},
        ],
        periapical=[
            {"toothNumber": 36, "confidence": 0.72, "clinicalStatus": "DEFINITE"},
        ],
        bone_loss=[
            {"toothNumber": 36, "confidence": 0.88, "rblPercent": 28.0},
        ],
    )

    res = compare_reports(t1, t2, baseline_label="2023-05", followup_label="2026-12")
    assert res["schemaVersion"] == "dental_core.longitudinal_compare.v1"
    summary = res["summary"]
    assert summary["totalComparedTeeth"] == 5
    assert 16 in summary["newCariesTeeth"]
    assert 36 in summary["newPeriapicalTeeth"]
    assert 36 in summary["rblProgressedTeeth"]
    assert 46 in summary["newlyMissingTeeth"]
    assert 26 in summary["newlyTreatedTeeth"]
    assert summary["worsenedCount"] == 3  # 16, 36, 46
    assert summary["treatedCount"] == 1  # 26
    assert summary["stableCount"] == 1  # 11

    by_fdi = {c["toothNumber"]: c for c in res["toothChanges"]}
    assert by_fdi[36]["rblDeltaPercent"] == 13.0
    assert by_fdi[26]["status"] == "TREATED"
    assert by_fdi[46]["status"] == "WORSENED"
    assert by_fdi[11]["status"] == "STABLE"

    # First-molar calibration check (16, 26, 36 all present in both T1 and T2 with same width)
    cal = res["calibration"]
    assert cal["anchorType"] == "first_molar"
    assert cal["anchorTeeth"] == [16, 26, 36]
    assert cal["horizontalScaleRatio"] == 1.0
    assert cal["qcStatus"] == "CALIBRATED"


def test_first_molar_calibration_detects_yaw_asymmetry_distortion():
    t1 = _make_sample_report(
        teeth=[
            {"toothNumber": 16, "x": 0.1, "y": 0.2, "w": 0.050, "h": 0.1},
            {"toothNumber": 46, "x": 0.1, "y": 0.6, "w": 0.050, "h": 0.1},
            {"toothNumber": 26, "x": 0.7, "y": 0.2, "w": 0.050, "h": 0.1},
            {"toothNumber": 36, "x": 0.7, "y": 0.6, "w": 0.050, "h": 0.1},
        ]
    )
    # Simulate head yaw: right side magnified (+20%), left side minified (-16%)
    t2 = _make_sample_report(
        teeth=[
            {"toothNumber": 16, "x": 0.1, "y": 0.2, "w": 0.060, "h": 0.1},
            {"toothNumber": 46, "x": 0.1, "y": 0.6, "w": 0.060, "h": 0.1},
            {"toothNumber": 26, "x": 0.7, "y": 0.2, "w": 0.042, "h": 0.1},
            {"toothNumber": 36, "x": 0.7, "y": 0.6, "w": 0.042, "h": 0.1},
        ]
    )
    res = compare_reports(t1, t2)
    cal = res["calibration"]
    assert cal["qcStatus"] == "DISTORTION_WARNING"
    assert cal["rightScaleRatio"] == 1.2
    assert cal["leftScaleRatio"] == 0.84
    assert cal["lrAsymmetryPercent"] > 12.0


def test_compare_api_endpoint_auth_and_response(monkeypatch):
    monkeypatch.setenv("DPR_API_TOKEN", "test-compare-token")
    client = TestClient(api_server.app)

    buf1 = io.BytesIO()
    Image.fromarray(np.zeros((64, 128, 3), dtype=np.uint8)).save(buf1, format="PNG")
    buf1.seek(0)
    buf2 = io.BytesIO()
    Image.fromarray(np.full((64, 128, 3), 20, dtype=np.uint8)).save(buf2, format="PNG")
    buf2.seek(0)

    # Unauthorized request should return 401
    r_unauth = client.post(
        "/api/v1/compare",
        files={
            "baseline_file": ("t1.png", buf1.getvalue(), "image/png"),
            "followup_file": ("t2.png", buf2.getvalue(), "image/png"),
        },
    )
    assert r_unauth.status_code == 401

    fake_t1 = _make_sample_report(
        teeth=[{"toothNumber": 16, "x": 0.1, "y": 0.2, "w": 0.05, "h": 0.1}]
    )
    fake_t2 = _make_sample_report(
        teeth=[{"toothNumber": 16, "x": 0.1, "y": 0.2, "w": 0.05, "h": 0.1}],
        caries=[{"toothNumber": 16, "confidence": 0.82, "clinicalStatus": "DEFINITE"}],
    )

    with patch.object(api_server, "infer_panoramic", side_effect=[fake_t1, fake_t2]):
        r_ok = client.post(
            "/api/v1/compare",
            headers={"X-API-Token": "test-compare-token"},
            data={"baseline_date": "2024-01", "followup_date": "2026-12"},
            files={
                "baseline_file": ("t1.png", buf1.getvalue(), "image/png"),
                "followup_file": ("t2.png", buf2.getvalue(), "image/png"),
            },
        )
    assert r_ok.status_code == 200
    payload = r_ok.json()
    assert payload["comparison"]["baselineLabel"] == "2024-01"
    assert payload["comparison"]["followupLabel"] == "2026-12"
    assert 16 in payload["comparison"]["summary"]["newCariesTeeth"]
