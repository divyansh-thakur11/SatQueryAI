import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.actionability_service import ActionabilityService

client = TestClient(app)

def test_extract_observation_flooding():
    # Mock a QueryResponse indicating flooding
    mock_query_response = {
        "answer": "There is significant flooding in the region affecting infrastructure.",
        "spatial_evidence": {
            "optical_evidence": {
                "dimensions": "256x256",
                "bands": 3
            }
        },
        "metadata": {}
    }
    mock_asset_info = [
        {"image_id": "img1", "modality": "optical", "acquisition_date": "2024-01-01"}
    ]

    observation = ActionabilityService.extract_observation(mock_query_response, mock_asset_info)
    assert observation is not None
    assert observation.anomaly_type == "flooding"
    assert observation.suggested_authority == "Disaster Management Authority"

def test_extract_observation_non_actionable():
    # Mock a QueryResponse indicating no anomaly
    mock_query_response = {
        "answer": "The land cover is predominantly forest and agriculture.",
        "spatial_evidence": {},
        "metadata": {}
    }

    observation = ActionabilityService.extract_observation(mock_query_response)
    assert observation is None

def test_unapproved_report_cannot_be_sent():
    # 1. Extract observation via API
    mock_query_response = {
        "answer": "Severe flooding detected.",
        "spatial_evidence": {},
        "metadata": {}
    }
    
    extract_resp = client.post("/api/action/extract", json={
        "query_response": mock_query_response,
        "asset_info": []
    })
    
    assert extract_resp.status_code == 200
    observation = extract_resp.json()
    
    # 2. Draft Report
    draft_resp = client.post("/api/action/draft", json={"observation": observation})
    assert draft_resp.status_code == 200
    report = draft_resp.json()
    report_id = report["report_id"]
    
    # 3. Attempt to send without approval
    send_resp = client.post(f"/api/action/reports/{report_id}/send")
    assert send_resp.status_code == 403
    assert "UNAPPROVED REPORT" in send_resp.json()["detail"]
    
    # 4. Approve Report
    approve_resp = client.post(f"/api/action/reports/{report_id}/approve")
    assert approve_resp.status_code == 200
    
    # 5. Send Report (Should succeed now, or at least attempt to send and return 200)
    # The actual SMTP might fail if not configured, but the endpoint should return 200 OK 
    # with success=False if SMTP fails, or success=True if dummy backend.
    send_resp_2 = client.post(f"/api/action/reports/{report_id}/send")
    assert send_resp_2.status_code == 200
