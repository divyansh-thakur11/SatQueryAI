"""
action_report.py — API Endpoints for Action-Oriented Intelligence.
Handles extracting anomalies, drafting reports, user approvals, and SMTP delivery.
"""
import uuid
from datetime import datetime
from typing import Dict, Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from models.action_models import (
    ActionExtractRequest, 
    ActionableObservation, 
    ActionReport, 
    ReportDraftRequest, 
    ReportStatus, 
    ReportUpdateRequest, 
    ReportSendResponse
)
from services.actionability_service import ActionabilityService
from services.smtp_service import SMTPService

router = APIRouter(prefix="/api/action", tags=["action"])

# In-memory storage for prototype
_reports_db: Dict[str, ActionReport] = {}
_smtp_service = SMTPService()

@router.post("/extract", response_model=ActionableObservation)
async def extract_actionability(req: ActionExtractRequest):
    """Evaluates a QueryResponse to see if it warrants an action report."""
    observation = ActionabilityService.extract_observation(
        query_response=req.query_response,
        asset_info=req.asset_info
    )
    if not observation:
        # 204 No Content or return HTTP 200 with actionable=False if we changed schema.
        # But schema expects ActionableObservation. 
        # We will return 404 for "no anomaly found" to keep the frontend logic simple, 
        # or we could return a 200 with an empty body. Let's use 200 with null, but fastapi might complain.
        # Returning a 404 is clean for "No anomaly detected".
        raise HTTPException(status_code=404, detail="No actionable observation detected.")
    return observation

def _generate_default_report_body(obs: ActionableObservation) -> str:
    ev_str = "\n".join([f"- {e.description}" for e in obs.evidence])
    lim_str = "\n".join([f"- {l}" for l in obs.limitations])
    
    body = f"""# ACTION REPORT

**Observation:**
{obs.title}

**Summary:**
{obs.description}

**Confidence:**
{f"{obs.confidence * 100:.1f}%" if obs.confidence else "N/A"}

**Location:**
Coordinates: {obs.location.latitude}, {obs.location.longitude}
Region: {obs.location.district or ''}, {obs.location.state or ''}, {obs.location.country or ''}

**Evidence:**
{ev_str if ev_str else "Supporting evidence unavailable."}

**Data Source:**
Sensor: {obs.data_source.sensor or 'Unknown'}
Date: {obs.data_source.acquisition_date or 'Unknown'}

**Limitations:**
{lim_str}

**Suggested Authority:**
{obs.suggested_authority or 'Unknown'}
"""
    return body

@router.post("/draft", response_model=ActionReport)
async def draft_report(req: ReportDraftRequest):
    """Drafts a new action report from an observation."""
    report_id = f"RPT-{uuid.uuid4().hex[:6].upper()}"
    
    body = _generate_default_report_body(req.observation)
    
    report = ActionReport(
        report_id=report_id,
        observation=req.observation,
        report_body=body,
        recipient_email=req.observation.suggested_contact,
        status=ReportStatus.READY_FOR_REVIEW
    )
    _reports_db[report_id] = report
    return report

@router.get("/reports/{report_id}", response_model=ActionReport)
async def get_report(report_id: str):
    if report_id not in _reports_db:
        raise HTTPException(status_code=404, detail="Report not found")
    return _reports_db[report_id]

@router.put("/reports/{report_id}", response_model=ActionReport)
async def update_report(report_id: str, req: ReportUpdateRequest):
    if report_id not in _reports_db:
        raise HTTPException(status_code=404, detail="Report not found")
    
    report = _reports_db[report_id]
    if report.status in [ReportStatus.SENDING, ReportStatus.SENT]:
        raise HTTPException(status_code=400, detail="Cannot edit a report that is sending or sent.")
        
    report.report_body = req.report_body
    report.recipient_email = req.recipient_email
    return report

@router.post("/reports/{report_id}/approve", response_model=ActionReport)
async def approve_report(report_id: str):
    if report_id not in _reports_db:
        raise HTTPException(status_code=404, detail="Report not found")
        
    report = _reports_db[report_id]
    if report.status in [ReportStatus.SENDING, ReportStatus.SENT]:
        raise HTTPException(status_code=400, detail="Report already processed.")
        
    report.status = ReportStatus.APPROVED
    report.approved_by_user = True
    report.approved_at = datetime.utcnow()
    return report

@router.post("/reports/{report_id}/send", response_model=ReportSendResponse)
async def send_report(report_id: str):
    if report_id not in _reports_db:
        raise HTTPException(status_code=404, detail="Report not found")
        
    report = _reports_db[report_id]
    
    if not report.approved_by_user:
        raise HTTPException(
            status_code=403, 
            detail="UNAPPROVED REPORT -> CANNOT BE SENT. The report must be explicitly approved by a human."
        )
        
    if not report.recipient_email:
        raise HTTPException(status_code=400, detail="No verified authority contact is available.")
        
    report.status = ReportStatus.SENDING
    
    success, message = _smtp_service.send_report(report, report.recipient_email)
    
    if success:
        report.status = ReportStatus.SENT
        report.sent_at = datetime.utcnow()
    else:
        report.status = ReportStatus.SEND_FAILED
        report.error_message = message
        
    return ReportSendResponse(
        success=success,
        status=report.status,
        message=message
    )
