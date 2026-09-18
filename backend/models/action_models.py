"""
action_models.py — Pydantic models for Action-Oriented Intelligence.

Defines schemas for extracting actionable observations from query responses,
drafting reports, and managing human-in-the-loop workflows.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class LocationInfo(BaseModel):
    latitude: Optional[float] = Field(None, description="Latitude coordinate")
    longitude: Optional[float] = Field(None, description="Longitude coordinate")
    state: Optional[str] = Field(None, description="State/Province")
    district: Optional[str] = Field(None, description="District/County")
    country: Optional[str] = Field("India", description="Country")


class EvidenceItem(BaseModel):
    type: str = Field(..., description="Type of evidence (e.g., water_extent_change)")
    description: str = Field(..., description="Human-readable description of the evidence")


class DataSourceInfo(BaseModel):
    sensor: Optional[str] = Field(None, description="Satellite sensor name")
    acquisition_date: Optional[str] = Field(None, description="Date of acquisition")


class ActionableObservation(BaseModel):
    observation_id: str = Field(..., description="Unique ID for this observation")
    anomaly_type: str = Field(..., description="Type of anomaly, e.g., 'flooding'")
    title: str = Field(..., description="Short title for the observation")
    description: str = Field(..., description="Detailed description of what was observed")
    confidence: Optional[float] = Field(None, description="Confidence score 0.0-1.0")
    
    location: LocationInfo = Field(default_factory=LocationInfo)
    evidence: List[EvidenceItem] = Field(default_factory=list)
    data_source: DataSourceInfo = Field(default_factory=DataSourceInfo)
    limitations: List[str] = Field(default_factory=list)
    
    actionable: bool = Field(True, description="True if this warrants an action report")
    suggested_authority: Optional[str] = Field(None, description="Mapped authority category")
    suggested_contact: Optional[str] = Field(None, description="Verified email/contact for the authority")


class ReportStatus(str, Enum):
    DRAFT = "DRAFT"
    READY_FOR_REVIEW = "READY_FOR_REVIEW"
    APPROVED = "APPROVED"
    SENDING = "SENDING"
    SENT = "SENT"
    SEND_FAILED = "SEND_FAILED"


class ActionReport(BaseModel):
    report_id: str = Field(..., description="Unique report ID (e.g., RPT-001)")
    observation: ActionableObservation = Field(..., description="The underlying observation")
    
    # The editable report body
    report_body: str = Field(..., description="The markdown/text body of the report")
    recipient_email: Optional[str] = Field(None, description="The email address to send to")
    
    status: ReportStatus = Field(default=ReportStatus.DRAFT)
    
    created_at: datetime = Field(default_factory=datetime.utcnow)
    approved_at: Optional[datetime] = None
    sent_at: Optional[datetime] = None
    
    approved_by_user: bool = Field(False, description="Must be true to send")
    
    error_message: Optional[str] = None


class ActionExtractRequest(BaseModel):
    query_response: Dict[str, Any] = Field(..., description="The raw QueryResponse JSON dict")
    asset_info: Optional[List[Dict[str, Any]]] = Field(None, description="Asset metadata")


class ReportDraftRequest(BaseModel):
    observation: ActionableObservation


class ReportUpdateRequest(BaseModel):
    report_body: str
    recipient_email: str


class ReportSendResponse(BaseModel):
    success: bool
    status: ReportStatus
    message: str
