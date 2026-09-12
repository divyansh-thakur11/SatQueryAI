"""
report.py — POST /api/report endpoint.

Generates and serves downloadable audit reports in JSON and PDF formats
from actual QueryResponse and ExecutionTrace payloads.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Response, status

from models.schemas import ReportRequest
from services.report_service import ReportService

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/report",
    summary="Download auditable analysis report in JSON or PDF format",
    response_description="Binary PDF file or JSON document",
)
async def generate_report(
    req: ReportRequest,
    format: Optional[str] = Query(None, description="Report format: 'pdf' or 'json'"),
) -> Response:
    """
    Generate a complete, verifiable audit report for a SatQuery AI analysis result.

    Never fabricates missing metrics or confidence scores.
    """
    # Query parameter takes precedence over request body format if provided
    chosen_format = (format or req.format or "pdf").lower().strip()
    timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    try:
        if chosen_format == "json":
            json_report = ReportService.generate_json_report(
                query=req.query,
                response=req.response,
                asset_info=req.asset_info,
            )
            filename = f"satquery_audit_report_{timestamp_str}.json"
            return Response(
                content=json_report,
                media_type="application/json",
                headers={
                    "Content-Disposition": f'attachment; filename="{filename}"',
                    "Cache-Control": "no-cache, no-store, must-revalidate",
                },
            )
        elif chosen_format == "pdf":
            pdf_bytes = ReportService.generate_pdf_report(
                query=req.query,
                response=req.response,
                asset_info=req.asset_info,
            )
            filename = f"satquery_analysis_report_{timestamp_str}.pdf"
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={
                    "Content-Disposition": f'attachment; filename="{filename}"',
                    "Cache-Control": "no-cache, no-store, must-revalidate",
                },
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported report format '{chosen_format}'. Supported formats: 'pdf', 'json'.",
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Report generation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate {chosen_format.upper()} report: {str(exc)}",
        )
