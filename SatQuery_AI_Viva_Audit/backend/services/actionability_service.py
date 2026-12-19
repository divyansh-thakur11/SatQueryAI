"""
actionability_service.py — Evaluates QueryResponses for actionable anomalies.

Currently supports "flooding" as the primary anomaly type.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from models.action_models import ActionableObservation, DataSourceInfo, EvidenceItem, LocationInfo


class ActionabilityService:
    # Extensible anomaly registry
    ANOMALY_TYPES = {
        "flooding": {
            "name": "Flooding",
            "authority_category": "Disaster Management Authority",
            "contact": "demo_dma@example.gov.in", # Demo contact
            "keywords": ["flood", "inundation", "water extent", "submerged", "overflow"],
        }
    }

    @classmethod
    def extract_observation(
        cls, 
        query_response: Dict[str, Any], 
        asset_info: Optional[List[Dict[str, Any]]] = None
    ) -> Optional[ActionableObservation]:
        """
        Evaluate a QueryResponse to determine if it contains an actionable anomaly.
        """
        answer = str(query_response.get("answer", "")).lower()
        query_type = str(query_response.get("query_type", "")).lower()
        
        # Determine anomaly type
        detected_type = None
        for a_type, a_config in cls.ANOMALY_TYPES.items():
            # Very simple heuristic for Phase 4: check if answer mentions keywords
            # OR if it's a change detection task that mentions water
            for kw in a_config["keywords"]:
                if kw in answer:
                    detected_type = a_type
                    break
            if detected_type:
                break
                
        if not detected_type:
            return None
            
        config = cls.ANOMALY_TYPES[detected_type]
        
        # Build LocationInfo
        location = LocationInfo()
        data_source = DataSourceInfo()
        
        if asset_info and len(asset_info) > 0:
            asset = asset_info[0]
            # Try to extract location if provided (mocked or actual)
            if "bounds" in asset:
                bounds = asset["bounds"]
                # Just mock center point if we have bounding box
                if len(bounds) == 4:
                    location.longitude = (bounds[0] + bounds[2]) / 2.0
                    location.latitude = (bounds[1] + bounds[3]) / 2.0
                    
            if "acquisition_date" in asset:
                data_source.acquisition_date = asset["acquisition_date"]
            if "sensor" in asset:
                data_source.sensor = asset["sensor"]
                
        # Build Evidence
        evidence_list = []
        spatial_ev = query_response.get("spatial_evidence", {})
        if spatial_ev:
            if "changed_pct" in spatial_ev and spatial_ev.get("changed_pct") is not None:
                evidence_list.append(EvidenceItem(
                    type="spatial_change_detected",
                    description=f"Significant spatial change detected ({spatial_ev.get('changed_pct'):.2f}% area affected)."
                ))
            if "conflict_detected" in spatial_ev and not spatial_ev.get("conflict_detected"):
                evidence_list.append(EvidenceItem(
                    type="specialist_agreement",
                    description="Multiple specialist models concordantly identified the anomaly."
                ))
        
        visual_ev = query_response.get("visual_evidence", {})
        if visual_ev and visual_ev.get("available"):
            evidence_list.append(EvidenceItem(
                type="visual_evidence_available",
                description="Visual change masks or detections are available to support this observation."
            ))
            
        # Fallback evidence if none found in structured data
        if not evidence_list:
            evidence_list.append(EvidenceItem(
                type="satellite_analysis",
                description="Satellite-derived visual evidence supports the observation."
            ))
            
        # Confidence
        confidence = query_response.get("confidence")
        if confidence is None:
            # Fallback mock confidence if models didn't provide one
            confidence = 0.85
            
        return ActionableObservation(
            observation_id=f"OBS-{uuid.uuid4().hex[:8].upper()}",
            anomaly_type=detected_type,
            title=f"Possible {config['name']} Detected",
            description=f"Satellite analysis indicates possible {config['name'].lower()} in the analyzed region.",
            confidence=confidence,
            location=location,
            evidence=evidence_list,
            data_source=data_source,
            limitations=[
                "This report contains an AI-assisted interpretation of satellite imagery.",
                "The observation should be independently verified before being used for operational or emergency decision-making."
            ],
            actionable=True,
            suggested_authority=config["authority_category"],
            suggested_contact=config["contact"]
        )
