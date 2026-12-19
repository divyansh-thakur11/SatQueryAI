import logging
import json
from typing import Any, Dict

from models.schemas import PersonalizationConfig
from services.vision import VisionService

logger = logging.getLogger(__name__)

# Base instructions per expertise level
EXPERTISE_INSTRUCTIONS = {
    "beginner": (
        "The user is a beginner in remote sensing.\n"
        "Explain the analysis in clear, accessible language.\n"
        "Avoid unnecessary technical terminology.\n"
        "If a technical term is necessary, explain it briefly.\n"
        "Focus on what was observed and what it means.\n"
        "Do not add unsupported conclusions."
    ),
    "intermediate": (
        "The user has a basic/intermediate understanding of remote sensing.\n"
        "Provide a balanced explanation.\n"
        "Use common remote-sensing terminology where useful, but explain specialized concepts briefly.\n"
        "Include relevant evidence and methodology without making the response unnecessarily technical."
    ),
    "advanced": (
        "The user has advanced remote-sensing knowledge.\n"
        "Provide a technically detailed interpretation.\n"
        "Where supported by the analysis, discuss sensor characteristics, spectral information, "
        "spatial patterns, uncertainty, and methodological limitations.\n"
        "Do not introduce technical claims that are not supported by the available data."
    )
}

# Base instructions per domain
DOMAIN_INSTRUCTIONS = {
    "agriculture": "Focus on vegetation condition, crop-related interpretation, water availability, and vegetation indices where available.",
    "disaster_management": "Focus on affected area, potential inundation, temporal changes, severity indicators, and operational limitations.",
    "urban_planning": "Focus on built-up expansion, land-use changes, infrastructure, and spatial development.",
    "environment": "Focus on vegetation change, water-body change, land-cover change, and environmental indicators.",
    "research": "Focus on methodology, sensor characteristics, uncertainty, evidence, and limitations.",
    "general": "Provide a general overview without focusing on a specific domain."
}


class PersonalizationService:
    """
    Rewrites the raw analysis explanation according to the user's expertise and preferences.
    """

    def __init__(self, vision_service: VisionService):
        self.vision_service = vision_service

    async def personalize_response(
        self,
        raw_result: Dict[str, Any],
        config: PersonalizationConfig
    ) -> str:
        """
        Takes the raw fused result (dict) and rewrites the 'answer' field 
        using the vision service's text generation capabilities based on the user's profile.
        """
        expertise_prompt = EXPERTISE_INSTRUCTIONS.get(config.expertise_level.lower(), EXPERTISE_INSTRUCTIONS["intermediate"])
        domain_prompt = DOMAIN_INSTRUCTIONS.get(config.domain.lower(), DOMAIN_INSTRUCTIONS["general"])
        
        detail_prompt = f"The user prefers a {config.preferred_detail} level of detail."

        # Structured input to Gemini
        raw_answer = raw_result.get("answer", "")
        confidence = raw_result.get("confidence")
        
        prompt = (
            "You are a personalization layer for a satellite imagery AI assistant. Your task is to rewrite the RAW ANALYSIS below to match the user's profile.\n\n"
            "CRITICAL RULES:\n"
            "1. Personalization may change HOW findings are explained, but may NOT change WHAT evidence exists.\n"
            "2. NEVER invent evidence, bounding boxes, polarizations, or numerical measurements not present in the RAW ANALYSIS.\n"
            f"3. If confidence is provided in the RAW ANALYSIS, preserve it explicitly (e.g., Confidence: {confidence if confidence else 'N/A'}).\n"
            "4. Structure the response cleanly with markdown headers.\n\n"
            "USER PROFILE:\n"
            f"- Expertise: {expertise_prompt}\n"
            f"- Domain: {domain_prompt}\n"
            f"- Detail Preference: {detail_prompt}\n\n"
            "RAW ANALYSIS:\n"
            f"{raw_answer}\n\n"
            "Now, provide the personalized user-facing explanation:"
        )

        try:
            personalized_answer = await self.vision_service.generate_text(prompt)
            if personalized_answer:
                return personalized_answer
            return raw_answer
        except Exception as e:
            logger.error(f"Failed to personalize response: {e}")
            return raw_answer
