import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../backend')))

import pytest
from models.schemas import PersonalizationConfig
from services.personalization_service import PersonalizationService

class MockVisionService:
    async def generate_text(self, prompt: str) -> str:
        # Mocking the vision service. 
        # Check if prompt contains the required elements
        if "beginner" in prompt.lower():
            return "This is a simple explanation."
        elif "advanced" in prompt.lower():
            return "This is a technical explanation with backscatter and NDVI."
        return "This is a balanced explanation."

@pytest.mark.asyncio
async def test_personalization_beginner():
    vision_service = MockVisionService()
    personalizer = PersonalizationService(vision_service)
    
    config = PersonalizationConfig(
        expertise_level="beginner",
        preferred_detail="simple",
        domain="general"
    )
    
    raw_result = {
        "answer": "Raw complex technical answer.",
        "confidence": 0.95
    }
    
    personalized_answer = await personalizer.personalize_response(raw_result, config)
    assert personalized_answer == "This is a simple explanation."

@pytest.mark.asyncio
async def test_personalization_advanced():
    vision_service = MockVisionService()
    personalizer = PersonalizationService(vision_service)
    
    config = PersonalizationConfig(
        expertise_level="advanced",
        preferred_detail="technical",
        domain="research"
    )
    
    raw_result = {
        "answer": "Raw complex technical answer.",
        "confidence": 0.85
    }
    
    personalized_answer = await personalizer.personalize_response(raw_result, config)
    assert personalized_answer == "This is a technical explanation with backscatter and NDVI."
