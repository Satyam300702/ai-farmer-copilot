from typing import TypedDict, Optional, List, Dict, Any, Annotated
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class FarmerState(TypedDict, total=False):


    messages: Annotated[List[AnyMessage], add_messages]


    user_input: str
    image_path: Optional[str]

    location: Optional[str]
    last_weather_location: Optional[str]
    latitude: Optional[float]
    longitude: Optional[float]


    intent: Optional[str]
    crop: Optional[str]
    category: Optional[str]
    topic: Optional[str]
    required_tools: List[str]
    resolved_subject: Optional[str]
    
    vision_error: Optional[str]
    rag_error: Optional[str]
    weather_error: Optional[str]

    classifier_class: Optional[str]
    disease: Optional[str]
    confidence: Optional[float]

    rag_context: Optional[str]
    rag_sources: List[Dict[str, Any]]
    
    weather_context: Optional[str]
    weather_data: Optional[Dict[str, Any]]
    
    input_guardrail_status: Optional[str]
    input_guardrail_reason: Optional[str]
    input_risk_flags: List[str]

    


    answer: Optional[str]