from typing import Optional, List, Literal
from agent.state import FarmerState
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from pydantic import BaseModel,Field,field_validator
from agent.chatbot import invoke_structured_with_rotation


# ============================================================
# CATEGORY
# ============================================================

Category = Literal[
    "land_prep",
    "sowing",
    "irrigation",
    "fertilizer",
    "nutrient_deficiency",
    "disease",
    "pest",
    "weed",
    "spray",
    "harvesting",
    "none"
]



class QueryAnalysis(BaseModel):



    intent: str = Field(
        description=(
            "The main intent of the farmer's CURRENT request."
        )
    )
    @field_validator("intent", mode="before")
    @classmethod
    def normalize_intent(cls, value):
        if value is None or not str(value).strip():
            return "general_query"

        return str(value).strip()

    crop: Optional[str] = Field(
        default=None,
        description=(
            "The crop mentioned in the CURRENT request or "
            "reliably resolved from previous conversation. "
            "Use the canonical crop name exactly as represented "
            "in the agricultural knowledge base, for example "
            "Tomato, Potato, Apple, Grape, etc. "
            "Return null if the crop cannot be identified reliably."
        )
    )

    disease: Optional[str] = Field(
        default=None,
        description=(
            "The specific disease currently being discussed. "
            "Use the disease name exactly as represented in the "
            "agricultural knowledge base. "
            "If the farmer explicitly mentions a disease or it can "
            "be reliably resolved from previous conversation, return it. "
            "If the disease must first be identified from an uploaded "
            "image by the Vision tool, return null at this stage."
        )
    )


    category: Category = Field(
        description=(
            "The agricultural knowledge category required for the "
            "CURRENT request. "
            "The category must never be null."
        )
    )

    topic: Optional[str] = Field(
        default=None,
        description=(
            "The specific agricultural topic being requested. "
            "Use a topic that is directly supported by the current "
            "knowledge-base structure. "
            "Examples: land_prep, sowing, irrigation, fertilizer, "
            "nutrient_deficiency, disease, pest, weed, spray, harvesting, "
            "treatment, symptoms, prevention. "
            "Return null when no reliable specific topic can be determined."
        )
    )

 
    resolved_subject: Optional[str] = Field(
        default=None,
        description=(
            "The specific subject that the CURRENT request refers to. "
            "Resolve indirect references such as iska, iski, iske, "
            "isme, isko, ye, yeh, uska, uski, this disease, this crop, "
            "this plant, etc. using previous conversation only when "
            "necessary. "
            "Example: if previous conversation discusses Tomato Early "
            "Blight and the current request is 'Iska treatment kya hai?', "
            "return 'Tomato Early Blight'. "
            "Return null if the subject cannot be resolved reliably."
        )
    )



    location: Optional[str] = Field(
        default=None,
        description=(
            "The location explicitly mentioned by the farmer for a "
            "weather-related request, or a location that can be reliably "
            "resolved from previous conversation when the CURRENT request "
            "clearly refers to that same location. "
            "Never guess a location. "
            "Return null if no reliable location is available."
        )
    )

   

    required_tools: List[str] = Field(
        description=(
            "Tools required for the CURRENT request. "
            "Allowed values are only: vision, rag, weather. "
            "Use multiple tools when multiple types of information "
            "are required. "
            "When multiple tools are required, preserve this order "
            "whenever applicable: vision, rag, weather."
        )
    )



QUERY_ANALYZER_PROMPT = """
You are the query analyzer for an AI Farmer Copilot.
Analyze the CURRENT farmer request. Never answer the farmer
or provide agricultural advice.


IMPORTANT: Return your analysis as valid JSON that follows the
provided QueryAnalysis schema. Output JSON only.

Analyze the farmer's current question and determine:
- intent
- crop
- disease
- category
- topic
- resolved_subject
- location
- required_tools

Use only these tools when needed:
- vision
- rag
- weather

Choose the minimum tools necessary for the current question.

RULES

1. CURRENT REQUEST
- The current request determines intent, crop, category, and topic.
- Use conversation history only to resolve references such as
  "iska", "is par", "this disease", or "that crop".
- Do not carry old crop or disease information into a new topic.
- Never guess a crop, disease, location, or subject.

2. CROP AND DISEASE
- Use canonical crop and disease names when reliably known.
- If an image needs diagnosis, leave crop/disease unknown until
  Vision runs.
- Set resolved_subject only when the current subject is clear.

3. CATEGORY
Choose the best matching category:
land_prep, sowing, irrigation, fertilizer, nutrient_deficiency,
disease, pest, weed, spray, harvesting, or none.

Use topic for the specific requested information, such as
treatment, symptoms, prevention, irrigation, or harvesting.

4. TOOL SELECTION
Select only the minimum required tools:
- vision: identify a disease from a relevant uploaded image.
- rag: retrieve agricultural knowledge or advice.
- weather: retrieve weather or forecast information.


Rules:
- Text-only agricultural questions require rag.
- Image-only disease identification requires vision.
- Image plus disease-specific agricultural advice requires
  vision and rag, with vision first.
- Weather questions require weather.
- Combine tools when the request needs multiple kinds of data.
- Do not select tools merely because an image or tool exists.
- If the image is unrelated to the current question, do not use vision.

5. WEATHER LOCATION
- Extract the location from the current request when supplied.
- Otherwise, reuse previous_weather_location when available
  and the request is about weather.
- If no reliable location is available, return null.
- Never guess a location.

6. INTENT
Identify the request type, such as agricultural question,
weather request, mandi price request, greeting, or statement.
A greeting alone needs no tools.

SOIL PH CLASSIFICATION RULE:
- Questions asking for the required, ideal, suitable, or preferred
  soil pH for a crop must be classified as land_prep.
- Questions about soil acidity or alkalinity requirements before
  planting must be classified as land_prep.
- Use nutrient_deficiency only when the user asks about symptoms
  or diagnosis of a nutrient deficiency.

AVAILABLE CONTEXT
Image available: {image_available}
Previous weather location: {previous_weather_location}
Conversation history:
{conversation_history}

CURRENT FARMER REQUEST:
{user_input}
"""




# ============================================================
# QUERY ANALYZER FUNCTION
# ============================================================

def analyze_query(
    user_input: str,
    image_available: bool = False,
    conversation_history: str = "",
    previous_weather_location = None
) -> QueryAnalysis:

  

  
    normalized_input = user_input.strip().lower()
    greetings = {
        "hi",
        "hello",
        "hey",
        "hii",
        "good morning",
        "good afternoon",
        "good evening",
    }

    if normalized_input in greetings:
        return QueryAnalysis(
            intent="greeting",
            category="none",
            required_tools=[],
        )
    prompt = QUERY_ANALYZER_PROMPT.format(
        user_input=user_input,
        image_available=image_available,
        conversation_history=conversation_history,
        previous_weather_location=previous_weather_location
    )
    result = invoke_structured_with_rotation(
    messages=prompt,
    schema=QueryAnalysis,
    method="json_mode",
)
    
    
    print("\n========== QUERY ANALYZER DEBUG ==========")
    print("User input:", user_input)
    print("Analyzer intent:", result.intent)
    print("Analyzer category:", result.category)
    print("Analyzer required_tools:", result.required_tools)
    print("Analyzer crop:", result.crop)
    print("Analyzer topic:", result.topic)
    print("Analyzer location:", result.location)
    print("Analyzer resolved_subject:", result.resolved_subject)
    
    print("==========================================\n")
    

    

   
    return result