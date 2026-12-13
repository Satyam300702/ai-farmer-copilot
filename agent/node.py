from agent.state import FarmerState
from agent.query_analyzer import analyze_query


def query_analyzer_node(state: FarmerState):

    user_input = state.get("user_input", "")
    image_path = state.get("image_path")
    messages = state.get("messages", [])

   

    conversation_history = ""

    if not messages:
        print("No previous messages.")

    for message in messages:

        print(f"{message.type}: {message.content}")

        if message.type == "human":
            conversation_history += (
                f"Farmer: {message.content}\n"
            )

        elif message.type == "ai":
            conversation_history += (
                f"AI: {message.content}\n"
            )

 

    previous_weather_location = state.get(
        "last_weather_location"
    )

    print(
        "Previous Weather Location:",
        previous_weather_location
    )

   

    result = analyze_query(
        user_input=user_input,
        image_available=bool(image_path),
        conversation_history=conversation_history,
        previous_weather_location=previous_weather_location
    )



    location = result.location

    # If current weather query does not contain a location,
    # reuse the previously stored weather location.

    if (
        result.intent == "weather"
        and not location
        and previous_weather_location
    ):
        location = previous_weather_location


    last_weather_location = previous_weather_location

    if (
        result.intent == "weather"
        and location
    ):
        last_weather_location = location

    return {
        "intent": result.intent,
        "crop": result.crop,
        "disease": result.disease,
        "category": result.category,
        "topic": result.topic,
        "resolved_subject": result.resolved_subject,

        "location": location,

        "last_weather_location": last_weather_location,

        "required_tools": result.required_tools
    }


def location_required_node(state: FarmerState):

   

   
    return {
        "weather_context":(
            "Weather information is unavailable because"
            "the user has not provided a location"
            
        )
    }