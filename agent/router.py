from agent.state import FarmerState




def route_after_analyzer(state: FarmerState):

    required_tools = state.get("required_tools", [])
    location = state.get("location")

    
    if "vision" in required_tools:
        return "vision"
    if "rag" in required_tools:
        return "rag"

    
    if "weather" in required_tools:

        if not location:
            return "location_required"

        return "weather"

    
    return "answer"
    

def route_after_vision(state: FarmerState):

    required_tools = state.get("required_tools", [])


    if "rag" in required_tools:
        return "rag"


    if "weather" in required_tools:

        if not state.get("location"):
            return "location_required"

        return "weather"

    
    return "answer"



def route_after_rag(state: FarmerState):

    required_tools = state.get("required_tools", [])

    # RAG ke baad weather
    if "weather" in required_tools:

        if not state.get("location"):
            return "location_required"

        return "weather"

    return "answer"


def route_after_weather(state: FarmerState):

    return "answer"