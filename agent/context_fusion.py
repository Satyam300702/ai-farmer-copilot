from agent.state import FarmerState

def context_fusion_node(state:FarmerState):
    
    context_parts = []
    if state.get("rag_context"):
        context_parts.append(
            f"AGRICULTURAL KNOWLEDGE:\n"
            f"{state['rag_context']}"
        )

    # Weather context
    if state.get("weather_context"):
        context_parts.append(
            f"WEATHER INFORMATION:\n"
            f"{state['weather_context']}"
        )

    # Vision context
    if state.get("disease_context"):
        context_parts.append(
            f"VISION / DISEASE INFORMATION:\n"
            f"{state['disease_context']}"
        )

    context = "\n\n".join(context_parts)

    return {
        "context": context
    }
    