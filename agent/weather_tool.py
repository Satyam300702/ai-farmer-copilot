import requests

from agent.state import FarmerState
from rag.config import URL

def get_coordinates(location):

    url = "https://geocoding-api.open-meteo.com/v1/search"
    

    params = {
        "name": location,
        "count": 1,
        "language": "en",
        "format": "json",
        "countryCode": "IN"
    }

    response = requests.get(
        url,
        params=params,
        timeout=10
    )

    

    response.raise_for_status()

    try:
        data = response.json()
    except ValueError:
        print("Geocoding API did not return valid JSON.")
        return None

    results = data.get("results", [])

    if not results:
        return None

    result = results[0]

    return {
        "latitude": result["latitude"],
        "longitude": result["longitude"],
        "name": result["name"],
        "admin1": result.get("admin1"),
        "country": result.get("country")
    }

def weather_node(state: FarmerState):

  

    location = state.get("location")

    # Location missing
    if not location:

        return {
            "weather_context": "",
            "weather_data": {},
            "weather_error": "Location is required for weather information."
        }

    

 
    try:
        
        coordinates = get_coordinates(location)

        if coordinates is None:

            print("Location not found.")

            return {
                "weather_context": "",
                "weather_data": {}
            }

        latitude = coordinates["latitude"]
        longitude = coordinates["longitude"]

        print("Latitude:", latitude)
        print("Longitude:", longitude)

        # -----------------------------
        # STEP 2: WEATHER API
        # -----------------------------

        url = "https://api.open-meteo.com/v1/forecast"

        params = {

            "latitude": latitude,

            "longitude": longitude,

            "daily": [
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_sum",
                "precipitation_probability_max"
            ],

            "timezone": "Asia/Kolkata",

            "forecast_days": 2
        }

        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        daily = data["daily"]

        # -----------------------------
        # TOMORROW WEATHER
        # -----------------------------

        tomorrow = {

            "date": daily["time"][1],

            "max_temperature":
                daily["temperature_2m_max"][1],

            "min_temperature":
                daily["temperature_2m_min"][1],

            "precipitation":
                daily["precipitation_sum"][1],

            "rain_probability":
                daily["precipitation_probability_max"][1]
        }

        print("\nTomorrow Weather:")

        print(tomorrow)

        # -----------------------------
        # WEATHER CONTEXT
        # -----------------------------

        weather_context = f"""
    LOCATION: {coordinates["name"]}

    TOMORROW WEATHER:

    Date: {tomorrow["date"]}

    Maximum Temperature:
    {tomorrow["max_temperature"]} °C

    Minimum Temperature:
    {tomorrow["min_temperature"]} °C

    Expected Precipitation:
    {tomorrow["precipitation"]} mm

    Rain Probability:
    {tomorrow["rain_probability"]} %
    """

        return {

            "latitude": latitude,

            "longitude": longitude,

            "weather_context": weather_context,

            "weather_data": tomorrow,
            "weather_error": None
        }
    except Exception as e:
        print("Weather error:",e)
        
        return {
            "weather_context":"",
            "weather_data": {},
            "weather_error": str(e)
        }
        